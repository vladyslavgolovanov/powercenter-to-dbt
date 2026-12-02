"""Bind a scalar port expression to input columns and ordered local variables."""

from collections.abc import Mapping
from dataclasses import dataclass

from sqlglot import exp

from ..model import Definition, Port
from .parser import ExpressionError, ExpressionParser
from .translation import Family, Translator, Value


class PreviousRowRequired(ExpressionError):
    """The port reads a variable before that variable's current-row assignment."""


@dataclass(frozen=True)
class LocalAssignment:
    port: Port
    value: Value
    is_counter: bool = False  # value is the current-row predicate for a resettable counter

    @property
    def name(self) -> str:
        return self.port.name

    @property
    def declared_type(self) -> str:
        return self.port.datatype

    @property
    def precision(self) -> str:
        return self.port.declared_dimensions()[0]

    @property
    def scale(self) -> str:
        return self.port.declared_dimensions()[1]


@dataclass(frozen=True)
class CompiledExpression:
    locals: tuple[LocalAssignment, ...]
    value: Value


def port_family(port: Port) -> Family:
    datatype = port.datatype
    if datatype in {"integer", "decimal", "double"}:
        return Family.NUMBER
    if datatype in {"string", "date/time"}:
        return Family(datatype)
    raise ExpressionError(f"unsupported port datatype {datatype!r} on {port.name}")


def counter_predicate(node: exp.Expr, port: Port) -> exp.Expr | None:
    """Recognize IIF(condition, self + 1, 1) with zero-initialized integral state."""
    if port.datatype not in {"decimal", "integer"} or port.scale != "0" or port.default:
        return None
    if not isinstance(node, exp.Anonymous) or node.name != "IIF" or len(node.expressions) != 3:
        return None
    condition: exp.Expr = node.expressions[0]
    step, reset = node.expressions[1:]
    one = exp.Literal.number(1)
    if not isinstance(step, exp.Add) or step.expression != one or reset != one:
        return None
    if not isinstance(step.this, exp.Column) or step.this.name.upper() != port.name.upper():
        return None
    return condition


class PortCompiler:
    def __init__(
        self,
        definition: Definition,
        *,
        parameters: Mapping[str, Value] | None = None,
        execution_year: int | None = None,
        ordered_counters: bool = False,
    ) -> None:
        self.ordered_counters = ordered_counters
        self.definition = definition
        self.execution_year = execution_year
        self.inputs = dict(parameters or {})
        self.variables: dict[str, Port] = {}
        names: set[str] = set()
        for name, port in definition.ports.items():
            key = name.upper()
            if key in names:
                raise ExpressionError(f"{definition.name}: ambiguous port {name}")
            names.add(key)
            if "INPUT" in port.roles:
                self.inputs[name] = Value(exp.column(name, quoted=True), port_family(port))
            elif port.roles == {"LOCAL VARIABLE"}:
                self.variables[key] = port
        self.positions = {name: index for index, name in enumerate(self.variables)}

    def compile_input(self, name: str) -> CompiledExpression:
        binding = self.inputs.get(name)
        if binding is None:
            raise ExpressionError(f"{self.definition.name}.{name}: no expression or input binding")
        return CompiledExpression((), binding)

    def compile_port(self, name: str) -> CompiledExpression:
        port = self.definition.ports.get(name)
        if port is None or not port.expression:
            raise ExpressionError(f"{self.definition.name}.{name}: no expression")
        result = self.compile(port.expression, owner=name)
        value = result.value.as_port_type(port_family(port), f"{self.definition.name}.{name}")
        return CompiledExpression(result.locals, value)

    def compile(self, source: str, *, owner: str = "<expression>") -> CompiledExpression:
        """Return ordered assignments. A caller must bind each at its declared port type before the next."""
        try:
            root = ExpressionParser(source).parse()
            required: dict[str, exp.Expr] = {}
            counters: set[str] = set()

            def dependencies(node: exp.Expr, consumer: str) -> None:
                for column in node.find_all(exp.Column):
                    key = column.name.upper()
                    if key not in self.variables:
                        continue
                    if consumer.upper() in self.positions and self.positions[key] >= self.positions[consumer.upper()]:
                        raise PreviousRowRequired(f"{consumer} reads previous-row value of {column.name}")
                    if key not in required:
                        expression = ExpressionParser(self.variables[key].expression).parse()
                        if self.ordered_counters:
                            condition = counter_predicate(expression, self.variables[key])
                            if condition is not None:
                                expression = condition
                                counters.add(key)
                        required[key] = expression
                        dependencies(expression, key)

            dependencies(root, owner)
            bindings = self.inputs.copy()
            assignments = []
            for key, port in self.variables.items():
                if key not in required:
                    continue
                value = Translator(bindings, execution_year=self.execution_year).translate(required[key])
                family = port_family(port)
                if key not in counters:
                    value = value.as_port_type(family, port.name)
                port.declared_dimensions()
                assignments.append(LocalAssignment(port, value, key in counters))
                bindings[port.name] = Value(exp.column(port.name, quoted=True), family)
            translator = Translator(
                bindings, aggregates=self.definition.type == "Aggregator", execution_year=self.execution_year
            )
            return CompiledExpression(tuple(assignments), translator.translate(root))
        except ExpressionError as exc:
            raise type(exc)(f"{self.definition.name}.{owner}: {exc}") from exc
