"""Relational streams and the ordering guarantees visible on their output ports."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

from sqlglot import exp
from ..model import Connector, Definition, MappingError, Port
from ..expressions.compiler import PortCompiler, PreviousRowRequired, port_family
from ..expressions.translation import Translator


def ident(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=True)


def col(name: str) -> exp.Column:
    return exp.column(name, quoted=True)


def alias(value: exp.Expr, name: str) -> exp.Expr:
    return exp.alias_(value, name, quoted=True)


def declared_cast(value: exp.Expr, port: Port) -> exp.Expr:
    datatype, precision, scale = port.datatype, port.precision or "", port.scale or ""
    types = {"date/time": "TIMESTAMP", "integer": "INT", "double": "DOUBLE", "string": "VARCHAR"}
    if (
        datatype == "decimal"
        and precision.isdecimal()
        and scale.isdecimal()
        and 0 <= int(scale) <= int(precision) <= 38
    ):
        target = f"DECIMAL({int(precision)}, {int(scale)})"
    elif datatype in types:
        target = types[datatype]
    else:
        raise MappingError(f"unsupported port type {datatype}({precision},{scale})")
    return exp.cast(value, target)


def constant_default(node: exp.Expr, port: Port) -> exp.Expr:
    port.declared_dimensions()
    value = Translator({}).translate(node).as_port_type(port_family(port), port.name)
    return declared_cast(value.node, port)


def projection(values: Iterable[exp.Expr]) -> exp.Select:
    # Preserve the row stream when a join needs only the other side's columns.
    return exp.select(*(list(values) or [exp.Literal.number(1)]))


@dataclass(frozen=True)
class SortKey:
    port: str
    descending: bool
    nulls_first: bool
    fold_case: bool

    @classmethod
    def from_port(cls, port: Port, *, null_low: bool, case_sensitive: bool) -> "SortKey":
        if port.sort_direction not in {"ASCENDING", "DESCENDING"}:
            raise MappingError(f"unknown sort direction on {port.name}")
        descending = port.sort_direction == "DESCENDING"
        return cls(port.name, descending, null_low != descending, not case_sensitive and port.datatype == "string")

    def sql_node(self) -> exp.Ordered:
        value = col(self.port)
        return exp.Ordered(
            this=exp.Lower(this=value) if self.fold_case else value, desc=self.descending, nulls_first=self.nulls_first
        )


@dataclass(frozen=True)
class Stream:
    relation: exp.Table
    order: tuple[SortKey, ...] = ()
    order_truncated: bool = False

    def project_order(self, aliases: Mapping[str, str]) -> "Stream":
        """Only an uninterrupted prefix of unchanged, visible key values remains ordered."""
        retained: list[SortKey] = []
        for key in self.order:
            if key.port not in aliases:
                return replace(self, order=tuple(retained), order_truncated=True)
            retained.append(replace(key, port=aliases[key.port]))
        return replace(self, order=tuple(retained))

    def ordered_select(self, outputs: Iterable[str]) -> exp.Select:
        query = projection(map(col, outputs)).from_(self.relation)
        return query.order_by(*(key.sql_node() for key in self.order)) if self.order else query

    def numbered_select(self, ports: Iterable[str]) -> tuple[exp.Select, str]:
        if not self.order or self.order_truncated:
            raise PreviousRowRequired("counter requires the complete XML sort order")
        ordinal = "_pwc_ordinal"
        occupied = {name.casefold() for name in ports}
        while ordinal.casefold() in occupied:
            ordinal += "_"
        row = exp.Window(this=exp.RowNumber(), order=exp.Order(expressions=[key.sql_node() for key in self.order]))
        return exp.select("*", alias(row, ordinal)).from_(self.relation), ordinal


@dataclass
class Inputs:
    """Bind connectors to the input port names of one handler."""

    definition: Definition
    edges: tuple[Connector, ...]
    expressions: PortCompiler
    settings: dict[str, str]
    read: Callable[[set[str], tuple[Connector, ...]], Stream]
    emit: Callable[[exp.Query, Stream | None], Stream]
    numbered_input: Callable[[], tuple[Stream, str]]

    def stream(self, names: Iterable[str], edges: tuple[Connector, ...] | None = None) -> Stream:
        return self.read(set(names), self.edges if edges is None else edges)

    def check_settings(self, expected: Mapping[str, str]) -> None:
        for name, value in expected.items():
            actual = self.settings.get(name, value)
            if actual != value:
                raise MappingError(f"unsupported {name}={actual!r}")
