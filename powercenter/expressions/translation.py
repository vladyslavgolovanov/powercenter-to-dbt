"""Checked semantic translation of parsed PowerCenter expressions to DuckDB."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from sqlglot import exp
from sqlglot.errors import ErrorLevel

from .parser import ExpressionError


class Family(StrEnum):
    NUMBER = "number"
    TEXT = "string"
    DATE = "date/time"
    BOOL = "boolean"
    NULL = "null"


@dataclass(frozen=True)
class Value:
    node: exp.Expr
    family: Family

    def sql(self) -> str:
        return self.node.sql(dialect="duckdb", unsupported_level=ErrorLevel.IMMEDIATE)

    def require(self, family: Family, context: str) -> None:
        if self.family not in {family, Family.NULL}:
            raise ExpressionError(f"{context} requires {family}, got {self.family}")

    def as_port_type(self, family: Family, context: str) -> "Value":
        if self.family == Family.BOOL and family == Family.NUMBER:
            return Value(exp.cast(self.node, "INTEGER"), Family.NUMBER)
        self.require(family, context)
        return self

    def condition(self) -> exp.Expr:
        if self.family == Family.NUMBER:
            return exp.NEQ(this=self.node, expression=exp.Literal.number(0))
        self.require(Family.BOOL, "condition")
        return self.node


def common(left: Family, right: Family) -> Family:
    if left == Family.NULL:
        return right
    if right in {Family.NULL, left}:
        return left
    raise ExpressionError(f"incompatible operands {left} and {right}")


def literal_mask(node: exp.Expr, mask: str) -> bool:
    return isinstance(node, exp.Literal) and node.is_string and node.this.upper() == mask


_ARITY = {
    "IIF": (2, 3),
    "ISNULL": (1,),
    "UPPER": (1,),
    "LTRIM": (1,),
    "RTRIM": (1,),
    "SUM": (1,),
    "MIN": (1,),
    "MAX": (1,),
    "COUNT": (1,),
    "TRUNC": (1,),
    "DATE_DIFF": (3,),
    "TO_CHAR": (2,),
    "TO_DATE": (2,),
}


class Translator:
    def __init__(
        self, bindings: Mapping[str, Value], *, aggregates: bool = False, execution_year: int | None = None
    ) -> None:
        self.bindings: dict[str, Value] = {}
        for name, binding in bindings.items():
            if name.upper() in self.bindings:
                raise ExpressionError(f"ambiguous binding {name}")
            self.bindings[name.upper()] = binding
        self.aggregates = aggregates
        self.execution_year = execution_year

    def translate(self, node: exp.Expr) -> Value:
        if isinstance(node, (exp.Column, exp.Parameter)):
            try:
                bound = self.bindings[node.name.upper()]
            except KeyError as exc:
                raise ExpressionError(f"unbound port or parameter {node.name}") from exc
            return Value(bound.node.copy(), bound.family)
        if isinstance(node, exp.Literal):
            return Value(node.copy(), Family.TEXT if node.is_string else Family.NUMBER)
        if isinstance(node, exp.Null):
            return Value(node.copy(), Family.NULL)
        if isinstance(node, exp.Boolean):
            return Value(node.copy(), Family.BOOL)
        if isinstance(node, exp.Anonymous):
            return self._call(node)
        if isinstance(node, exp.Not):
            return Value(exp.Paren(this=exp.Not(this=self.translate(node.this).condition())), Family.BOOL)
        if isinstance(node, exp.Neg):
            child = self.translate(node.this)
            child.require(Family.NUMBER, "unary minus")
            return Value(exp.Paren(this=exp.Neg(this=child.node)), Family.NUMBER)
        if isinstance(node, exp.Binary):
            return self._binary(node)
        raise ExpressionError(f"unsupported expression {node.key}")

    def _binary(self, node: exp.Binary) -> Value:
        left, right = self.translate(node.this), self.translate(node.expression)
        result: exp.Expr
        if isinstance(node, (exp.And, exp.Or)):
            result = type(node)(this=left.condition(), expression=right.condition())
            family = Family.BOOL
        elif isinstance(node, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
            if {left.family, right.family} == {Family.BOOL, Family.NUMBER}:
                left = left.as_port_type(Family.NUMBER, node.key)
                right = right.as_port_type(Family.NUMBER, node.key)
            common(left.family, right.family)
            result = type(node)(this=left.node, expression=right.node)
            family = Family.BOOL
        elif isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
            left = left.as_port_type(Family.NUMBER, node.key)
            right = right.as_port_type(Family.NUMBER, node.key)
            result = type(node)(this=left.node, expression=right.node)
            if isinstance(node, exp.Div):
                # DuckDB returns infinity for non-null / zero. Surface unsupported row-error behavior.
                zero = exp.EQ(this=right.node.copy(), expression=exp.Literal.number(0))
                defined = exp.Not(this=exp.Is(this=left.node.copy(), expression=exp.Null()))
                fail = exp.Anonymous(this="ERROR", expressions=[exp.Literal.string("PowerCenter division by zero")])
                return Value(
                    exp.If(this=exp.And(this=zero, expression=defined), true=fail, false=result), Family.NUMBER
                )
            family = Family.NUMBER
        else:
            raise ExpressionError(f"unsupported operator {node.key}")
        # A PowerCenter parse tree may have different precedence from the target dialect.
        return Value(exp.Paren(this=result), family)

    def _call(self, call: exp.Anonymous) -> Value:
        name, args = call.name, call.expressions
        if name not in _ARITY:
            raise ExpressionError(f"unsupported function {name}")
        if len(args) not in _ARITY[name]:
            raise ExpressionError(f"{name} expects {_ARITY[name]} arguments, got {len(args)}")
        if name in {"SUM", "MIN", "MAX", "COUNT"}:
            return self._aggregate(name, args[0])
        if name in {"TRUNC", "DATE_DIFF", "TO_CHAR", "TO_DATE"}:
            return self._date(name, args)
        values = [self.translate(arg) for arg in args]
        first = values[0]
        if name == "ISNULL":
            return Value(exp.Paren(this=exp.Is(this=first.node, expression=exp.Null())), Family.BOOL)
        if name == "IIF":
            yes = values[1]
            if len(values) == 3:
                no = values[2]
            elif yes.family == Family.NUMBER:
                no = Value(exp.Literal.number(0), Family.NUMBER)
            elif yes.family == Family.TEXT:
                no = Value(exp.Literal.string(""), Family.TEXT)
            elif yes.family == Family.DATE:
                no = Value(exp.Null(), Family.NULL)
            else:
                raise ExpressionError("cannot infer IIF default for this type")
            return Value(exp.If(this=first.condition(), true=yes.node, false=no.node), common(yes.family, no.family))
        first.require(Family.TEXT, name)
        if name == "UPPER":
            return Value(exp.Upper(this=first.node), Family.TEXT)
        position = "LEADING" if name == "LTRIM" else "TRAILING"
        return Value(exp.Trim(this=first.node, position=position, expression=exp.Literal.string(" ")), Family.TEXT)

    def _aggregate(self, name: str, argument: exp.Expr) -> Value:
        if not self.aggregates:
            raise ExpressionError(f"{name} requires an Aggregator transformation")
        if isinstance(argument, exp.Star) and name == "COUNT":
            return Value(exp.Count(this=exp.Star()), Family.NUMBER)
        value = self.translate(argument)
        if value.node.find(exp.AggFunc) is not None:
            raise ExpressionError("nested aggregates are unsupported")
        if name == "SUM":
            value.require(Family.NUMBER, name)
        functions = {"COUNT": exp.Count, "SUM": exp.Sum, "MIN": exp.Min, "MAX": exp.Max}
        return Value(functions[name](this=value.node), Family.NUMBER if name == "COUNT" else value.family)

    def _date(self, name: str, args: list[exp.Expr]) -> Value:
        first = self.translate(args[0])
        if name == "TRUNC":
            first.require(Family.DATE, name)
            return Value(exp.TimestampTrunc(this=first.node, unit=exp.var("DAY")), Family.DATE)
        if name == "DATE_DIFF":
            second = self.translate(args[1])
            if not literal_mask(args[2], "DD") or not all(
                isinstance(v.node, exp.TimestampTrunc) for v in (first, second)
            ):
                raise ExpressionError("DATE_DIFF supports DD between day-truncated timestamps")
            return Value(exp.DateDiff(this=first.node, expression=second.node, unit=exp.var("DAY")), Family.NUMBER)
        if not literal_mask(args[1], "DD-MM-YY"):
            raise ExpressionError(f"{name} supports the DD-MM-YY mask")
        if name == "TO_CHAR":
            first.require(Family.DATE, name)
            return Value(exp.TimeToStr(this=first.node, format=exp.Literal.string("%d-%m-%y")), Family.TEXT)
        # YY uses the Integration Service's execution century, unlike strptime('%y').
        if not isinstance(first.node, exp.TimeToStr):
            raise ExpressionError("TO_DATE supports the exported DD-MM-YY formatting round trip only")
        if self.execution_year is None or not 1000 <= self.execution_year <= 9999:
            raise ExpressionError("TO_DATE with YY requires the Integration Service execution year")
        century = self.execution_year // 100
        text = exp.TimeToStr(this=first.node.this, format=exp.Literal.string(f"%d-%m-{century}%y"))
        return Value(exp.StrToTime(this=text, format=exp.Literal.string("%d-%m-%Y")), Family.DATE)
