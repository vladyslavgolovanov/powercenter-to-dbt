"""Parse the PowerCenter expression subset into SQLGlot nodes, retaining source function names."""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from sqlglot import exp

from ..model import MappingError


class ExpressionError(MappingError):
    pass


_TOKEN = re.compile(
    r"(?P<space>\s+)|(?P<string>'[^']*')|(?P<number>\d+(?:\.\d+)?|\.\d+)"
    r"|(?P<parameter>\$\$[A-Za-z_][A-Za-z_0-9]*)|(?P<word>[A-Za-z_][A-Za-z_0-9]*)"
    r"|(?P<comment>--|//|/\*)|(?P<symbol><=|>=|<>|!=|[(),+*/=<>-])"
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    offset: int


def tokenize(source: str) -> Iterator[Token]:
    offset = 0
    while offset < len(source):
        match = _TOKEN.match(source, offset)
        if match is None or match.lastgroup == "comment":
            raise ExpressionError(f"unsupported token at offset {offset}: {source[offset : offset + 12]!r}")
        if match.lastgroup != "space":
            assert match.lastgroup is not None
            yield Token(match.lastgroup, match.group(), offset)
        offset = match.end()
    yield Token("end", "", offset)


# The PowerCenter operator table puts unary NOT at the same level as unary minus.
_BINARY: dict[str, tuple[int, type[exp.Binary]]] = {
    "OR": (1, exp.Or),
    "AND": (2, exp.And),
    "=": (3, exp.EQ),
    "!=": (3, exp.NEQ),
    "<>": (3, exp.NEQ),
    "<": (3, exp.LT),
    ">": (3, exp.GT),
    "<=": (3, exp.LTE),
    ">=": (3, exp.GTE),
    "+": (4, exp.Add),
    "-": (4, exp.Sub),
    "*": (5, exp.Mul),
    "/": (5, exp.Div),
}


class ExpressionParser:
    def __init__(self, source: str) -> None:
        self.tokens = tokenize(source)
        self.current = next(self.tokens)

    def parse(self) -> exp.Expr:
        result = self._expression(1)
        if self.current.kind != "end":
            raise self._error("end of expression")
        return result

    def _error(self, expected: str) -> ExpressionError:
        return ExpressionError(f"expected {expected} at offset {self.current.offset}, got {self.current.text!r}")

    def _advance(self) -> Token:
        old = self.current
        self.current = next(self.tokens)
        return old

    def _consume(self, text: str) -> bool:
        if self.current.text != text:
            return False
        self._advance()
        return True

    def _expression(self, minimum: int) -> exp.Expr:
        left = self._atom()
        while (operator := _BINARY.get(self.current.text.upper())) and operator[0] >= minimum:
            self._advance()
            precedence, node = operator
            right = self._expression(precedence + 1)
            left = node(this=left, expression=right)
        return left

    def _atom(self) -> exp.Expr:
        token = self.current
        name = token.text.upper()
        if self._consume("("):
            value = self._expression(1)
            if not self._consume(")"):
                raise self._error("')'")
            return value
        if name in {"+", "-", "NOT"}:
            self._advance()
            value = self._expression(6)
            if name == "+":
                return exp.Add(this=exp.Literal.number(0), expression=value)
            return (exp.Not if name == "NOT" else exp.Neg)(this=value)
        if token.kind not in {"string", "number", "parameter", "word"} or name in {"AND", "OR"}:
            raise self._error("literal, port, function or '('")
        self._advance()
        if token.kind == "number":
            return exp.Literal.number(token.text)
        if token.kind == "string":
            return exp.Literal.string(token.text[1:-1])
        if token.kind == "parameter":
            return exp.Parameter(this=exp.Var(this=token.text))
        if self._consume("("):
            args: list[exp.Expr] = []
            if not self._consume(")"):
                if self._consume("*"):
                    args.append(exp.Star())
                else:
                    args.append(self._expression(1))
                    while self._consume(","):
                        args.append(self._expression(1))
                if not self._consume(")"):
                    raise self._error("')'")
            return exp.Anonymous(this=name, expressions=args)
        if name == "NULL":
            return exp.Null()
        if name in {"TRUE", "FALSE"}:
            return exp.Boolean(this=name == "TRUE")
        return exp.column(token.text, quoted=True)
