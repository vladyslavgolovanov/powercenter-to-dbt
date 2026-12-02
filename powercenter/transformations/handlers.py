"""Compilation strategies for the mapping-local transformation definitions."""

from typing import Protocol

from sqlglot import exp

from ..expressions.compiler import CompiledExpression
from ..model import MappingError, Port
from ..expressions.parser import ExpressionParser
from .streams import Inputs, SortKey, Stream, alias, col, declared_cast, projection, constant_default


class Strategy(Protocol):
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream: ...


def columns(node: exp.Expr) -> set[str]:
    return {c.name for c in node.find_all(exp.Column)}


def predicate(ctx: Inputs, source: str) -> exp.Expr:
    compiled = ctx.expressions.compile(source)
    if compiled.locals:
        raise MappingError("local assignments in transformation condition")
    return compiled.value.condition()


class SourceQualifier:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        ctx.check_settings(
            {
                "Sql Query": "",
                "User Defined Join": "",
                "Source Filter": "",
                "Select Distinct": "NO",
                "Number Of Sorted Ports": "0",
                "Pre SQL": "",
                "Post SQL": "",
            }
        )
        return ctx.stream(outputs)


def running_counter(condition: exp.Expr, ordinal: str) -> exp.Expr:
    """Previous value + 1 on true, otherwise 1, starting from zero."""
    last_reset = exp.Window(
        this=exp.Max(this=exp.If(this=condition, true=exp.Null(), false=col(ordinal))),
        order=exp.Order(expressions=[exp.Ordered(this=col(ordinal))]),
        spec=exp.WindowSpec(kind="ROWS", start="UNBOUNDED", start_side="PRECEDING", end="CURRENT ROW"),
    )
    one = exp.Literal.number(1)
    return col(ordinal) - exp.Coalesce(this=last_reset, expressions=[one]) + one


def output_with_default(node: exp.Expr, port: Port) -> exp.Expr:
    default = port.default.strip()
    if not default:
        return node
    fallback = ExpressionParser(default).parse()
    if isinstance(fallback, exp.Anonymous) and fallback.name == "ERROR":
        return node
    # DuckDB TRY disallows volatile error(). Inside TRY a failed numeric cast
    # signals the compiler's division-by-zero error without introducing volatility.
    catchable = node.transform(
        lambda n: exp.cast(n.expressions[0].copy(), "DOUBLE")
        if isinstance(n, exp.Anonymous) and n.name == "ERROR"
        else n
    )
    if isinstance(fallback, exp.Null):
        return exp.Try(this=catchable)

    def boxed(value: exp.Expr) -> exp.Struct:
        return exp.Struct(expressions=[exp.PropertyEQ(this=exp.to_identifier("v"), expression=value)])

    # A successful NULL is a struct with a NULL field. Only a failed expression produces a NULL struct.
    result = exp.Coalesce(this=exp.Try(this=boxed(catchable)), expressions=[boxed(constant_default(fallback, port))])
    return exp.Dot(this=exp.Paren(this=result), expression=exp.to_identifier("v"))


class Expression:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        compiled: dict[str, CompiledExpression] = {}
        assignments = {}
        needed: set[str] = set()
        aliases = {}
        for name in outputs:
            port = ctx.definition.ports[name]
            result = ctx.expressions.compile_port(name) if port.expression else ctx.expressions.compile_input(name)
            compiled[name] = result
            needed.update(columns(result.value.node))
            for local in result.locals:
                assignments[local.name] = local
                needed.update(columns(local.value.node))
            if isinstance(result.value.node, exp.Column):
                src = result.value.node.name
                upstream = ctx.definition.ports[src]
                if "INPUT" in upstream.roles and upstream.same_type(port):
                    aliases[src] = name
        ordinal = ""
        if any(a.is_counter for a in assignments.values()):
            missing = needed - assignments.keys() - {e.destination.port for e in ctx.edges}
            if missing:
                raise MappingError(f"unconnected counter inputs {sorted(missing)}")
            stream, ordinal = ctx.numbered_input()
        else:
            stream = ctx.stream(needed - assignments.keys())
        for name in ctx.definition.ports:
            if name in assignments:
                item = assignments[name]
                node = running_counter(item.value.condition(), ordinal) if item.is_counter else item.value.node
                value = declared_cast(node, item.port)
                stream = ctx.emit(exp.select("*", alias(value, name)).from_(stream.relation), stream)
        fields = []
        for name, result in compiled.items():
            port = ctx.definition.ports[name]
            node = result.value.node
            if name not in aliases.values():
                port.declared_dimensions()
                node = declared_cast(node, port)
            if port.roles == {"OUTPUT"}:
                node = output_with_default(node, port)
            fields.append(alias(node, name))
        return ctx.emit(projection(fields).from_(stream.relation), stream.project_order(aliases))


class Filter:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        condition = predicate(ctx, ctx.settings["Filter Condition"])
        stream = ctx.stream(set(outputs) | columns(condition))
        query = projection(map(col, outputs)).from_(stream.relation).where(condition)
        return ctx.emit(query, stream.project_order({n: n for n in outputs}))


class Sorter:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        ctx.check_settings({"Distinct": "NO", "Merge Only": "NO"})
        for flag in ("Null Treated Low", "Case Sensitive"):
            if flag in ctx.settings and ctx.settings[flag] not in {"YES", "NO"}:
                raise MappingError(f"unsupported Sorter setting {flag}={ctx.settings[flag]!r}")
        keys = tuple(
            SortKey.from_port(
                port,
                null_low=ctx.settings.get("Null Treated Low") == "YES",
                case_sensitive=ctx.settings.get("Case Sensitive", "YES") == "YES",
            )
            for port in ctx.definition.ports.values()
            if port.is_sort_key
        )
        if not keys:
            raise MappingError("Sorter has no sort keys")
        stream = ctx.stream(set(outputs) | {k.port for k in keys})
        sorted_stream = Stream(stream.relation, keys)
        return ctx.emit(sorted_stream.ordered_select(outputs), sorted_stream.project_order({n: n for n in outputs}))


class Joiner:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        ctx.check_settings({"Case Sensitive String Comparison": "YES", "Sorted Input": "NO"})
        condition = predicate(ctx, ctx.settings["Join Condition"])
        needed = columns(condition) | set(outputs)
        inputs = []
        for master in (False, True):
            edges = tuple(
                e for e in ctx.edges if ("MASTER" in ctx.definition.ports[e.destination.port].roles) == master
            )
            inputs.append(ctx.stream(needed & {e.destination.port for e in edges}, edges))
        bound = {e.destination.port for e in ctx.edges}
        if needed - bound:
            raise MappingError(f"unconnected join ports {sorted(needed - bound)}")
        types = {
            "Normal Join": "INNER",
            "Master Outer Join": "LEFT",
            "Detail Outer Join": "RIGHT",
            "Full Outer Join": "FULL",
        }
        kind = ctx.settings["Join Type"]
        if kind not in types:
            raise MappingError(f"unsupported join type {kind}")
        detail, master_stream = inputs
        query = (
            projection(map(col, outputs))
            .from_(detail.relation)
            .join(master_stream.relation, on=condition, join_type=types[kind])
        )
        return ctx.emit(query, None)


class Aggregator:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        ctx.check_settings({"Sorted Input": "NO"})
        ports = ctx.definition.ports
        keys = [n for n, p in ports.items() if p.is_group_key]
        expressions = {}
        for n in dict.fromkeys([*keys, *outputs]):
            result = ctx.expressions.compile_port(n)
            if result.locals:
                raise MappingError(f"unsupported local assignments in aggregate port {n}")
            expressions[n] = result.value.node
        needed = set().union(*(columns(e) for e in expressions.values()))
        for n in outputs:
            if n not in keys and expressions[n].find(exp.AggFunc) is None:
                raise MappingError(f"non-grouped, non-aggregate output {n} requires row-selection semantics")
            for part in expressions[n].walk(
                prune=lambda item: isinstance(item, exp.AggFunc) or any(item == expressions[k] for k in keys)
            ):
                if isinstance(part, exp.Column) and all(part != expressions[k] for k in keys):
                    raise MappingError(f"{n}: ungrouped column {part.name} requires row-selection semantics")
        stream = ctx.stream(needed)
        fields = []
        for n in outputs:
            node = expressions[n]
            if n not in keys:
                p = ports[n]
                node = declared_cast(node, p)
            fields.append(alias(node, n))
        query = projection(fields).from_(stream.relation)
        if keys:
            query = query.group_by(*(expressions[n].copy() for n in keys))
        elif not outputs:
            query = exp.select(exp.Count(this=exp.Star())).from_(stream.relation)
        return ctx.emit(query, None)


class Router:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        groups = {g["NAME"]: g for g in ctx.definition.groups}
        g = groups[group]
        condition: exp.Expr
        if g["TYPE"] == "OUTPUT/DEFAULT":
            matches = [
                exp.Coalesce(this=predicate(ctx, x["EXPRESSION"]), expressions=[exp.false()])
                for x in groups.values()
                if x["TYPE"] == "OUTPUT"
            ]
            condition = exp.not_(exp.or_(*matches)) if matches else exp.true()
        else:
            condition = predicate(ctx, g["EXPRESSION"])
        refs = {n: ctx.definition.ports[n].ref_field for n in outputs}
        stream = ctx.stream(set(refs.values()) | columns(condition))
        query = projection(alias(col(src), dest) for dest, src in refs.items()).from_(stream.relation).where(condition)
        return ctx.emit(query, stream.project_order({src: dest for dest, src in refs.items()}))


class Union:
    def compile(self, ctx: Inputs, outputs: tuple[str, ...], group: str) -> Stream:
        d = ctx.definition
        if d.attributes.get("TEMPLATENAME") != "Union Transformation":
            raise MappingError(f"unsupported custom template {d.attributes.get('TEMPLATENAME')!r}")
        ctx.check_settings({"Module Identifier": "pmuniontrans", "Function Identifier": "pmunionfunc"})
        query: exp.Query | None = None
        for g in d.groups:
            if g["TYPE"] != "INPUT":
                continue
            edges = tuple(e for e in ctx.edges if d.ports[e.destination.port].group_name == g["NAME"])
            if not edges:
                raise MappingError(f"unconnected Union group {g['NAME']}")
            refs = {}
            for n in outputs:
                candidates = [
                    p["INPUTFIELD"]
                    for p in d.field_dependencies
                    if p["OUTPUTFIELD"] == n and d.ports[p["INPUTFIELD"]].group_name == g["NAME"]
                ]
                if len(candidates) != 1:
                    raise MappingError(f"ambiguous or missing Union field dependency {g['NAME']}.{n}")
                refs[n] = candidates[0]
            stream = ctx.stream(refs.values(), edges)
            branch = projection(alias(col(src), dest) for dest, src in refs.items()).from_(stream.relation)
            query = branch if query is None else query.union(branch, distinct=False)
        if query is None:
            raise MappingError("Union has no input groups")
        return ctx.emit(query, None)


REGISTRY: dict[str, Strategy] = {
    "Source Qualifier": SourceQualifier(),
    "Expression": Expression(),
    "Filter": Filter(),
    "Sorter": Sorter(),
    "Joiner": Joiner(),
    "Aggregator": Aggregator(),
    "Router": Router(),
    "Custom Transformation": Union(),
}
