"""Demand-driven compilation of a single target, preserving every relational input."""

from collections import defaultdict
from dataclasses import replace
from datetime import datetime
import json

from sqlglot import exp
from sqlglot.errors import ErrorLevel

from ..dependencies import TargetPlan
from ..expressions.compiler import PortCompiler, PreviousRowRequired
from ..expressions.parser import ExpressionParser
from ..expressions.translation import Family, Value
from ..model import Connector, Kind, Mapping, MappingError
from .handlers import REGISTRY
from .streams import (
    Inputs,
    Stream,
    alias,
    col,
    declared_cast,
    ident,
    projection,
    constant_default,
)


def default_parameters(mapping: Mapping) -> dict[str, Value]:
    bindings = {}
    for name, p in mapping.parameters.items():
        if p.get("ISPARAM") == "YES" and p.get("DATATYPE") == "date/time" and p.get("DEFAULTVALUE"):
            try:
                dt = datetime.strptime(p["DEFAULTVALUE"], "%m/%d/%Y %H:%M:%S")
            except ValueError as exc:
                raise MappingError(f"{mapping.name}.{name}: unsupported date/time default") from exc
            bindings[name] = Value(exp.cast(exp.Literal.string(dt.isoformat(" ")), "TIMESTAMP"), Family.DATE)
    return bindings


class TargetCompiler:
    def __init__(
        self,
        mapping: Mapping,
        plan: TargetPlan,
        *,
        execution_year: int | None = None,
        parameters: dict[str, Value] | None = None,
        dbt: bool = False,
        source_name: str = "raw",
    ) -> None:
        self.mapping = mapping
        self.plan = plan
        self.execution_year = execution_year
        self.parameters = default_parameters(mapping) | (parameters or {})
        self.dbt = dbt
        self.source_name = source_name
        self.incoming: dict[str, list[Connector]] = defaultdict(list)
        for edge in mapping.connectors:
            self.incoming[edge.destination.instance].append(edge)
        self.ctes: list[exp.CTE] = []
        self.numbered: dict[str, tuple[Stream, str]] = {}
        self.cache: dict[tuple[str, tuple[str, ...], str], Stream] = {}

    def _emit(
        self, label: str, query: exp.Query, source: Stream | None = None, *, materialized: bool | None = None
    ) -> Stream:
        name = f"pwc_{len(self.ctes) + 1}_{label}"
        while name.casefold() in {s.casefold() for s in self.plan.sources}:
            name += "_"
        self.ctes.append(exp.CTE(this=query, alias=exp.TableAlias(this=ident(name)), materialized=materialized))
        relation = exp.Table(this=ident(name))
        return Stream(relation) if source is None else replace(source, relation=relation)

    def _inputs(self, label: str, needed: set[str], edges: tuple[Connector, ...]) -> Stream:
        if not edges:
            raise MappingError(f"{label}: input stream missing")
        streams = set()
        for edge in edges:
            upstream = self.mapping.instances[edge.source.instance]
            group = (
                upstream.definition.ports[edge.source.port].group_name if upstream.definition.type == "Router" else ""
            )
            streams.add((upstream.name, group))
        if len(streams) != 1:
            raise MappingError(f"{label}: expected one incoming stream, got {sorted(streams)}")
        receiver = self.mapping.instances[label]
        reject_null = set()
        defaults = {}
        for edge in edges:
            name = edge.destination.port
            port = receiver.definition.ports[name]
            default = port.default.strip()
            if receiver.kind == Kind.TARGET or default.upper() in {"", "NULL"}:
                continue
            node = ExpressionParser(default).parse()
            if (
                isinstance(node, exp.Anonymous)
                and node.name == "ERROR"
                and len(node.expressions) == 1
                and isinstance(node.expressions[0], exp.Literal)
                and node.expressions[0].is_string
            ):
                reject_null.add(name)
            else:
                defaults[name] = constant_default(node, port)
        needed = needed | reject_null
        selected = {e.destination.port: e.source.port for e in edges if e.destination.port in needed}
        missing = needed - selected.keys()
        if missing:
            raise MappingError(f"{label}: unconnected input ports {sorted(missing)}")
        parent, group = streams.pop()
        stream = self._stream(parent, set(selected.values()), group)
        fields = []
        aliases = {}
        for dest, src in selected.items():
            value: exp.Expr = col(src)
            from_port = self.mapping.instances[parent].definition.ports[src]
            to_port = receiver.definition.ports[dest]
            if receiver.kind != Kind.TARGET and not from_port.same_type(to_port):
                value = declared_cast(value, to_port)
            elif dest not in defaults:
                aliases[src] = dest
            if dest in defaults:
                value = exp.Coalesce(this=value, expressions=[defaults[dest]])
            fields.append(alias(value, dest))
        query = projection(fields).from_(stream.relation)
        for name in sorted(reject_null):
            query = query.where(col(selected[name]).is_(exp.Null()).not_())
        return self._emit(label + "_in", query, stream.project_order(aliases))

    def _numbered_input(self, name: str) -> tuple[Stream, str]:
        """Give all branches a single shared choice of ordinal within equal-key peers."""
        if name in self.numbered:
            return self.numbered[name]
        edges = tuple(self.incoming[name])
        parents = {edge.source.instance for edge in edges}
        if len(parents) != 1:
            raise PreviousRowRequired(f"{name}: counter requires one sorted input")
        parent = parents.pop()
        sorter = self.mapping.instances[parent].definition
        if sorter.type != "Sorter" or (parent, name) not in self.mapping.single_partition_stages:
            raise PreviousRowRequired(f"{name}: counter requires a verified single-partition Sorter in the same stage")
        inputs = {edge.destination.port for edge in edges}
        stream = self._inputs(name, inputs, edges)
        query, ordinal = stream.numbered_select(self.mapping.instances[name].definition.ports)
        numbered = self._emit(name + "_numbered", query, stream, materialized=True)
        self.numbered[name] = (numbered, ordinal)
        return numbered, ordinal

    def _stream(self, instance_name: str, needed: set[str], group: str) -> Stream:
        instance = self.mapping.instances[instance_name]
        d = instance.definition
        outputs = tuple(n for n in d.ports if n in needed)
        key = (instance_name, outputs, group)
        if key in self.cache:
            return self.cache[key]
        if instance.kind == Kind.SOURCE:
            table = exp.Table(this=ident(d.name))
            table.meta["external_source"] = d.name
            stream = self._emit(instance_name, projection(map(col, outputs)).from_(table))
        else:
            strategy = REGISTRY.get(d.type)
            if strategy is None:
                raise MappingError(f"{instance_name}: unsupported transformation {d.type}")
            ctx = Inputs(
                d,
                tuple(self.incoming[instance_name]),
                PortCompiler(
                    d,
                    parameters=self.parameters,
                    execution_year=self.execution_year,
                    ordered_counters=d.type == "Expression",
                ),
                d.settings | instance.settings,
                lambda wanted, edges: self._inputs(instance_name, wanted, edges),
                lambda query, source: self._emit(instance_name, query, source),
                lambda: self._numbered_input(instance_name),
            )
            try:
                stream = strategy.compile(ctx, outputs, group)
            except KeyError as exc:
                raise MappingError(f"{instance_name}: missing transformation metadata {exc}") from exc
        self.cache[key] = stream
        return stream

    def sql(self) -> str:
        self.ctes.clear()
        self.cache.clear()
        self.numbered.clear()
        sink = self.mapping.instances[self.plan.instance]
        try:
            stream = self._inputs(sink.name, set(sink.definition.ports), tuple(self.incoming[sink.name]))
            query = stream.ordered_select(sink.definition.ports)
            # Attach once, avoiding repeated copying of a growing WITH tree.
            query.set(
                "with_",
                exp.With(expressions=self.ctes.copy()),
            )
            sql = query.sql(dialect="duckdb", pretty=True, unsupported_level=ErrorLevel.IMMEDIATE)
            if not self.dbt:
                return sql
            # Validate the entire rendered SQL before inserting any trusted template syntax.
            if any(token in text for text in (sql, self.source_name) for token in ("{{", "{%", "{#")):
                raise MappingError("Jinja delimiters in dbt model data are unsupported")
            for table in query.find_all(exp.Table):
                name = table.meta.get("external_source")
                if name is not None:
                    args = json.dumps(name)
                    macro = (
                        f"ref({args})"
                        if name in self.plan.upstream_targets
                        else f"source({json.dumps(self.source_name)}, {args})"
                    )
                    table.set("this", exp.Var(this="{{ " + macro + " }}"))
            return query.sql(dialect="duckdb", pretty=True, unsupported_level=ErrorLevel.IMMEDIATE)
        except MappingError as exc:
            raise type(exc)(f"{self.mapping.name}.{sink.name}: {exc}") from exc
