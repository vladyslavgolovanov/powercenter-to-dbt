"""Resolve connector ancestry and logical dependencies between target definitions."""

from collections import defaultdict
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter

import re

from .model import Instance, Kind, Mapping, MappingError


@dataclass(frozen=True)
class TargetPlan:
    mapping: str
    instance: str
    target: str
    instance_order: tuple[str, ...]
    sources: tuple[str, ...]
    upstream_targets: tuple[str, ...]


def ordered(graph: dict[str, set[str]], context: str) -> tuple[str, ...]:
    sorter: TopologicalSorter[str] = TopologicalSorter()
    for node in sorted(graph):
        sorter.add(node, *sorted(graph[node]))
    try:
        return tuple(sorter.static_order())
    except CycleError as exc:
        raise MappingError(f"{context}: dependency cycle: {' -> '.join(exc.args[1])}") from exc


def check_relation_identity(source: Instance, target: Instance) -> None:
    src = source.definition.attributes
    dst = target.definition.attributes
    owner = dst.get("OWNERNAME", "")
    # Some exports omit the target owner but qualify the same table in its pre-SQL.
    truncate = re.fullmatch(
        r"\s*TRUNCATE\s+TABLE\s+([A-Za-z_][\w$#]*)\.([A-Za-z_][\w$#]*)\s*;?\s*",
        target.settings.get("Pre SQL", ""),
        re.IGNORECASE,
    )
    if not owner and truncate and truncate[2] == target.definition.name:
        owner = truncate[1]
    if src.get("OWNERNAME", "") != owner or any(
        src.get(key) and dst.get(key) and src[key] != dst[key] for key in ("DATABASETYPE", "DBDNAME")
    ):
        raise MappingError(
            f"ambiguous relation {source.definition.name}: source owner {src.get('OWNERNAME')!r}, "
            f"target owner {owner!r} or database identity differs"
        )


class DependencyResolver:
    def resolve(self, mappings: tuple[Mapping, ...]) -> tuple[TargetPlan, ...]:
        plans: dict[str, TargetPlan] = {}
        producers: dict[str, Instance] = {}
        for mapping in mappings:
            for instance in mapping.instances.values():
                if instance.kind == Kind.TARGET:
                    target = instance.definition.name
                    if target in producers:
                        raise MappingError(f"{mapping.name}.{instance.name}: ambiguous producer for {target}")
                    producers[target] = instance

        for mapping in mappings:
            parents: dict[str, set[str]] = {name: set() for name in mapping.instances}
            connected_ports: dict[str, set[str]] = defaultdict(set)
            for edge in mapping.connectors:
                parents[edge.destination.instance].add(edge.source.instance)
                connected_ports[edge.destination.instance].add(edge.destination.port)

            for sink in mapping.instances.values():
                if sink.kind != Kind.TARGET:
                    continue
                context = f"{mapping.name}.{sink.name}"
                missing = sink.definition.ports.keys() - connected_ports[sink.name]
                if missing:
                    raise MappingError(f"{context}: unsupported unconnected target ports: {sorted(missing)}")
                graph: dict[str, set[str]] = {}
                pending = [sink.name]
                while pending:
                    name = pending.pop()
                    if name in graph:
                        continue
                    graph[name] = parents[name]
                    pending.extend(parents[name])
                instance_order = ordered(graph, context)
                sources = {i.definition.name for name in graph if (i := mapping.instances[name]).kind == Kind.SOURCE}
                if not sources:
                    raise MappingError(f"{context}: no connected source")
                for name in instance_order:
                    instance = mapping.instances[name]
                    if instance.kind == Kind.SOURCE and instance.definition.name in producers:
                        check_relation_identity(instance, producers[instance.definition.name])
                target = sink.definition.name
                plans[target] = TargetPlan(
                    mapping.name,
                    sink.name,
                    target,
                    instance_order,
                    tuple(sorted(sources)),
                    tuple(sorted(sources & producers.keys())),
                )
        target_order = ordered({key: set(plan.upstream_targets) for key, plan in plans.items()}, "target definitions")
        return tuple(plans[key] for key in target_order)
