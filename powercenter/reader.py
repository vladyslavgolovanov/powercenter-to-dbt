"""Read the mapping subset of a single-folder repository export."""

from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from sqlglot import exp, parse
from sqlglot.errors import ErrorLevel, SqlglotError

from .model import Connector, Definition, Endpoint, Instance, Kind, Mapping, MappingError, Port


def required(element: ET.Element, attribute: str) -> str:
    value = element.get(attribute)
    if not value:
        raise MappingError(f"{element.tag} missing {attribute}")
    return value


def named(elements: list[ET.Element]) -> dict[str, ET.Element]:
    indexed = {}
    for element in elements:
        name = required(element, "NAME")
        if name in indexed:
            raise MappingError(f"duplicate {element.tag} {name!r}")
        indexed[name] = element
    return indexed


def settings(element: ET.Element) -> dict[str, str]:
    return {key: attr.attrib["VALUE"] for key, attr in named(element.findall("TABLEATTRIBUTE")).items()}


def check_sql_override(query: str, database: str, context: str) -> None:
    """Check native Source Qualifier SQL syntax only. Conversion belongs to compilation."""
    if database != "Oracle":
        raise MappingError(f"{context}: unknown SQL override dialect {database!r}")
    try:
        statements = parse(query, read="oracle", error_level=ErrorLevel.IMMEDIATE)
    except SqlglotError as exc:
        raise MappingError(f"{context}: invalid Oracle SQL override: {exc}") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise MappingError(f"{context}: expected one query in SQL override")


class ExportReader:
    def read(self, path: Path, *, target: str | None = None) -> tuple[Mapping, ...]:
        try:
            root = ET.parse(path).getroot()
            folders = root.findall("./REPOSITORY/FOLDER")
            if root.tag != "POWERMART" or len(folders) != 1:
                raise MappingError("expected one PowerCenter repository folder")
            folder = folders[0]
            tables = {kind: named(folder.findall(kind.value)) for kind in (Kind.SOURCE, Kind.TARGET)}
            mappings = named(folder.findall("MAPPING"))
            if not mappings:
                raise MappingError("folder contains no mappings")
            if target is not None:
                mappings = self._target_slice(mappings, target)
            return tuple(self._mapping(node, tables, folder) for node in mappings.values())
        except (ET.ParseError, KeyError) as exc:
            raise MappingError(f"{path}: invalid XML or missing attribute: {exc}") from exc

    @staticmethod
    def _target_slice(mappings: dict[str, ET.Element], target: str) -> dict[str, ET.Element]:
        """Retain the selected sink, its producers and their connector ancestry before validation."""
        producers: dict[str, list[tuple[str, str]]] = defaultdict(list)
        instances = {}
        parents: dict[tuple[str, str], list[str]] = defaultdict(list)
        for name, mapping in mappings.items():
            for item in mapping.findall("INSTANCE"):
                key = (name, required(item, "NAME"))
                instances[key] = item
                if item.get("TYPE") == Kind.TARGET:
                    producers[required(item, "TRANSFORMATION_NAME")].append(key)
            for edge in mapping.findall("CONNECTOR"):
                parents[name, required(edge, "TOINSTANCE")].append(required(edge, "FROMINSTANCE"))
        if target not in producers:
            raise MappingError(f"unknown target {target!r}")
        pending = producers[target].copy()
        retained: set[tuple[str, str]] = set()
        while pending:
            key = pending.pop()
            if key in retained:
                continue
            retained.add(key)
            name, _ = key
            pending.extend((name, p) for p in parents[key])
            ancestor = instances.get(key)
            if ancestor is not None and ancestor.get("TYPE") == Kind.SOURCE:
                pending.extend(producers.get(required(ancestor, "TRANSFORMATION_NAME"), ()))
        selected = {}
        for name, mapping in mappings.items():
            if not any(m == name for m, _ in retained):
                continue
            for item in list(mapping):
                if item.tag == "INSTANCE" and (name, required(item, "NAME")) not in retained:
                    mapping.remove(item)
                elif item.tag == "CONNECTOR" and (name, required(item, "TOINSTANCE")) not in retained:
                    mapping.remove(item)
            selected[name] = mapping
        return selected

    def _mapping(self, node: ET.Element, tables: dict[Kind, dict[str, ET.Element]], folder: ET.Element) -> Mapping:
        name = required(node, "NAME")
        definitions = {**tables, Kind.TRANSFORMATION: named(node.findall("TRANSFORMATION"))}
        instances = {}
        for instance_name, item in named(node.findall("INSTANCE")).items():
            try:
                kind = Kind(required(item, "TYPE"))
                base = definitions[kind][required(item, "TRANSFORMATION_NAME")]
                definition = self._definition(base, kind)
                declared_type = required(item, "TRANSFORMATION_TYPE")
                if declared_type != definition.type:
                    raise MappingError(f"type {declared_type!r} conflicts with {definition.type!r}")
                instance_settings = settings(item)
                instances[instance_name] = Instance(instance_name, kind, definition, instance_settings)
            except (ValueError, KeyError) as exc:
                raise MappingError(f"{name}.{instance_name}: invalid instance or unresolved definition: {exc}") from exc

        connectors = self._connectors(node, instances)
        self._check_overrides(name, instances, connectors)
        parameters = {k: v.attrib for k, v in named(node.findall("MAPPINGVARIABLE")).items()}
        return Mapping(name, instances, connectors, parameters, self._single_partition_stages(folder, name, connectors))

    @staticmethod
    def _single_partition_stages(
        folder: ET.Element, mapping: str, edges: tuple[Connector, ...]
    ) -> frozenset[tuple[str, str]]:
        """Keep edges with evidence of a shared single partition in every session for this mapping."""
        configs = named(folder.findall("CONFIG"))
        verified = {(e.source.instance, e.destination.instance) for e in edges}
        sessions = [s for s in folder.iter("SESSION") if s.get("MAPPINGNAME") == mapping]
        if not sessions:
            return frozenset()
        for session in sessions:
            ref = session.find("CONFIGREFERENCE")
            if ref is None or ref.get("REFOBJECTNAME") not in configs:
                return frozenset()
            config = configs[required(ref, "REFOBJECTNAME")]
            options = {
                a.get("NAME"): a.get("VALUE")
                for element in (config, ref, session)
                for a in element.findall("ATTRIBUTE")
            }
            if options.get("Dynamic Partitioning") != "Disabled" or options.get("Number of Partitions") != "1":
                return frozenset()
            stages = {}
            for inst in session.findall("SESSTRANSFORMATIONINST"):
                parts = inst.findall("PARTITION")
                if (
                    len(parts) == 1
                    and parts[0].get("NAME")
                    and inst.get("ISREPARTITIONPOINT") == "NO"
                    and inst.get("PIPELINE")
                    and inst.get("STAGE")
                ):
                    stages[inst.get("SINSTANCENAME")] = (inst.get("PIPELINE"), inst.get("STAGE"), parts[0].get("NAME"))
            verified = {(a, b) for a, b in verified if a in stages and stages[a] == stages.get(b)}
        return frozenset(verified)

    @staticmethod
    def _connectors(node: ET.Element, instances: dict[str, Instance]) -> tuple[Connector, ...]:
        name = required(node, "NAME")
        connectors = []
        wired = set()
        for edge in node.findall("CONNECTOR"):
            ends = []
            for prefix in ("FROM", "TO"):
                end = Endpoint(required(edge, prefix + "INSTANCE"), required(edge, prefix + "FIELD"))
                instance = instances.get(end.instance)
                if instance is None or end.port not in instance.definition.ports:
                    raise MappingError(f"{name}: unknown {prefix} endpoint {end.instance}.{end.port}")
                if instance.kind == (Kind.TARGET if prefix == "FROM" else Kind.SOURCE):
                    raise MappingError(f"{name}: invalid {prefix} endpoint {end.instance}.{end.port}")
                direction = "OUTPUT" if prefix == "FROM" else "INPUT"
                if instance.kind == Kind.TRANSFORMATION:
                    roles = instance.definition.ports[end.port].roles
                    if direction not in roles:
                        raise MappingError(f"{name}: {end.instance}.{end.port} is not an {direction} port")
                ends.append(end)
            source, destination = ends
            if destination in wired:
                raise MappingError(f"{name}: multiple connections to {destination.instance}.{destination.port}")
            wired.add(destination)
            connectors.append(Connector(source, destination))

        return tuple(connectors)

    @staticmethod
    def _check_overrides(name: str, instances: dict[str, Instance], connectors: tuple[Connector, ...]) -> None:
        # Source overrides use native database syntax, unlike PowerCenter port expressions.
        for instance in instances.values():
            if instance.definition.type == "Source Qualifier":
                query = instance.settings.get("Sql Query", instance.definition.settings.get("Sql Query", ""))
                if query.strip():
                    databases = {
                        instances[c.source.instance].definition.attributes.get("DATABASETYPE", "")
                        for c in connectors
                        if c.destination.instance == instance.name
                    }
                    dialect = databases.pop() if len(databases) == 1 else ""
                    check_sql_override(query, dialect, f"{name}.{instance.name}")
                    raise MappingError(f"{name}.{instance.name}: SQL override lineage is unsupported")

    @staticmethod
    def _definition(base: ET.Element, kind: Kind) -> Definition:
        port_tag = {Kind.SOURCE: "SOURCEFIELD", Kind.TARGET: "TARGETFIELD", Kind.TRANSFORMATION: "TRANSFORMFIELD"}[kind]
        type_name = required(base, "TYPE") if kind == Kind.TRANSFORMATION else kind.value.title() + " Definition"
        return Definition(
            required(base, "NAME"),
            type_name,
            base.attrib,
            {key: Port.from_attributes(port.attrib) for key, port in named(base.findall(port_tag)).items()},
            settings(base),
            tuple(g.attrib for g in base.findall("GROUP")),
            tuple(d.attrib for d in base.findall("FIELDDEPENDENCY")),
        )
