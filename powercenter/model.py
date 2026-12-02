"""Mapping-local identities and metadata retained from a PowerCenter folder."""

from dataclasses import dataclass
from enum import StrEnum


class MappingError(ValueError):
    """The input cannot be represented unambiguously."""


class Kind(StrEnum):
    SOURCE = "SOURCE"
    TRANSFORMATION = "TRANSFORMATION"
    TARGET = "TARGET"


@dataclass(frozen=True, slots=True)
class Port:
    """One XML field declaration. Unknown native datatypes retain their original spelling."""

    name: str
    datatype: str = ""
    precision: str | None = None
    scale: str | None = None
    roles: frozenset[str] = frozenset()
    expression: str = ""
    default: str = ""
    is_group_key: bool = False
    is_sort_key: bool = False
    sort_direction: str = ""
    group: str | None = None
    ref_field: str = ""
    metadata: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_attributes(cls, attributes: dict[str, str]) -> "Port":
        fields = attributes.copy()
        return cls(
            name=fields.pop("NAME"),
            datatype=fields.pop("DATATYPE", ""),
            precision=fields.pop("PRECISION", None),
            scale=fields.pop("SCALE", None),
            roles=frozenset(filter(None, fields.pop("PORTTYPE", "").split("/"))),
            expression=fields.pop("EXPRESSION", ""),
            default=fields.pop("DEFAULTVALUE", ""),
            is_group_key=fields.pop("EXPRESSIONTYPE", "") == "GROUPBY",
            is_sort_key=fields.pop("ISSORTKEY", "") == "YES",
            sort_direction=fields.pop("SORTDIRECTION", ""),
            group=fields.pop("GROUP", None),
            ref_field=fields.pop("REF_FIELD", ""),
            metadata=tuple(sorted(fields.items())),
        )

    @property
    def group_name(self) -> str:
        if self.group is None:
            raise MappingError(f"{self.name}: missing GROUP")
        return self.group

    def declared_dimensions(self) -> tuple[str, str]:
        if self.precision is None:
            raise MappingError(f"{self.name}: missing PRECISION")
        if self.scale is None:
            raise MappingError(f"{self.name}: missing SCALE")
        return self.precision, self.scale

    def same_type(self, other: "Port") -> bool:
        return (self.datatype, self.precision, self.scale) == (other.datatype, other.precision, other.scale)


@dataclass(frozen=True)
class Definition:
    name: str
    type: str
    attributes: dict[str, str]
    ports: dict[str, Port]  # Declaration order matters for local variables.
    settings: dict[str, str]
    groups: tuple[dict[str, str], ...]
    field_dependencies: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Instance:
    name: str
    kind: Kind
    definition: Definition
    settings: dict[str, str]


@dataclass(frozen=True)
class Endpoint:
    instance: str
    port: str


@dataclass(frozen=True)
class Connector:
    source: Endpoint
    destination: Endpoint


@dataclass(frozen=True)
class Mapping:
    name: str
    instances: dict[str, Instance]
    connectors: tuple[Connector, ...]
    parameters: dict[str, dict[str, str]]
    single_partition_stages: frozenset[tuple[str, str]] = frozenset()
