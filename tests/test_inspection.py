from pathlib import Path

import pytest

from powercenter.dependencies import DependencyResolver
from powercenter.model import MappingError
from powercenter.reader import ExportReader

SAMPLE = Path(__file__).resolve().parents[1] / "FLOWLINE_DEMO_JAFFLESHOP.xml"
STAGING = {"STG_CUSTOMERS", "STG_LOCATIONS", "STG_ORDERS", "STG_ORDER_ITEMS", "STG_PRODUCTS", "STG_SUPPLIES"}
ITEM_INPUTS = {"STG_ORDERS", "STG_ORDER_ITEMS", "STG_PRODUCTS", "STG_SUPPLIES"}
EXPECTED = {
    "STG_CUSTOMERS": {"RAW_CUSTOMERS"},
    "STG_ORDERS": {"RAW_ORDERS"},
    "STG_LOCATIONS": {"RAW_STORES"},
    "STG_ORDER_ITEMS": {"RAW_ITEMS"},
    "STG_PRODUCTS": {"RAW_PRODUCTS"},
    "STG_SUPPLIES": {"RAW_SUPPLIES", "RAW_PRODUCTS"},
    "PRODUCTS": {"STG_PRODUCTS"},
    "SUPPLIES": {"STG_SUPPLIES"},
    "CUSTOMERS": {"STG_CUSTOMERS", "STG_ORDERS"},
    "ORDERS": ITEM_INPUTS,
    "ORDER_ITEMS": ITEM_INPUTS,
    "CUSTOMER_360": STAGING,
    "ORDER_FINANCIALS": STAGING,
    "ORDER_ITEM_ENRICHED": STAGING,
    "PRODUCT_DAILY_PERFORMANCE": STAGING,
    "STORE_DAILY_KPIS": STAGING,
}


def test_all_sample_targets_and_topological_orders() -> None:
    mappings = ExportReader().read(SAMPLE)
    plans = DependencyResolver().resolve(mappings)
    assert len(plans) == 16
    assert {p.target: set(p.sources) for p in plans} == EXPECTED
    seen: set[str] = set()
    for plan in plans:
        assert set(plan.upstream_targets) == EXPECTED[plan.target] & STAGING
        assert seen.issuperset(plan.upstream_targets)
        seen.add(plan.target)
        positions = {node: i for i, node in enumerate(plan.instance_order)}
        assert plan.instance_order[-1] == plan.instance
        mapping = next(m for m in mappings if m.name == plan.mapping)
        for edge in mapping.connectors:
            if edge.destination.instance in positions:
                assert positions[edge.source.instance] < positions[edge.destination.instance]
    assert plans == DependencyResolver().resolve(tuple(reversed(mappings)))


def test_sample_metadata_remains_available_to_compiler() -> None:
    staging, enriched, core = ExportReader().read(SAMPLE)
    assert sum(len(m.connectors) for m in (staging, enriched, core)) == 1066
    assert enriched.instances["ORDER_FINANCIALS1"].definition.name == "ORDER_FINANCIALS"
    assert enriched.parameters["$$RUN_DATE"]["DEFAULTVALUE"] == "12/31/2025 00:00:00"
    router = staging.instances["RTR_REGION"].definition
    assert router.ports["LOCATION_ID1"].ref_field == "LOCATION_ID"
    assert any(g["TYPE"] == "OUTPUT/DEFAULT" for g in router.groups)
    union = staging.instances["UN_REGIONS"].definition
    assert {"INPUTFIELD": "LOCATION_ID2", "OUTPUTFIELD": "LOCATION_ID"} in union.field_dependencies
    ports = core.instances["EXP_CUSTOMER_ORDER_NUM"].definition.ports
    assert [k for k, p in ports.items() if "LOCAL VARIABLE" in p.roles] == [
        "v_PREV_CUSTOMER_ID",
        "v_ORDER_SEQUENCE",
    ]
    assert "v_ORDER_SEQUENCE + 1" in ports["v_ORDER_SEQUENCE"].expression


# An unrelated source, target and qualifier with different port and instance names.
FIXTURE = """<POWERMART><REPOSITORY><FOLDER>
<SOURCE NAME="FEED" DATABASETYPE="Oracle"><SOURCEFIELD NAME="reading"/></SOURCE>
<TARGET NAME="SUMMARY"><TARGETFIELD NAME="value"/></TARGET>
<MAPPING NAME="measure">
<TRANSFORMATION NAME="scan" TYPE="Source Qualifier">
<TRANSFORMFIELD NAME="metric" PORTTYPE="INPUT/OUTPUT"/>
<TABLEATTRIBUTE NAME="Sql Query" VALUE=""/>
</TRANSFORMATION>
<INSTANCE NAME="sensor" TYPE="SOURCE" TRANSFORMATION_TYPE="Source Definition" TRANSFORMATION_NAME="FEED"/>
<INSTANCE NAME="q" TYPE="TRANSFORMATION" TRANSFORMATION_TYPE="Source Qualifier" TRANSFORMATION_NAME="scan"/>
<INSTANCE NAME="out" TYPE="TARGET" TRANSFORMATION_TYPE="Target Definition" TRANSFORMATION_NAME="SUMMARY"/>
<CONNECTOR FROMINSTANCE="sensor" FROMFIELD="reading" TOINSTANCE="q" TOFIELD="metric"/>
<CONNECTOR FROMINSTANCE="q" FROMFIELD="metric" TOINSTANCE="out" TOFIELD="value"/>
</MAPPING></FOLDER></REPOSITORY></POWERMART>"""


def test_independent_mapping(tmp_path: Path) -> None:
    path = tmp_path / "input.xml"
    path.write_text(FIXTURE)
    (mapping,) = ExportReader().read(path)
    (plan,) = DependencyResolver().resolve((mapping,))
    assert plan.instance_order == ("sensor", "q", "out")
    assert plan.sources == ("FEED",)
    assert plan.upstream_targets == ()
    assert mapping.connectors[1].source.port == "metric"
    assert mapping.connectors[1].destination.port == "value"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('TOFIELD="value"', 'TOFIELD="missing"', "unknown TO endpoint out.missing"),
        ('FROMINSTANCE="sensor"', 'FROMINSTANCE="absent"', "unknown FROM endpoint absent.reading"),
        ('PORTTYPE="INPUT/OUTPUT"', 'PORTTYPE="OUTPUT"', "not an INPUT port"),
        ('TRANSFORMATION_NAME="scan"', 'TRANSFORMATION_NAME="absent"', "unresolved definition"),
        ('NAME="q" TYPE=', 'NAME="out" TYPE=', "duplicate INSTANCE"),
        ('<TARGETFIELD NAME="value"/>', '<TARGETFIELD NAME="value"/><TARGETFIELD NAME="other"/>', "unconnected target"),
        ('FROMINSTANCE="sensor" FROMFIELD="reading"', 'FROMINSTANCE="q" FROMFIELD="metric"', "dependency cycle"),
        (
            "</MAPPING>",
            '<CONNECTOR FROMINSTANCE="sensor" FROMFIELD="reading" TOINSTANCE="out" TOFIELD="value"/></MAPPING>',
            "multiple connections",
        ),
        ('NAME="Sql Query" VALUE=""', 'NAME="Sql Query" VALUE="SELECT ("', "invalid Oracle SQL"),
        ('NAME="Sql Query" VALUE=""', 'NAME="Sql Query" VALUE="SELECT 1; SELECT 2"', "expected one query"),
        ('NAME="Sql Query" VALUE=""', 'NAME="Sql Query" VALUE="SELECT value FROM other"', "override lineage"),
        ("</FOLDER>", "</FOLDER><FOLDER/>", "expected one"),
        ("</POWERMART>", "", "invalid XML"),
    ],
)
def test_invalid_inputs(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = tmp_path / "bad.xml"
    path.write_text(FIXTURE.replace(old, new))
    with pytest.raises(MappingError, match=message):
        DependencyResolver().resolve(ExportReader().read(path))


def test_ambiguous_producer(tmp_path: Path) -> None:
    path = tmp_path / "two.xml"
    mapping = FIXTURE[FIXTURE.index("<MAPPING NAME=") : FIXTURE.index("</FOLDER>")]
    path.write_text(FIXTURE.replace("</FOLDER>", mapping.replace('NAME="measure"', 'NAME="second"') + "</FOLDER>"))
    with pytest.raises(MappingError, match="ambiguous producer for SUMMARY"):
        DependencyResolver().resolve(ExportReader().read(path))


def test_cross_mapping_cycle(tmp_path: Path) -> None:
    path = tmp_path / "cycle.xml"
    path.write_text(FIXTURE.replace('"FEED"', '"SUMMARY"'))
    with pytest.raises(MappingError, match="target definitions: dependency cycle"):
        DependencyResolver().resolve(ExportReader().read(path))


def test_port_is_an_immutable_snapshot_of_xml_attributes() -> None:
    from dataclasses import FrozenInstanceError
    from powercenter.model import Port

    attrs = {"NAME": "cost", "PORTTYPE": "INPUT/OUTPUT/MASTER", "NULLABLE": "NULL"}
    port = Port.from_attributes(attrs)
    attrs["NAME"] = "changed"
    assert port.name == "cost" and port.roles == {"INPUT", "OUTPUT", "MASTER"}
    assert dict(port.metadata) == {"NULLABLE": "NULL"}
    with pytest.raises(FrozenInstanceError):
        setattr(port, "name", "changed")
