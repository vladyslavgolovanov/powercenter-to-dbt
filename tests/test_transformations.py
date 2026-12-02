from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

import duckdb
import pytest
from sqlglot import exp, parse_one

from powercenter.dependencies import DependencyResolver
from powercenter.expressions.compiler import PreviousRowRequired
from powercenter.model import MappingError
from powercenter.reader import ExportReader
from powercenter.transformations.compiler import TargetCompiler

FIXTURES = Path(__file__).parent / "fixtures"
EXPORT = FIXTURES.parents[1] / "FLOWLINE_DEMO_JAFFLESHOP.xml"


def compiler(target: str, xml: Path = EXPORT, *, dbt: bool = False) -> TargetCompiler:
    mappings = ExportReader().read(xml)
    plan = next(p for p in DependencyResolver().resolve(mappings) if p.target == target)
    return TargetCompiler(next(m for m in mappings if m.name == plan.mapping), plan, execution_year=2025, dbt=dbt)


def test_all_sample_targets_on_raw_fixture() -> None:
    mappings = ExportReader().read(EXPORT)
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        counts = {}
        for plan in DependencyResolver().resolve(mappings):
            m = next(m for m in mappings if m.name == plan.mapping)
            build = TargetCompiler(m, plan, execution_year=2025)
            query = build.sql()
            assert query == build.sql()
            db.execute(f'CREATE TABLE "{plan.target}" AS {query}')
            result = db.execute(f'SELECT * FROM "{plan.target}"')
            assert [c[0] for c in result.description] == list(m.instances[plan.instance].definition.ports)
            counts[plan.target] = len(result.fetchall())
        assert counts == {
            "STG_CUSTOMERS": 2,
            "STG_PRODUCTS": 1,
            "STG_ORDERS": 1,
            "STG_ORDER_ITEMS": 2,
            "STG_LOCATIONS": 3,
            "STG_SUPPLIES": 2,
            "CUSTOMERS": 1,
            "ORDERS": 1,
            "ORDER_FINANCIALS": 1,
            "PRODUCTS": 1,
            "SUPPLIES": 2,
            "ORDER_ITEMS": 2,
            "ORDER_ITEM_ENRICHED": 2,
            "PRODUCT_DAILY_PERFORMANCE": 1,
            "STORE_DAILY_KPIS": 1,
            "CUSTOMER_360": 1,
        }
        assert db.sql("select PRODUCT_PRICE, PRODUCT_PRICE_CENTS from STG_PRODUCTS").fetchone() == (2000, 20)
        assert db.sql("select ORDER_TOTAL, ORDER_TOTAL_CENTS from STG_ORDERS").fetchone() == (5500, 55)
        assert db.sql("select CUSTOMER_ID,LIFETIME_SPEND from CUSTOMERS").fetchall() == [("C", 5500)]
        assert db.sql("select REGION from STG_LOCATIONS order by LOCATION_ID").fetchall() == [
            ("AMER",),
            ("APAC",),
            ("EMEA",),
        ]
        assert db.sql("select SUPPLY_COST_PER_PRODUCT from ORDER_ITEMS").fetchall() == [(4,), (4,)]
        assert db.sql(
            "select UNITS_SOLD,REVENUE,COGS,GROSS_PROFIT,MARGIN_PCT,PERISHABLE_SALES_FLAG from PRODUCT_DAILY_PERFORMANCE"
        ).fetchone() == (2, 4000, 8, 3992, 1, Decimal("0.998"))
        assert db.sql("select ORDERS_COUNT,UNIQUE_CUSTOMERS,HIGH_VALUE_ORDERS from STORE_DAILY_KPIS").fetchone() == (
            1,
            0,
            1,
        )
        assert db.sql("select COUNT_LIFETIME_ORDERS,RECENCY_DAYS,RFM_SCORE from CUSTOMER_360").fetchone() == (
            1,
            30,
            313,
        )


def test_router_overlap_null_default_and_union_bag() -> None:
    with duckdb.connect() as db:
        db.execute("create table readings as select * from (values (12),(12),(3),(-1),(NULL)) v(value)")
        rows = db.execute(compiler("classified", FIXTURES / "routes.xml").sql()).fetchall()
    assert Counter(rows) == {(12,): 4, (3,): 1, (-1,): 1, (None,): 1}


@pytest.mark.parametrize(
    ("join_type", "expected"),
    [
        ("Normal Join", [("S", "P"), ("S", "P")]),
        ("Master Outer Join", [("S", "P"), ("S", "P"), ("other", "X")]),
        ("Detail Outer Join", [("S", "P"), ("S", "P"), (None, None)]),
        ("Full Outer Join", [("S", "P"), ("S", "P"), ("other", "X"), (None, None)]),
    ],
)
def test_joiner_uses_port_roles_and_preserves_duplicates(
    join_type: str, expected: list[tuple[str | None, str | None]]
) -> None:
    build = compiler("STG_SUPPLIES")
    build.mapping.instances["JNR_SUPPLIES_PRODUCTS"].settings["Join Type"] = join_type
    with duckdb.connect() as db:
        db.execute(
            "create table RAW_SUPPLIES as select * from (values ('S','a',100,'N','P'),('other','b',100,'Y','X')) t(ID,NAME,COST,PERISHABLE,SKU)"
        )
        db.execute("create table RAW_PRODUCTS as select * from (values ('P'),('P'),('orphan')) t(SKU)")
        rows = db.execute(f"SELECT SUPPLY_ID,PRODUCT_ID FROM ({build.sql()})").fetchall()
    assert Counter(rows) == Counter(expected)


def test_sort_keys_direction_nulls_and_case_survive_target_rename(tmp_path: Path) -> None:
    xml = ET.parse(EXPORT)
    field = xml.find(".//TARGET[@NAME='STG_LOCATIONS']/TARGETFIELD[@NAME='LOCATION_ID']")
    edge = xml.find(".//CONNECTOR[@TOINSTANCE='STG_LOCATIONS'][@TOFIELD='LOCATION_ID']")
    assert field is not None and edge is not None
    field.set("NAME", "display_id")
    edge.set("TOFIELD", "display_id")
    path = tmp_path / "renamed.xml"
    xml.write(path, encoding="utf-8")
    build = compiler("STG_LOCATIONS", path)
    sorter = build.mapping.instances["SRT_LOC_AFTER"]
    sorter.settings.update({"Case Sensitive": "NO", "Null Treated Low": "YES"})
    ports = sorter.definition.ports
    ports["LOCATION_ID"] = replace(ports["LOCATION_ID"], sort_direction="DESCENDING")
    ports["LOCATION_NAME"] = replace(ports["LOCATION_NAME"], is_sort_key=True)
    sql = build.sql()
    outer = parse_one(sql, read="duckdb")
    keys = outer.args["order"].expressions
    assert len(keys) == 2 and isinstance(keys[0].this, exp.Lower)
    assert keys[0].this.this.name == "display_id"
    with duckdb.connect() as db:
        db.execute("""create table RAW_STORES as select id,name, TIMESTAMP '2024-01-01' OPENED_AT,0.12 TAX_RATE from
                (values ('b','q'),('A','2'),('a','1'),(NULL,'last')) t(id,name)""")
        assert [(r[0], r[1]) for r in db.execute(sql).fetchall()] == [
            ("b", "q"),
            ("a", "1"),
            ("A", "2"),
            (None, "last"),
        ]


def test_dbt_relations_and_unsupported_custom_template() -> None:
    assert '{{ source("raw", "RAW_CUSTOMERS") }}' in compiler("STG_CUSTOMERS", dbt=True).sql()
    assert '{{ ref("STG_CUSTOMERS") }}' in compiler("CUSTOMERS", dbt=True).sql()
    build = compiler("classified", FIXTURES / "routes.xml")
    build.mapping.instances["union"].definition.attributes["TEMPLATENAME"] = "other"
    with pytest.raises(MappingError, match="unsupported custom template"):
        build.sql()


def test_aggregation_retains_unprojected_group_keys(tmp_path: Path) -> None:
    # Two distinct product names share a product ID and day. Expose only UNITS_SOLD on the target.
    root = ET.parse(EXPORT)
    target = root.find(".//TARGET[@NAME='PRODUCT_DAILY_PERFORMANCE']")
    mapping = root.find(".//MAPPING[@NAME='m_FL_JS_MARTS_ENRICHED']")
    assert target is not None and mapping is not None
    for field in target.findall("TARGETFIELD"):
        if field.get("NAME") != "UNITS_SOLD":
            target.remove(field)
    for edge in mapping.findall("CONNECTOR[@TOINSTANCE='PRODUCT_DAILY_PERFORMANCE']"):
        if edge.get("TOFIELD") != "UNITS_SOLD":
            mapping.remove(edge)
    path = tmp_path / "units.xml"
    root.write(path, encoding="utf-8")
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("INSERT INTO RAW_PRODUCTS SELECT SKU,'Another name',TYPE,PRICE,DESCRIPTION FROM RAW_PRODUCTS")
        for plan in DependencyResolver().resolve(ExportReader().read(EXPORT)):
            if plan.mapping.endswith("STAGING_FULL"):
                db.execute(f"CREATE TABLE {plan.target} AS {compiler(plan.target).sql()}")
        assert db.execute(compiler("PRODUCT_DAILY_PERFORMANCE", path).sql()).fetchall() == [(2,), (2,)]


def test_filter_changes_rows_on_its_branch_only() -> None:
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        for plan in DependencyResolver().resolve(ExportReader().read(EXPORT)):
            if plan.mapping.endswith("STAGING_FULL"):
                db.execute(f"CREATE TABLE {plan.target} AS {compiler(plan.target).sql()}")
        build = compiler("STORE_DAILY_KPIS")
        assert len(db.execute(build.sql()).fetchall()) == 1
        build.mapping.instances["FIL_LOCS"].settings["Filter Condition"] = "ISNULL(LOCATION_ID)"
        # The outer Joiner also produces unmatched location rows with NULL aggregate-side IDs.
        rejected = db.execute(build.sql()).fetchall()
        assert Counter((r[0], r[1]) for r in rejected) == {(None, "South"): 1, (None, "West"): 1}
        assert len(db.execute(compiler("PRODUCT_DAILY_PERFORMANCE").sql()).fetchall()) == 1


def test_order_counters_follow_xml_order_and_reset_on_null() -> None:
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        # Different order totals put equal-key peers in different Router branches.
        db.execute("""CREATE OR REPLACE TABLE RAW_ORDERS AS SELECT id,customer,
            TIMESTAMP '2025-12-01' ORDERED_AT, 'L' STORE_ID, amount SUBTOTAL, 0 TAX_PAID, amount ORDER_TOTAL FROM
            (VALUES ('o','C',10),('O','C',200),('Q','Z',300),('n1',NULL,100),('n2',NULL,100)) t(id,customer,amount)""")
        db.execute("CREATE OR REPLACE TABLE RAW_ITEMS AS SELECT id, id ORDER_ID, 'P' SKU FROM RAW_ORDERS")
        for plan in DependencyResolver().resolve(ExportReader().read(EXPORT)):
            if plan.mapping.endswith("STAGING_FULL"):
                db.execute(f"CREATE TABLE {plan.target} AS {compiler(plan.target).sql()}")
        for target, tied, last in [("ORDERS", {2, 3}, 4), ("ORDER_FINANCIALS", {1, 2}, 3)]:
            query = compiler(target).sql()
            rows = db.execute(f"SELECT ORDER_ID,CUSTOMER_ORDER_NUMBER FROM ({query})").fetchall()
            values = dict(rows)
            if target == "ORDERS":
                assert len(rows) == 5
                assert values["n1"] == values["n2"] == 1
            else:
                # The enriched item-to-customer join drops unmatched master rows upstream.
                assert len(rows) == 3 and set(values) == {"o", "O", "Q"}
            assert {values["o"], values["O"]} == tied
            assert values["Q"] == last
            if target == "ORDER_FINANCIALS":
                assert (
                    dict(db.execute(f"SELECT ORDER_ID,ORDER_VALUE_BAND FROM ({query})").fetchall())["o"] == "STANDARD"
                )


def test_counter_requires_supported_recurrence_and_partition_evidence(tmp_path: Path) -> None:
    build = compiler("ORDERS")
    ports = build.mapping.instances["EXP_CUSTOMER_ORDER_NUM"].definition.ports
    counter = ports["v_ORDER_SEQUENCE"]
    ports[counter.name] = replace(counter, expression=counter.expression.replace("+ 1", "+ 2"))
    with pytest.raises(PreviousRowRequired, match="previous-row"):
        build.sql()
    xml = ET.parse(EXPORT)
    setting = xml.find(".//CONFIG/ATTRIBUTE[@NAME='Number of Partitions']")
    assert setting is not None
    setting.set("VALUE", "2")
    path = tmp_path / "partitioned.xml"
    xml.write(path, encoding="utf-8")
    with pytest.raises(PreviousRowRequired, match="single-partition"):
        compiler("ORDER_FINANCIALS", path).sql()


def test_product_price_connector_lineage_on_fractional_conversion() -> None:
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("UPDATE RAW_PRODUCTS SET PRICE=1234")
        assert db.execute(
            "SELECT PRODUCT_PRICE, PRODUCT_PRICE_CENTS FROM (" + compiler("STG_PRODUCTS").sql() + ")"
        ).fetchone() == (1234, 12.34)


def test_renamed_counter_uses_its_parsed_condition(tmp_path: Path) -> None:
    xml = ET.parse(EXPORT)
    transform = xml.find(".//MAPPING[@NAME='m_FL_JS_MARTS_CORE']/TRANSFORMATION[@NAME='EXP_CUSTOMER_ORDER_NUM']")
    assert transform is not None
    state = transform.find("TRANSFORMFIELD[@NAME='v_ORDER_SEQUENCE']")
    output = transform.find("TRANSFORMFIELD[@NAME='CUSTOMER_ORDER_NUMBER']")
    assert state is not None and output is not None
    state.set("NAME", "running_units")
    state.set("EXPRESSION", "IIF(ORDER_ID != 'b', running_units + 1, 1)")
    output.set("EXPRESSION", "running_units")
    path = tmp_path / "counter.xml"
    xml.write(path, encoding="utf-8")
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("""CREATE OR REPLACE TABLE RAW_ORDERS AS SELECT x.id,customer,ordered_at,store_id,subtotal,tax_paid,order_total
                     FROM RAW_ORDERS CROSS JOIN (VALUES ('a'),('b'),('c'),('d')) x(id)""")
        db.execute("CREATE OR REPLACE TABLE RAW_ITEMS AS SELECT id,id ORDER_ID,'P' SKU FROM RAW_ORDERS")
        for plan in DependencyResolver().resolve(ExportReader().read(path)):
            if plan.mapping.endswith("STAGING_FULL"):
                db.execute(f"CREATE TABLE {plan.target} AS {compiler(plan.target, path).sql()}")
        query = compiler("ORDERS", path).sql()
        assert db.execute(f"SELECT CUSTOMER_ORDER_NUMBER FROM ({query}) ORDER BY ORDER_ID").fetchall() == [
            (1,),
            (1,),
            (2,),
            (3,),
        ]


def test_null_input_price_default() -> None:
    build = compiler("STG_PRODUCTS")
    ports = build.mapping.instances["EXP_PRODUCTS"].definition.ports
    ports["PRICE"] = replace(ports["PRICE"], default="100")
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("UPDATE RAW_PRODUCTS SET PRICE=NULL")
        assert db.sql(f"SELECT PRODUCT_PRICE, PRODUCT_PRICE_CENTS FROM ({build.sql()})").fetchall() == [(100, 1)]


@pytest.mark.parametrize("delimiter", ["{{", "{%", "{#"])
def test_dbt_template_boundary(delimiter: str) -> None:
    build = compiler("STG_PRODUCTS", dbt=True)
    ports = build.mapping.instances["EXP_PRODUCTS"].definition.ports
    ports["PRODUCT_NAME"] = replace(ports["PRODUCT_NAME"], expression=repr(delimiter))
    with pytest.raises(MappingError, match="Jinja"):
        build.sql()


def test_qualified_source_collision(tmp_path: Path) -> None:
    xml = ET.parse(EXPORT)
    source = xml.find(".//SOURCE[@NAME='STG_PRODUCTS']")
    assert source is not None
    source.set("OWNERNAME", "ARCHIVE")
    path = tmp_path / "archive.xml"
    xml.write(path)
    with pytest.raises(MappingError, match="ARCHIVE"):
        compiler("PRODUCTS", path, dbt=True).sql()


def test_reject_bare_column_inside_mixed_aggregate() -> None:
    build = compiler("ORDER_ITEMS")
    ports = build.mapping.instances["AGG_SUPPLIES_BY_PRODUCT"].definition.ports
    port = ports["SUPPLY_COST_PER_PRODUCT"]
    ports[port.name] = replace(port, expression=port.expression + " + IS_PERISHABLE")
    with pytest.raises(MappingError, match="IS_PERISHABLE"):
        build.sql()


def test_cli_target_isolated_from_unrelated_invalid_branch(tmp_path: Path) -> None:
    import subprocess
    import sys

    xml = ET.parse(EXPORT)
    mapping = xml.find(".//MAPPING[@NAME='m_FL_JS_STAGING_FULL']")
    assert mapping is not None
    edge = mapping.find("CONNECTOR[@TOINSTANCE='STG_SUPPLIES']")
    assert edge is not None
    mapping.remove(edge)
    path = tmp_path / "partial.xml"
    xml.write(path)
    cmd = [sys.executable, "-m", "powercenter", str(path)]
    result = subprocess.run([*cmd, "--target", "STG_CUSTOMERS"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '{{ source("raw", "RAW_CUSTOMERS") }}' in result.stdout
    assert subprocess.run(cmd, capture_output=True).returncode == 1


@pytest.mark.parametrize(("default", "expected"), [("NULL", None), ("7", 7)])
def test_expression_output_default_only_on_error(default: str, expected: int | None) -> None:
    build = compiler("STG_PRODUCTS")
    ports = build.mapping.instances["EXP_PRODUCTS"].definition.ports
    ports["PRODUCT_PRICE"] = replace(ports["PRODUCT_PRICE"], expression="1 / PRICE", default=default)
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("INSERT INTO RAW_PRODUCTS SELECT 'Q',NAME,TYPE,NULL,DESCRIPTION FROM RAW_PRODUCTS")
        db.execute("UPDATE RAW_PRODUCTS SET PRICE=0 WHERE SKU='P'")
        assert db.sql(f"SELECT PRODUCT_PRICE_CENTS FROM ({build.sql()}) ORDER BY PRODUCT_ID").fetchall() == [
            (expected,),
            (None,),
        ]


def test_input_error_default_rejects_null_on_unprojected_port() -> None:
    build = compiler("STG_PRODUCTS")
    ports = build.mapping.instances["EXP_PRODUCTS"].definition.ports
    ports["DESCRIPTION"] = replace(ports["DESCRIPTION"], default="ERROR('missing description')")
    ports["PRODUCT_DESCRIPTION"] = replace(ports["PRODUCT_DESCRIPTION"], expression="'constant'")
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        db.execute("INSERT INTO RAW_PRODUCTS SELECT 'Q',NAME,TYPE,PRICE,NULL FROM RAW_PRODUCTS")
        assert db.sql(f"SELECT PRODUCT_ID FROM ({build.sql()})").fetchall() == [("P",)]


def test_template_boundary_applies_to_identifiers_and_macro_arguments() -> None:
    build = compiler("STG_PRODUCTS", dbt=True)
    build.source_name = "raw{%tag"
    with pytest.raises(MappingError, match="Jinja"):
        build.sql()
    build.source_name = "raw"
    sink = build.mapping.instances[build.plan.instance].definition
    # Change an emitted identifier while keeping its connector intact.
    from powercenter.model import Endpoint

    name = "description{#literal"
    sink.ports[name] = replace(sink.ports.pop("PRODUCT_DESCRIPTION"), name=name)
    edges = build.incoming[build.plan.instance]
    for index, edge in enumerate(edges):
        if edge.destination.port == "PRODUCT_DESCRIPTION":
            edges[index] = replace(edge, destination=Endpoint(build.plan.instance, name))
    with pytest.raises(MappingError, match="Jinja"):
        build.sql()
    build.dbt = False
    with duckdb.connect() as db:
        db.execute((FIXTURES / "raw_shop.sql").read_text())
        assert name in db.sql(build.sql()).columns


def test_expression_requires_declared_output_precision() -> None:
    build = compiler("STG_PRODUCTS")
    ports = build.mapping.instances["EXP_PRODUCTS"].definition.ports
    ports["PRODUCT_PRICE"] = replace(ports["PRODUCT_PRICE"], precision=None)
    with pytest.raises(MappingError, match="PRECISION"):
        build.sql()


def test_order_prefix_can_order_results_but_cannot_number_rows() -> None:
    from powercenter.transformations.streams import SortKey, Stream

    keys = tuple(SortKey(name, False, True, False) for name in ("first", "middle", "last"))
    stream = Stream(exp.table_("items"), keys)
    prefix = stream.project_order({"first": "a", "last": "c"}).project_order({"a": "x", "c": "z"})
    assert [key.port for key in prefix.order] == ["x"]
    assert prefix.ordered_select(["x"]).args["order"].expressions[0].this.name == "x"
    with pytest.raises(PreviousRowRequired, match="complete XML sort order"):
        prefix.numbered_select(["x"])
    renamed = stream.project_order({"first": "a", "middle": "b", "last": "c"})
    _, ordinal = renamed.numbered_select(["_PWC_ORDINAL", "_pwc_ordinal_"])
    assert ordinal == "_pwc_ordinal__"
