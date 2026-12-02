"""Independent row oracles for the row stream arriving at each XML target."""

from collections import Counter
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

import duckdb
import pytest

from powercenter.dependencies import DependencyResolver
from powercenter.reader import ExportReader
from powercenter.transformations.compiler import TargetCompiler

type Row = tuple[str | int | Decimal | datetime | None, ...]

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "FLOWLINE_DEMO_JAFFLESHOP.xml"
RAW = ROOT / "tests/fixtures/raw_shop.sql"
D = Decimal
DAY = datetime(2025, 12, 1)
OPEN = datetime(2024, 1, 2)
KIND = " Jaffle "
IDS = ("I1", "I1", "I2")
PRODUCT = ("P", "Pie", KIND, 20, 2000, None, 1, 0)
SUPPLIES: list[Row] = [("S1", "Flour", 100, 1, 0, "P"), ("S2", "Cheese", 300, 3, 1, "P")]


def raw_data(db: duckdb.DuckDBPyConnection) -> None:
    db.execute(RAW.read_text())
    db.execute("INSERT INTO RAW_ITEMS SELECT * FROM RAW_ITEMS WHERE ID='I1'")
    db.execute("UPDATE RAW_PRODUCTS SET DESCRIPTION=NULL")
    db.execute("UPDATE RAW_ORDERS SET SUBTOTAL=20000,TAX_PAID=10000,ORDER_TOTAL=30000")


# Price and order amount ports cross at the staging targets. Core ORDERS divides
# the already divided columns again. CUSTOMER_360 rotates its three spend ports.
# Each of the three item rows contributes 2000 revenue, 4 cost and 1996 profit.
EXPECTED: dict[str, list[Row]] = {
    "STG_CUSTOMERS": [("C", "Cora"), ("Z", "Zero Orders")],
    "STG_PRODUCTS": [PRODUCT],
    "STG_SUPPLIES": SUPPLIES,
    "STG_ORDER_ITEMS": [(i, "O", "P") for i in IDS],
    "STG_ORDERS": [("O", "C", "L", DAY, 200, 100, 300, 20000, 10000, 30000)],
    "STG_LOCATIONS": [
        ("L", "East", OPEN, D(".15"), "EMEA"),
        ("B", "West", OPEN, D(".09"), "APAC"),
        ("A", "South", OPEN, D(".08"), "AMER"),
    ],
    "PRODUCTS": [PRODUCT],
    "SUPPLIES": SUPPLIES,
    "ORDER_ITEMS": [(i, "O", "P", DAY, "Pie", KIND, 2000, 1, 0, 4, 1) for i in IDS],
    "ORDERS": [("O", "C", "L", DAY, 2, 1, 3, 6000, 12, 1, 0, 1)],
    "CUSTOMERS": [("C", "Cora", 1, DAY, DAY, 30000, 20000, 10000, "new")],
    "ORDER_ITEM_ENRICHED": [
        (
            i,
            "O",
            "P",
            "C",
            "Cora",
            "L",
            "East",
            "EMEA",
            DAY,
            "Pie",
            KIND,
            2000,
            1,
            0,
            2000,
            4,
            1996,
            D(".998"),
            300,
            2300,
            1,
        )
        for i in IDS
    ],
    "ORDER_FINANCIALS": [
        ("O", "C", "L", DAY, 20000, 10000, 30000, 3, 6000, 12, 5988, D(".998"), D(".5"), 3, 0, 1, 0, 1, "HIGH")
    ],
    # XML connectors 2542–2543 assign the flag to MARGIN_PCT and the ratio to PERISHABLE_SALES_FLAG.
    "PRODUCT_DAILY_PERFORMANCE": [("P", "Pie", KIND, DAY, 3, 6000, 12, 5988, 1, D(".998"))],
    "STORE_DAILY_KPIS": [("L", "East", "EMEA", DAY, 1, 0, 30000, 20000, 10000, 12, 5988, D(".2994"), 30000, 1, 1)],
    "CUSTOMER_360": [
        ("C", "Cora", 1, DAY, DAY, 30000, 20000, 10000, 12, 5988, 30000, 1, "new", 30, 3, 1, 3, 313, "STANDARD")
    ],
}


def materialize(db: duckdb.DuckDBPyConnection, path: Path, stop: str | None = None) -> list[str]:
    mappings = {m.name: m for m in ExportReader().read(path)}
    targets = []
    for plan in DependencyResolver().resolve(tuple(mappings.values())):
        query = TargetCompiler(mappings[plan.mapping], plan, execution_year=2025).sql()
        db.execute(f'CREATE TABLE "{plan.target}" AS {query}')
        targets.append(plan.target)
        if plan.target == stop:
            break
    return targets


def test_all_target_bags() -> None:
    with duckdb.connect() as db:
        raw_data(db)
        targets = materialize(db, EXPORT)
        assert Counter(targets) == Counter(EXPECTED.keys())
        differences = {}
        for target in targets:
            actual = Counter(db.table(target).fetchall())
            wanted = Counter(EXPECTED[target])
            if actual != wanted:
                differences[target] = {"missing": wanted - actual, "unexpected": actual - wanted}
        assert not differences, differences


def required_element(parent: ET.Element, path: str) -> ET.Element:
    element = parent.find(path)
    assert element is not None, path
    return element


@pytest.mark.parametrize("mutation", ["instance", "port", "expression", "join", "group", "recurrence"])
def test_xml_mutation(mutation: str, tmp_path: Path) -> None:
    tree = ET.parse(EXPORT)
    staging = required_element(tree.getroot(), ".//MAPPING[@NAME='m_FL_JS_STAGING_FULL']")
    core = required_element(tree.getroot(), ".//MAPPING[@NAME='m_FL_JS_MARTS_CORE']")
    target = "STG_PRODUCTS"
    expected = EXPECTED[target]
    if mutation == "instance":
        for element in tree.getroot().iter():
            for attr in ("FROMINSTANCE", "TOINSTANCE", "SINSTANCENAME", "TRANSFORMATIONINSTANCENAME"):
                if element.get(attr) == "EXP_PRODUCTS":
                    element.set(attr, "normalize_inventory")
        required_element(staging, "INSTANCE[@NAME='EXP_PRODUCTS']").set("NAME", "normalize_inventory")
    elif mutation == "port":
        required_element(staging, "TRANSFORMATION[@NAME='EXP_PRODUCTS']/TRANSFORMFIELD[@NAME='PRODUCT_PRICE']").set(
            "NAME", "unit_cost"
        )
        required_element(staging, "CONNECTOR[@FROMINSTANCE='EXP_PRODUCTS'][@FROMFIELD='PRODUCT_PRICE']").set(
            "FROMFIELD", "unit_cost"
        )
    elif mutation == "expression":
        required_element(staging, "TRANSFORMATION[@NAME='EXP_PRODUCTS']/TRANSFORMFIELD[@NAME='PRODUCT_PRICE']").set(
            "EXPRESSION", "PRICE/50"
        )
        expected = [("P", "Pie", KIND, 40, 2000, None, 1, 0)]
    elif mutation == "join":
        required_element(
            staging, "TRANSFORMATION[@NAME='JNR_SUPPLIES_PRODUCTS']/TABLEATTRIBUTE[@NAME='Join Condition']"
        ).set("VALUE", "SKU1 != SKU")
        target = "STG_SUPPLIES"
        expected = [("S3", "No product", 900, 9, 1, "missing")]
    elif mutation == "group":
        field = required_element(
            tree.getroot(), ".//TRANSFORMATION[@NAME='AGG_BY_PRODUCT_DAY']/TRANSFORMFIELD[@NAME='ORDER_ITEM_ID']"
        )
        field.attrib.update(PORTTYPE="INPUT/OUTPUT", EXPRESSIONTYPE="GROUPBY", EXPRESSION="ORDER_ITEM_ID")
        target = "PRODUCT_DAILY_PERFORMANCE"
        expected = [("P", "Pie", KIND, DAY, n, 2000 * n, 4 * n, 1996 * n, 1, D(".998")) for n in (1, 2)]
    else:
        state = required_element(
            core, "TRANSFORMATION[@NAME='EXP_CUSTOMER_ORDER_NUM']/TRANSFORMFIELD[@NAME='v_ORDER_SEQUENCE']"
        )
        state.set("EXPRESSION", "IIF(ORDER_ID != 'b', v_ORDER_SEQUENCE + 1, 1)")
        target = "ORDERS"
    path = tmp_path / "mutation.xml"
    tree.write(path, encoding="utf-8")
    with duckdb.connect() as db:
        raw_data(db)
        if mutation == "recurrence":
            db.execute("""CREATE OR REPLACE TABLE RAW_ORDERS AS SELECT x.id,customer,ordered_at,store_id,
                          subtotal,tax_paid,order_total FROM RAW_ORDERS CROSS JOIN (VALUES ('a'),('b'),('c')) x(id)""")
            db.execute("CREATE OR REPLACE TABLE RAW_ITEMS AS SELECT id,id ORDER_ID,'P' SKU FROM RAW_ORDERS")
        materialize(db, path, stop=target)
        if mutation == "recurrence":
            assert db.sql("select ORDER_ID,CUSTOMER_ORDER_NUMBER from ORDERS order by 1").fetchall() == [
                ("a", 1),
                ("b", 1),
                ("c", 2),
            ]
        else:
            assert Counter(db.table(target).fetchall()) == Counter(expected)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Source XML crosses the margin and perishable flag at PRODUCT_DAILY_PERFORMANCE.",
)
def test_product_daily_performance_business_meaning() -> None:
    """Business expectation: margin is 5988 / 6000 and a perishable supply sets the flag to 1."""
    with duckdb.connect() as db:
        raw_data(db)
        materialize(db, EXPORT, stop="PRODUCT_DAILY_PERFORMANCE")
        rows = db.sql("SELECT MARGIN_PCT, PERISHABLE_SALES_FLAG FROM PRODUCT_DAILY_PERFORMANCE").fetchall()
    assert rows == [(D(".998"), 1)]


def test_dbt_build_all_target_bags(tmp_path: Path) -> None:
    import json
    import os
    import shutil
    import subprocess
    import sys

    warehouse = tmp_path / "contract.duckdb"
    with duckdb.connect(str(warehouse)) as db:
        db.execute("CREATE SCHEMA landing")
        db.execute("SET schema = 'landing'")
        raw_data(db)
    models = tmp_path / "models"
    models.mkdir()
    (tmp_path / "dbt_project.yml").write_text("name: contract\nversion: '1.0'\nprofile: contract\n")
    (tmp_path / "profiles.yml").write_text(
        f"contract:\n  target: test\n  outputs:\n    test:\n      type: duckdb\n      path: {warehouse}\n      threads: 1\n"
    )
    sources = ["RAW_CUSTOMERS", "RAW_ITEMS", "RAW_ORDERS", "RAW_PRODUCTS", "RAW_STORES", "RAW_SUPPLIES"]
    (models / "sources.yml").write_text(
        "version: 2\nsources:\n  - name: raw\n    schema: landing\n    tables:\n"
        + "".join(f"      - name: {source}\n" for source in sources)
    )
    mappings = ExportReader().read(EXPORT)
    plans = DependencyResolver().resolve(mappings)
    for plan in plans:
        mapping = next(m for m in mappings if m.name == plan.mapping)
        (models / f"{plan.target}.sql").write_text(TargetCompiler(mapping, plan, dbt=True, execution_year=2025).sql())
    executable = shutil.which("dbt", path=str(Path(sys.executable).parent))
    assert executable, "Install the locked dev dependencies with uv sync --locked"
    run = subprocess.run(
        [executable, "build", "--profiles-dir", str(tmp_path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        env={**os.environ, "DBT_SEND_ANONYMOUS_USAGE_STATS": "false"},
    )
    assert run.returncode == 0, run.stdout + run.stderr
    manifest = json.loads((tmp_path / "target/manifest.json").read_text())
    for plan in plans:
        dependencies = {
            f"model.contract.{name}" if name in plan.upstream_targets else f"source.contract.raw.{name}"
            for name in plan.sources
        }
        assert set(manifest["parent_map"][f"model.contract.{plan.target}"]) == dependencies, plan.target
    with duckdb.connect(str(warehouse), read_only=True) as db:
        for target, expected in EXPECTED.items():
            assert Counter(db.table(target).fetchall()) == Counter(expected), target
