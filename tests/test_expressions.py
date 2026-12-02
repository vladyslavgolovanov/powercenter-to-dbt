from datetime import datetime
from pathlib import Path

import duckdb
import pytest
from sqlglot import exp

from powercenter.expressions.compiler import PortCompiler, PreviousRowRequired
from powercenter.expressions.parser import ExpressionError, ExpressionParser
from powercenter.expressions.translation import Family, Translator, Value
from powercenter.model import Definition, Port
from powercenter.reader import ExportReader


def sql(source: str, **bindings: Value) -> str:
    return Translator(bindings).translate(ExpressionParser(source).parse()).sql()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("9-(3-1)", 7),
        ("8/4/2", 1),
        ("-2 * -(3+1)", 8),
        ("false OR true AND false", False),
        ("NULL AND FALSE", False),
        ("NULL OR FALSE", None),
        ("NOT ISNULL(NULL)", False),
        ("NULL = NULL", None),
        ("NOT 1 = 2", False),
        ("NOT (1 = 2)", True),
        ("ISNULL('')", False),
        ("ISNULL(2) = ISNULL(2)", True),
        ("ISNULL(2) = ISNULL(NULL)", False),
        ("IIF(0, 7)", 0),
        ("IIF(-2, 'yes', 'no')", "yes"),
        ("IIF(FALSE,'str')", ""),
        ("IIF(NULL, 5, 6)", 6),
        ("IIF(1=0, 5, NULL)", None),
        ("IIF(.15 >= 0.15, 'A', IIF(.09 >= .09, 'B', 'C'))", "A"),
        ("UPPER(LTRIM(RTRIM('  jAffle  ')))", "JAFFLE"),
        ("IIF(1=1,0,1/0)", 0),
        ("NULL / 0", None),
    ],
)
def test_execute_scalar(source: str, expected: object) -> None:
    assert duckdb.sql("SELECT " + sql(source)).fetchall() == [(expected,)]


def test_precedence_is_powercenter_not_sql() -> None:
    parsed = ExpressionParser("NOT flag = other").parse()
    assert isinstance(parsed, exp.EQ)
    assert isinstance(parsed.this, exp.Not)
    assert isinstance(ExpressionParser("NOT (flag = other)").parse(), exp.Not)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "A +",
        "2 3",
        "A = = B",
        "F(,1)",
        "F(1,)",
        "F(1",
        "(A))",
        "'unterminated",
        "'a''b'",
        "$$",
        "1; SELECT 1",
        "1--2",
        "a::int",
        "1.2.3",
        "AND 3",
        "*",
    ],
)
def test_malformed_input(source: str) -> None:
    with pytest.raises(ExpressionError, match="offset"):
        ExpressionParser(source).parse()


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("BOGUS(1)", "unsupported function"),
        ("COUNT(*)", "requires an Aggregator"),
        ("IIF(1)", "expects"),
        ("x", "unbound port"),
        ("$$MISSING", "unbound port"),
        ("'10'+2", "requires number"),
        ("IIF('X',1,2)", "condition requires"),
        ("IIF(0,'YES',0)", "incompatible"),
        ("UPPER(1)", "requires string"),
        ("TRUNC(12)", "requires date"),
        ("TO_CHAR(NULL, 'YYYY')", "mask"),
        ("DATE_DIFF(NULL,NULL,'HH')", "day-truncated"),
        ("TO_DATE('02-02-20','DD-MM-YY')", "round trip"),
    ],
)
def test_invalid_semantics(source: str, message: str) -> None:
    with pytest.raises(ExpressionError, match=message):
        sql(source)


def test_division_by_zero_fails_explicitly() -> None:
    with pytest.raises(duckdb.InvalidInputException, match="division by zero"):
        duckdb.sql("SELECT " + sql("1/0")).fetchall()


def test_identifier_is_bound_once_and_quoted_at_emission() -> None:
    binding = Value(exp.column('select "units"', quoted=True), Family.NUMBER)
    result = sql("order + ORDER", order=binding)
    assert duckdb.sql(f'SELECT {result} FROM (SELECT 2 AS "select ""units""")').fetchall() == [(4,)]


def test_aggregates_preserve_null_and_duplicate_rows() -> None:
    t = Translator({"x": Value(exp.column("x"), Family.NUMBER)}, aggregates=True)
    expressions = ["COUNT(*)", "COUNT(x)", "SUM(x)", "MIN(x)", "MAX(x)", "SUM(IIF(ISNULL(x), 1, 0))"]
    columns = ", ".join(t.translate(ExpressionParser(s).parse()).sql() for s in expressions)
    assert duckdb.sql(f"SELECT {columns} FROM (VALUES (NULL),(2),(2)) t(x)").fetchall() == [(3, 2, 4, 2, 2, 1)]
    with pytest.raises(ExpressionError, match="nested"):
        t.translate(ExpressionParser("SUM(MAX(x))").parse())


def test_date_difference_direction_and_execution_century() -> None:
    bindings = {
        "d": Value(exp.cast(exp.Literal.string("1999-02-02 12:34:56"), "timestamp"), Family.DATE),
        "$$RUN_DATE": Value(exp.cast(exp.Literal.string("1999-02-01"), "timestamp"), Family.DATE),
    }
    src = "TO_DATE(TO_CHAR(d, 'DD-MM-YY'), 'DD-MM-YY')"
    node = ExpressionParser(src).parse()
    with pytest.raises(ExpressionError, match="execution year"):
        Translator(bindings).translate(node)
    for year, expected in [(1980, 1999), (2025, 2099)]:
        result = Translator(bindings, execution_year=year).translate(node)
        assert duckdb.sql("SELECT " + result.sql()).fetchall() == [(datetime(expected, 2, 2),)]
    assert duckdb.sql("SELECT " + sql("DATE_DIFF(TRUNC($$RUN_DATE),TRUNC(d),'DD')", **bindings)).fetchall() == [(-1,)]


def test_forward_reads_and_dependent_outputs_require_state() -> None:
    def var(name: str, expression: str) -> Port:
        return Port(
            name=name,
            roles=frozenset({"LOCAL VARIABLE"}),
            expression=expression,
            datatype="integer",
            precision="10",
            scale="0",
        )

    ports = {"early": var("early", "late"), "late": var("late", "1"), "depends": var("depends", "early + 1")}
    compiler = PortCompiler(Definition("history", "Expression", {}, ports, {}, (), ()))
    for port in ["early", "depends"]:
        with pytest.raises(PreviousRowRequired, match="reads previous-row value of late"):
            compiler.compile_port(port)
    assert compiler.compile_port("late").value.sql() == "1"


SAMPLE = Path(__file__).resolve().parents[1] / "FLOWLINE_DEMO_JAFFLESHOP.xml"


def test_whole_export_expression_inventory() -> None:
    counts = {"port": 0, "group": 0, "condition": 0}
    blocked = set()
    for mapping in ExportReader().read(SAMPLE):
        run_date = Value(exp.cast(exp.Literal.string("2025-12-31"), "timestamp"), Family.DATE)
        for instance in mapping.instances.values():
            if instance.kind != "TRANSFORMATION":
                continue
            definition = instance.definition
            compiler = PortCompiler(definition, parameters={"$$RUN_DATE": run_date}, execution_year=2025)
            # Exercise DuckDB binding and NULL evaluation for every rendered expression.
            types = {
                "date/time": "TIMESTAMP",
                "decimal": "DECIMAL",
                "double": "DOUBLE",
                "integer": "INTEGER",
                "string": "VARCHAR",
            }
            columns = []
            for name, port in definition.ports.items():
                if port.roles & {"INPUT", "LOCAL VARIABLE"}:
                    dtype = types[port.datatype]
                    if dtype == "DECIMAL":
                        dtype = f"DECIMAL({port.precision},{port.scale})"
                    columns.append(f'CAST(NULL AS {dtype}) AS "{name}"')
            relation = " FROM (SELECT " + ", ".join(columns) + ")"
            for name, port in definition.ports.items():
                if not port.expression:
                    continue
                try:
                    compiled = compiler.compile_port(name)
                except PreviousRowRequired:
                    blocked.add((mapping.name, instance.name, name))
                else:
                    assert len(duckdb.sql("SELECT " + compiled.value.sql() + relation).fetchall()) == 1
                    for assignment in compiled.locals:
                        assert assignment.value.sql()
                    counts["port"] += 1
            for group in definition.groups:
                if source := group.get("EXPRESSION"):
                    assert compiler.compile(source).value.family == Family.BOOL
                    counts["group"] += 1
            for setting in ["Join Condition", "Filter Condition"]:
                if source := definition.settings.get(setting):
                    assert compiler.compile(source).value.family == Family.BOOL
                    counts["condition"] += 1
    assert counts == {"port": 380, "group": 5, "condition": 17}
    assert blocked == {
        (mapping, "EXP_CUSTOMER_ORDER_NUM", port)
        for mapping in ["m_FL_JS_MARTS_CORE", "m_FL_JS_MARTS_ENRICHED"]
        for port in ["v_ORDER_SEQUENCE", "CUSTOMER_ORDER_NUMBER"]
    }


def test_marker_observes_current_row_assignments() -> None:
    mapping = next(m for m in ExportReader().read(SAMPLE) if m.name.endswith("ENRICHED"))
    compiler = PortCompiler(mapping.instances["EXP_MARK_FIRST_CUSTOMER"].definition)
    compiled = compiler.compile_port("IS_FIRST_CUSTOMER")
    assert [a.name for a in compiled.locals] == [
        "v_PREV_LOCATION",
        "v_PREV_DAY",
        "v_PREV_CUSTOMER",
        "v_IS_FIRST_CUSTOMER",
    ]
    rows = """SELECT * FROM (VALUES (1,'A',DATE '2025-01-01','X'),(2,'A',DATE '2025-01-01','X'),
              (3,'A',DATE '2025-01-01','Y'),(4,'A',DATE '2025-01-01',NULL))
              t(seq, LOCATION_ID, ORDERED_AT_DAY, CUSTOMER_ID)"""
    for assignment in compiled.locals:
        rows = f'SELECT *, {assignment.value.sql()} AS "{assignment.name}" FROM ({rows})'
    assert duckdb.sql(f"SELECT {compiled.value.sql()} FROM ({rows}) ORDER BY seq").fetchall() == [
        (0,),
        (0,),
        (0,),
        (1,),
    ]
