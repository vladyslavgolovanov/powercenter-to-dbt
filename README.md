# PowerCenter to dbt converter

This Python tool reads the PowerCenter XML export and generates a DuckDB-backed dbt SQL model for a selected target. The supplied export has three mappings and sixteen targets. ElementTree reads definitions and connectors. Transformation handlers use the port lineage to build SQLGlot expressions.

## Run

From the repository root, using Python 3.12+ and uv, install the locked dependencies, inspect the target dependency order, and generate example models.

```sh
uv sync --locked
uv run python -m powercenter FLOWLINE_DEMO_JAFFLESHOP.xml
uv run python -m powercenter FLOWLINE_DEMO_JAFFLESHOP.xml --target STG_PRODUCTS
uv run python -m powercenter FLOWLINE_DEMO_JAFFLESHOP.xml --target STG_ORDERS --plain-sql --execution-year 2025
```

The CLI prints SQL to stdout. Save dbt output in the project's models directory using the exact target name, such as `STG_PRODUCTS.sql`. Declare the external tables under the dbt source `raw` or specify `--source-name`. Upstream models use `ref()`. Supply the Integration Service execution year for expressions that parse two-digit years.

## Verify

```sh
uv run pytest -q
uv run pytest -q tests/test_transformations.py
uv run pytest -q tests/test_xml_result_contract.py -k dbt
uv run ruff format --check powercenter tests
uv run ruff check powercenter tests
uv run mypy powercenter tests
```

The dbt test creates its own project and raw data, builds all sixteen models, checks dbt dependencies, and compares every output column with independent expected rows, including NULLs and duplicate multiplicity. Six XML mutation cases exercise instance and port renames, expressions, joins, grouping and stateful recurrence. One strict expected failure records the business expectation for product margin and perishability. The XML wires those columns to opposite outputs, and the conversion contract follows the XML.

## Assumptions and limits

The converter supports the eight transformation types and expression forms used by this export. The result represents the row stream arriving at the target. Oracle writer coercions, row rejection and physical connection identity can affect production results. For stateful counters, the converter requires a verified single partition and the complete XML sort order. Equal keys can assign different sequence numbers to individual rows across engines. A native PowerCenter run was unavailable. [Conversion details, supported forms, and known correctness risks](CONVERSION_NOTES.md)

## Working with the coding agent

We inspected the XML and vendor documentation, ran the reference Jaffle Shop project, and checked where its business logic overlapped. We then implemented parsing, dependency resolution, expressions and transformation handlers in stages. Independent fixtures, XML mutations and a dbt build checked behavior. A final code review drove regression fixes and a before-and-after SQL comparison across all targets.

One agent mistake surfaced when DuckDB returned false for `ISNULL(2) = ISNULL(2)`. The generated SQL let the equality bind incorrectly between two NULL predicates. Parenthesizing each predicate fixed the result, and the expression tests cover equal and unequal cases. [Expression regression tests](tests/test_expressions.py)

The conversation export includes the initial prompt, subsequent prompts, progress updates and replies through the final submission-check request. The copied exchange supplied in one user message is retained as received. [Actual agent conversation](AGENT_CONVERSATION.txt)
