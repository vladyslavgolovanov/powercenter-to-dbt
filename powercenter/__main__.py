"""Inspect a PowerCenter export from the command line."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .dependencies import DependencyResolver
from .model import MappingError
from .reader import ExportReader
from .transformations.compiler import TargetCompiler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--target", help="compile a target definition to a dbt SQL model on stdout")
    parser.add_argument("--plain-sql", action="store_true", help="bind sources as local DuckDB tables")
    parser.add_argument("--source-name", default="raw", help="dbt source for external tables")
    parser.add_argument("--execution-year", type=int, help="PowerCenter service year for YY parsing")
    args = parser.parse_args()
    try:
        mappings = ExportReader().read(args.xml, target=args.target)
        plans = DependencyResolver().resolve(mappings)
        if args.target:
            plan = next((p for p in plans if p.target == args.target), None)
            if plan is None:
                raise MappingError(f"unknown target {args.target!r}")
            mapping = next(m for m in mappings if m.name == plan.mapping)
            compiler = TargetCompiler(
                mapping, plan, dbt=not args.plain_sql, execution_year=args.execution_year, source_name=args.source_name
            )
            print(compiler.sql())
            return
    except (OSError, MappingError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps([asdict(plan) for plan in plans], indent=2))


if __name__ == "__main__":
    main()
