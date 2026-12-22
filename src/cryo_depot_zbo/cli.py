"""Command-line interface for cryo-depot-zbo.

Runs the full screening assessment on a YAML mission config and prints an
ASCII-safe summary to stdout, with optional JSON and Markdown output files.

Exit codes:
    0  PASSIVE_VIABLE or ZBO_RECOMMENDED (or MARGINAL without --strict)
    1  RISK (or MARGINAL with --strict)
    2  missing, unreadable, or invalid YAML config
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from .config import MissionConfig
from .report import format_summary, run_assessment

DEFAULT_CONFIG = "configs/default_leo_lh2_depot.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cryo-depot-zbo",
        description="Cryogenic propellant depot ZBO screening tool.",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG,
        help="Path to YAML mission config (default: %(default)s)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write report.to_dict() as formatted JSON",
    )
    parser.add_argument(
        "--md-out",
        default=None,
        help="Optional path to write report.to_markdown() as UTF-8 Markdown",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat MARGINAL depot status as exit code 1",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = MissionConfig.from_yaml(args.config)
    except (FileNotFoundError, OSError, yaml.YAMLError, ValidationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report = run_assessment(config)
    print(format_summary(report))

    if args.json_out:
        path = Path(args.json_out)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2, allow_nan=False)
    if args.md_out:
        path = Path(args.md_out)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(report.to_markdown())

    status = report.cryocooler.depot_status
    if status == "RISK":
        return 1
    if status == "MARGINAL" and args.strict:
        return 1
    return 0
