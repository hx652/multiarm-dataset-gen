"""CLI entrypoints (`run`, `dry-run`, `view`, `verify`) and command orchestration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for `multiarm-dataset-gen`."""
    parser = argparse.ArgumentParser(
        prog="multiarm-dataset-gen",
        description="Stateless CLI dataset generator and read-only Viser inspector.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="Generate a dataset suite into an output directory.")
    sub.add_parser("dry-run", help="Run fast diagnostic sampling without writing formal problems.")
    sub.add_parser("view", help="Open the read-only Viser 3D inspector.")
    sub.add_parser("verify", help="Independently verify a generated dataset.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    raise NotImplementedError(f"Command '{args.command}' is not yet implemented.")
