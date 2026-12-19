"""Smoke tests verifying package skeleton, CLI parser, and container dependencies."""

from __future__ import annotations

import multiarm_world as mw
import pydantic

import multiarm_dataset_gen as mdg
from multiarm_dataset_gen.cli import build_parser


def test_package_and_dependencies_importable() -> None:
    assert mdg.__version__ == "0.1.0"
    assert mw.SCHEMA_VERSION == "1.0"
    assert pydantic.__version__.startswith("2.")


def test_cli_subcommands_registered() -> None:
    parser = build_parser()
    for cmd in ("run", "dry-run", "view", "verify"):
        args = parser.parse_args([cmd])
        assert args.command == cmd
