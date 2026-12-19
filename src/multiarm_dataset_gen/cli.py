"""CLI entrypoints (`run`, `dry-run`, `view`, `verify`) and command orchestration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for `multiarm-dataset-gen`.

    职责：
      注册无状态四子命令（``run`` / ``dry-run`` / ``view`` / ``verify``）及其主要参数：
        - ``run``：``--output / -o`` 在执行阶段必填；
        - ``dry-run``：无 ``--suite`` 时使用默认上下文（``num_goals=4``、``tier="dry_run"``、
          ``split="dry_run"``、``master_seed=0``、默认 ``ProblemRulesSpec`` /
          ``SamplingBudgets``）；提供 ``--suite`` 时继承清单配置，显式参数可覆盖；
        - ``verify``：全 ``PASSED`` 返回 0，存在 ``FAILED`` 或 ``INCONCLUSIVE`` 返回非零退出码
          并分项打印汇总计数。
    """
    parser = argparse.ArgumentParser(
        prog="multiarm-dataset-gen",
        description="Stateless CLI dataset generator and read-only Viser inspector.",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. run: generate a formal dataset suite into an output directory.
    p_run = sub.add_parser("run", help="Generate a dataset suite into an output directory.")
    p_run.add_argument("suite", nargs="?", default=None, help="Path to suite.yaml.")
    p_run.add_argument(
        "-o",
        "--output",
        default=None,
        help="Destination dataset directory (refuses overwrite unless --overwrite is set).",
    )
    p_run.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing non-empty output directory.",
    )
    p_run.add_argument(
        "-j",
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    p_run.add_argument(
        "--save-trace",
        default=None,
        help="Optional output path to save diagnostic SampleTrace JSON.",
    )

    # 2. dry-run: fast diagnostic sampling without writing formal Problem files.
    p_dry = sub.add_parser(
        "dry-run", help="Run fast diagnostic sampling without writing formal problems."
    )
    p_dry.add_argument("recipe", nargs="?", default=None, help="Path to recipe.yaml.")
    p_dry.add_argument(
        "-n",
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to draw for diagnostic summary (default: 10).",
    )
    p_dry.add_argument(
        "--suite",
        default=None,
        help="Optional suite.yaml to inherit default_rules, budgets, tiers, and master_seed.",
    )
    p_dry.add_argument(
        "--tier",
        default=None,
        help="Tier name (from --suite) or goal count override context.",
    )
    p_dry.add_argument(
        "--split",
        default="dry_run",
        help="Split label for deterministic substream derivation (default: dry_run).",
    )
    p_dry.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional master_seed override (defaults to suite master_seed or 0).",
    )
    p_dry.add_argument(
        "--trace-out",
        default=None,
        help="Optional path to write diagnostic SampleTrace JSON for `view --mode diagnostic`.",
    )

    # 3. view: read-only Viser 3D inspector.
    p_view = sub.add_parser("view", help="Open the read-only Viser 3D inspector.")
    p_view.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to recipe.yaml, diagnostic trace JSON, or problem.yaml.",
    )
    p_view.add_argument(
        "--mode",
        choices=("recipe", "diagnostic", "sample"),
        default="sample",
        help="Inspection view mode (default: sample).",
    )
    p_view.add_argument(
        "--layer",
        choices=("region_aggregated", "sample_attempt"),
        default="region_aggregated",
        help="Diagnostic layer when --mode diagnostic is active (default: region_aggregated).",
    )
    p_view.add_argument("--host", default="127.0.0.1", help="Viser bind host (default: 127.0.0.1).")
    p_view.add_argument("--port", type=int, default=8080, help="Viser bind port (default: 8080).")

    # 4. verify: independent consumer-side dataset/problem verifier.
    p_verify = sub.add_parser("verify", help="Independently verify a generated dataset.")
    p_verify.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Path to generated dataset directory (containing manifest.yaml) or a problem.yaml.",
    )
    p_verify.add_argument(
        "-j",
        "--workers",
        type=int,
        default=1,
        help="Number of parallel verification workers (default: 1).",
    )
    p_verify.add_argument(
        "--penetration-tol",
        type=float,
        default=1e-4,
        help="Stage A fixed-layout penetration tolerance in meters (default: 1e-4).",
    )
    p_verify.add_argument(
        "--dls-seeds",
        type=int,
        default=16,
        help="Number of uniform joint-box seeds for DLS IK arms (default: 16).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point.

    职责：
      解析命令行参数并分发至 ``run`` / ``dry-run`` / ``view`` / ``verify`` 子命令；
      未指定子命令时打印帮助并返回 ``0``。

    边界情况与失败方式：
      - 缺少子命令必需目标参数时打印错误并返回非零退出码（不静默跳过）。
      - 底层校验或生成耗尽错误时打印明确诊断信息并返回非零退出码。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    raise NotImplementedError(f"Command '{args.command}' is not yet implemented.")
