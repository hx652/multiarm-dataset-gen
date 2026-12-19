"""CLI entrypoints (`run`, `dry-run`, `view`, `verify`) and command orchestration."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import multiarm_world as mw
import yaml

from . import __version__
from .config import (
    ProblemRulesSpec,
    Recipe,
    SamplingBudgets,
    load_recipe,
    load_recipe_with_text,
    load_suite,
    load_suite_with_text,
)
from .generate import generate_one
from .manifest import load_manifest_entries
from .output import (
    Manifest,
    ManifestEntry,
    ProvenanceMetadata,
    write_dataset,
    write_diagnostic_trace,
    write_problem_atomic,
)
from .sampling import draw_plan
from .score import ScoreAccumulator, make_report, merge, score
from .trace import GoalOutcomeBucket, SampleTrace
from .verify import VerifyStatus, verify_dataset, verify_problem
from .view import DiagnosticLayer, ViewConfig, ViewMode, serve_view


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
        help=(
            "Tier name from --suite; without --suite, only sets the tier label and "
            "deterministic seed context (num_goals remains 4)."
        ),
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
        default=None,
        help="Inspection view mode (auto-detected from target if omitted).",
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


@dataclass(frozen=True, slots=True)
class _RunWorkItem:
    recipe_json: str
    tier: str
    num_goals: int
    split: str
    sample_idx: int
    master_seed: int
    rules_spec_json: str
    budgets_json: str
    output_dir: str
    keep_trace: bool


_WORKER_SCENE_CACHE: dict[str, mw.SceneModel] = {}


def _init_worker_cache() -> None:
    _WORKER_SCENE_CACHE.clear()


_ALLOWED_DATASET_TOP_LEVEL = frozenset(
    {"manifest.yaml", "report.yaml", "problems", "provenance", "traces"}
)
_REQUIRED_DATASET_FILES = ("manifest.yaml", "report.yaml")
_REQUIRED_DATASET_DIRS = ("problems", "provenance")


def _is_recognized_dataset_dir(path: Path) -> bool:
    """Return True iff ``path`` is a non-symlink directory matching the dataset layout."""
    if not path.is_dir() or path.is_symlink():
        return False
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    entry_names = {entry.name for entry in entries}
    if not entry_names.issubset(_ALLOWED_DATASET_TOP_LEVEL):
        return False
    for name in _REQUIRED_DATASET_FILES:
        file_path = path / name
        if file_path.is_symlink() or not file_path.is_file():
            return False
    for name in _REQUIRED_DATASET_DIRS:
        dir_path = path / name
        if dir_path.is_symlink() or not dir_path.is_dir():
            return False
    traces_path = path / "traces"
    if traces_path.exists() or traces_path.is_symlink():
        if traces_path.is_symlink() or not traces_path.is_dir():
            return False
    try:
        load_manifest_entries(path / "manifest.yaml")
    except (FileNotFoundError, ValueError, OSError):
        return False
    return True


def _validate_output_dir(
    output_dir: Path,
    *,
    overwrite: bool,
    protected_paths: Sequence[Path],
) -> None:
    if output_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {output_dir}")
    resolved_out = output_dir.resolve()
    for src in protected_paths:
        resolved_src = src.resolve()
        if resolved_src == resolved_out or resolved_src.is_relative_to(resolved_out):
            raise ValueError(
                f"Output directory {output_dir} must not contain input file {src}."
            )
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {output_dir}")
    if not any(output_dir.iterdir()):
        return
    if not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} already exists and is non-empty "
            "(pass --overwrite to overwrite)."
        )
    if not _is_recognized_dataset_dir(output_dir):
        raise ValueError(
            f"Refusing to overwrite non-dataset directory {output_dir} "
            "(failed dataset layout or manifest validation)."
        )


def _find_lexical_inside_output(lexical_trace: Path, resolved_out: Path) -> Path | None:
    """Return ``lexical_trace`` relative to ``resolved_out`` before following internal symlinks."""
    if lexical_trace.is_relative_to(resolved_out):
        return lexical_trace.relative_to(resolved_out)
    for ancestor in lexical_trace.parents:
        try:
            if ancestor.resolve() == resolved_out:
                return lexical_trace.relative_to(ancestor)
        except OSError:
            continue
    return None


def _check_no_symlinks_under(base: Path, rel: Path) -> None:
    current = base
    for part in rel.parts:
        if part == ".":
            continue
        if part == "..":
            break
        current = current / part
        if current.is_symlink():
            raise ValueError(
                "Diagnostic trace path must not traverse symlinks inside output directory: "
                f"{current}"
            )


def _validate_trace_out_path(
    trace_path: str | Path,
    *,
    input_files: Sequence[Path],
    output_dir: Path | None = None,
) -> Path:
    """Validate and resolve a diagnostic trace output path for ``run`` and ``dry-run``."""
    raw_str = str(trace_path)
    if not raw_str or not raw_str.strip():
        raise ValueError("Diagnostic trace path must not be empty.")
    raw_path = Path(raw_str)
    if raw_path.is_symlink():
        raise ValueError(f"Diagnostic trace path must not be a symlink: {raw_path}")
    if raw_path.exists() and raw_path.is_dir():
        raise ValueError(f"Diagnostic trace path must not be an existing directory: {raw_path}")

    resolved_trace = raw_path.resolve()
    if resolved_trace.exists() and resolved_trace.is_dir():
        raise ValueError(f"Diagnostic trace path must not be an existing directory: {raw_path}")
    for ancestor in resolved_trace.parents:
        if ancestor.exists() and not ancestor.is_dir():
            raise ValueError(
                f"Diagnostic trace parent path is not a directory: {ancestor}"
            )

    for src in input_files:
        if resolved_trace == src.resolve():
            raise ValueError(
                f"Diagnostic trace path {raw_path} must not overwrite input file {src}."
            )
    if output_dir is not None:
        resolved_out = output_dir.resolve()
        # Check unnormalized path first so `traces/symlink/../escape.json` cannot
        # bypass symlink detection via lexical normalization.
        unnormalized_abs = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        unnorm_rel = _find_lexical_inside_output(unnormalized_abs, resolved_out)
        if unnorm_rel is not None:
            _check_no_symlinks_under(resolved_out, unnorm_rel)

        # Classify internal-vs-external using the lexical path before following any
        # symlinks inside output_dir.
        lexical_trace = Path(os.path.normpath(os.path.abspath(raw_path)))
        lexical_rel = _find_lexical_inside_output(lexical_trace, resolved_out)
        if lexical_rel is not None:
            if lexical_rel == Path("."):
                raise ValueError(
                    f"Diagnostic trace path {raw_path} must not equal output directory "
                    f"{output_dir}."
                )
            _check_no_symlinks_under(resolved_out, lexical_rel)
            if lexical_rel.parts[0] != "traces" or len(lexical_rel.parts) < 2:
                raise ValueError(
                    f"Diagnostic trace path {raw_path} inside output_dir must be placed "
                    f"strictly under {resolved_out / 'traces'}."
                )

        if resolved_trace == resolved_out:
            raise ValueError(
                f"Diagnostic trace path {raw_path} must not equal output directory {output_dir}."
            )
        if resolved_out.is_relative_to(resolved_trace):
            raise ValueError(
                f"Diagnostic trace path {raw_path} must not be an ancestor of "
                f"output directory {output_dir}."
            )
        if resolved_trace.is_relative_to(resolved_out):
            traces_root = resolved_out / "traces"
            if resolved_trace == traces_root or not resolved_trace.is_relative_to(traces_root):
                raise ValueError(
                    f"Diagnostic trace path {raw_path} inside output_dir must be placed "
                    f"strictly under {traces_root}."
                )
    return resolved_trace


def _build_problem_rules(spec: ProblemRulesSpec) -> mw.ProblemRules:
    return mw.ProblemRules(
        position_tolerance_m=spec.position_tolerance_m,
        orientation_tolerance_rad=math.radians(spec.orientation_tolerance_deg),
        must_stop=spec.must_stop,
        return_home=spec.return_home,
        home_joint_tolerance_rad=(
            None
            if spec.home_joint_tolerance_deg is None
            else math.radians(spec.home_joint_tolerance_deg)
        ),
        home_joint_tolerance_m=spec.home_joint_tolerance_m,
    )


def _get_git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        return commit or None
    except (OSError, subprocess.SubprocessError):
        return None


def _execute_run_item(
    item: _RunWorkItem,
) -> tuple[ManifestEntry | None, ScoreAccumulator, SampleTrace | None, str | None]:
    recipe = Recipe.model_validate_json(item.recipe_json)
    rules_spec = ProblemRulesSpec.model_validate_json(item.rules_spec_json)
    budgets = SamplingBudgets.model_validate_json(item.budgets_json)
    rules = _build_problem_rules(rules_spec)

    cache_key = str(Path(recipe.scene).resolve())
    scene_model = _WORKER_SCENE_CACHE.get(cache_key)
    if scene_model is None:
        scene_model = mw.SceneModel.load_file(cache_key)
        _WORKER_SCENE_CACHE[cache_key] = scene_model

    plan = draw_plan(
        recipe,
        master_seed=item.master_seed,
        tier=item.tier,
        split=item.split,
        sample_idx=item.sample_idx,
        num_goals=item.num_goals,
    )
    problem, trace = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=Path(recipe.scene),
        rules=rules,
        budgets=budgets,
        master_seed=item.master_seed,
    )
    acc = score(trace, recipe)

    entry: ManifestEntry | None = None
    exhausted_id: str | None = None
    if problem is not None:
        rel_path = Path("problems") / recipe.scene_id / item.tier / item.split / (
            f"{plan.sample_id}.yaml"
        )
        write_problem_atomic(problem, Path(item.output_dir) / rel_path)
        entry = ManifestEntry(
            sample_id=plan.sample_id,
            scene_id=recipe.scene_id,
            tier=item.tier,
            split=item.split,
            sample_idx=item.sample_idx,
            obstacle_count=len(plan.obstacles),
            problem=rel_path.as_posix(),
        )
    else:
        exhausted_id = plan.sample_id
    return entry, acc, (trace if item.keep_trace else None), exhausted_id


def _publish_staging_dir(staging_dir: Path, output_dir: Path, *, overwrite: bool) -> None:
    if not output_dir.exists():
        os.rename(staging_dir, output_dir)
        return
    is_empty = output_dir.is_dir() and not any(output_dir.iterdir())
    if not is_empty and not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} already exists (pass --overwrite to overwrite)."
        )
    if not is_empty and not _is_recognized_dataset_dir(output_dir):
        raise ValueError(
            f"Refusing to overwrite non-dataset directory {output_dir} "
            "(failed dataset layout or manifest validation)."
        )
    backup_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.backup_", dir=output_dir.parent)
    )
    backup_dir.rmdir()
    os.rename(output_dir, backup_dir)
    try:
        os.rename(staging_dir, output_dir)
    except Exception:
        os.rename(backup_dir, output_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def _cmd_run(args: argparse.Namespace) -> int:
    if not args.suite:
        print("Error: `run` requires a <suite> YAML path.", file=sys.stderr)
        return 2
    if not args.output:
        print("Error: `run` requires --output / -o <dir>.", file=sys.stderr)
        return 2
    if args.workers < 1:
        print(f"Error: --workers must be >= 1, got {args.workers!r}.", file=sys.stderr)
        return 2

    suite_path = Path(args.suite).resolve()
    raw_output_dir = Path(args.output)
    if raw_output_dir.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {raw_output_dir}")
    output_dir = raw_output_dir.resolve()

    # Read and parse each YAML input once so provenance archives the exact parsed text.
    suite, suite_text = load_suite_with_text(suite_path)
    recipes_by_id: dict[str, Recipe] = {}
    recipe_sources: dict[str, Path] = {}
    recipe_texts: dict[str, str] = {}
    protected_inputs: list[Path] = [suite_path]
    for recipe_path_str in suite.recipes:
        recipe_path = Path(recipe_path_str).resolve()
        recipe, frozen_recipe_text = load_recipe_with_text(recipe_path)
        if recipe.scene_id in recipes_by_id:
            print(f"Error: duplicate scene_id {recipe.scene_id!r} in suite.", file=sys.stderr)
            return 1
        recipes_by_id[recipe.scene_id] = recipe
        recipe_sources[recipe.scene_id] = recipe_path
        recipe_texts[recipe.scene_id] = frozen_recipe_text
        protected_inputs.append(recipe_path)
        protected_inputs.append(Path(recipe.scene).resolve())

    _validate_output_dir(
        output_dir,
        overwrite=args.overwrite,
        protected_paths=protected_inputs,
    )

    keep_trace = args.save_trace is not None
    trace_out_path: Path | None = None
    trace_rel_inside_output: Path | None = None
    if keep_trace:
        trace_out_path = _validate_trace_out_path(
            args.save_trace,
            input_files=protected_inputs,
            output_dir=output_dir,
        )
        if trace_out_path.is_relative_to(output_dir):
            trace_rel_inside_output = trace_out_path.relative_to(output_dir)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging_", dir=output_dir.parent)
    )
    rules_spec_json = suite.default_rules.model_dump_json()
    budgets_json = suite.budgets.model_dump_json()

    work_items: list[_RunWorkItem] = []
    for scene_id in sorted(recipes_by_id.keys()):
        recipe = recipes_by_id[scene_id]
        recipe_json = recipe.model_dump_json()
        for tier_name, num_goals in suite.tiers.items():
            for split_name, count in suite.splits.items():
                for sample_idx in range(count):
                    work_items.append(
                        _RunWorkItem(
                            recipe_json=recipe_json,
                            tier=tier_name,
                            num_goals=num_goals,
                            split=split_name,
                            sample_idx=sample_idx,
                            master_seed=suite.master_seed,
                            rules_spec_json=rules_spec_json,
                            budgets_json=budgets_json,
                            output_dir=str(staging_dir),
                            keep_trace=keep_trace,
                        )
                    )

    entries: list[ManifestEntry] = []
    accumulators: list[ScoreAccumulator] = []
    traces: list[SampleTrace] = []
    exhausted_ids: list[str] = []

    try:
        if args.workers == 1:
            _init_worker_cache()
            for entry, acc, trace, exhausted_id in (
                _execute_run_item(item) for item in work_items
            ):
                accumulators.append(acc)
                if trace is not None:
                    traces.append(trace)
                if exhausted_id is not None:
                    exhausted_ids.append(exhausted_id)
                elif entry is not None:
                    entries.append(entry)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker_cache,
            ) as pool:
                for entry, acc, trace, exhausted_id in pool.map(_execute_run_item, work_items):
                    accumulators.append(acc)
                    if trace is not None:
                        traces.append(trace)
                    if exhausted_id is not None:
                        exhausted_ids.append(exhausted_id)
                    elif entry is not None:
                        entries.append(entry)

        merged_acc = merge(accumulators)
        report = make_report(merged_acc, recipes=recipes_by_id)

        if report.exhausted_samples > 0:
            if trace_out_path is not None and trace_rel_inside_output is None:
                write_diagnostic_trace(
                    traces,
                    trace_out_path,
                    scene_paths={sid: r.scene for sid, r in recipes_by_id.items()},
                    recipes=recipes_by_id,
                )
            print(
                f"Error: {report.exhausted_samples}/{report.total_samples} sample(s) exhausted "
                f"sampling budgets (examples: {exhausted_ids[:5]}).",
                file=sys.stderr,
            )
            return 1

        entries.sort(key=lambda e: (e.scene_id, e.tier, e.split, e.sample_idx))
        manifest = Manifest(
            manifest_version="1.0",
            suite_name=suite.suite_name,
            robot_track=suite.robot_track,
            master_seed=suite.master_seed,
            generator_version=__version__,
            entries=tuple(entries),
        )
        provenance = ProvenanceMetadata(
            generator_version=__version__,
            multiarm_world_schema_version=mw.SCHEMA_VERSION,
            created_at_utc=datetime.now(UTC).isoformat(),
            git_commit=_get_git_commit(),
        )
        write_dataset(
            staging_dir,
            manifest=manifest,
            report=report,
            suite_source=suite_path,
            recipe_sources=recipe_sources,
            provenance=provenance,
            overwrite=True,
            suite_text=suite_text,
            recipe_texts=recipe_texts,
        )
        if trace_rel_inside_output is not None:
            write_diagnostic_trace(
                traces,
                staging_dir / trace_rel_inside_output,
                scene_paths={sid: r.scene for sid, r in recipes_by_id.items()},
                recipes=recipes_by_id,
            )
        elif trace_out_path is not None:
            # Write external trace before publishing so a failed trace write never replaces
            # an existing dataset; if dataset publish subsequently fails, the external trace
            # remains as a diagnostic record.
            write_diagnostic_trace(
                traces,
                trace_out_path,
                scene_paths={sid: r.scene for sid, r in recipes_by_id.items()},
                recipes=recipes_by_id,
            )
        _publish_staging_dir(staging_dir, output_dir, overwrite=args.overwrite)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    print(
        f"Generated {len(entries)} problems into {output_dir} "
        f"(accepted={report.accepted_samples}, exhausted={report.exhausted_samples})."
    )
    return 0


def _cmd_dry_run(args: argparse.Namespace) -> int:
    if not args.recipe:
        print("Error: `dry-run` requires a <recipe> YAML path.", file=sys.stderr)
        return 2
    if args.num_samples < 1:
        print(f"Error: --num-samples must be >= 1, got {args.num_samples!r}.", file=sys.stderr)
        return 2

    recipe_path = Path(args.recipe).resolve()
    recipe = load_recipe(recipe_path)
    input_files = [recipe_path, Path(recipe.scene).resolve()]
    if args.suite:
        suite_path = Path(args.suite).resolve()
        input_files.append(suite_path)
        suite = load_suite(suite_path)
        rules_spec = suite.default_rules
        budgets = suite.budgets
        master_seed = args.seed if args.seed is not None else suite.master_seed
        if args.tier is not None:
            if args.tier not in suite.tiers:
                print(
                    f"Error: tier {args.tier!r} not found in suite {args.suite!r} "
                    f"(available: {sorted(suite.tiers.keys())}).",
                    file=sys.stderr,
                )
                return 2
            tier_name = args.tier
            num_goals = suite.tiers[tier_name]
        else:
            tier_name, num_goals = next(iter(suite.tiers.items()))
    else:
        rules_spec = ProblemRulesSpec()
        budgets = SamplingBudgets()
        master_seed = args.seed if args.seed is not None else 0
        tier_name = args.tier if args.tier is not None else "dry_run"
        num_goals = 4

    trace_out_path: Path | None = None
    if args.trace_out is not None:
        trace_out_path = _validate_trace_out_path(args.trace_out, input_files=input_files)

    rules = _build_problem_rules(rules_spec)
    scene_model = mw.SceneModel.load_file(recipe.scene)

    accumulators: list[ScoreAccumulator] = []
    traces: list[SampleTrace] = []
    for sample_idx in range(args.num_samples):
        plan = draw_plan(
            recipe,
            master_seed=master_seed,
            tier=tier_name,
            split=args.split,
            sample_idx=sample_idx,
            num_goals=num_goals,
        )
        _problem, trace = generate_one(
            scene_model,
            recipe,
            plan,
            scene_path=Path(recipe.scene),
            rules=rules,
            budgets=budgets,
            master_seed=master_seed,
        )
        accumulators.append(score(trace, recipe))
        traces.append(trace)

    report = make_report(merge(accumulators), recipes={recipe.scene_id: recipe})
    print(
        f"dry-run {recipe.scene_id} (tier={tier_name}, num_goals={num_goals}, "
        f"split={args.split}, seed={master_seed}, n={report.total_samples}): "
        f"accepted={report.accepted_samples}, exhausted={report.exhausted_samples}"
    )
    for row in report.arm_region_stats:
        counts = " ".join(f"{b.value}={row.bucket_counts[b]}" for b in GoalOutcomeBucket)
        print(f"  {row.arm_id}/{row.region_id} (total={row.total_proposals}): {counts}")

    if trace_out_path is not None:
        write_diagnostic_trace(
            traces,
            trace_out_path,
            scene_paths={recipe.scene_id: recipe.scene},
            recipes={recipe.scene_id: recipe},
        )
    if report.accepted_samples == 0:
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    if not args.target:
        print("Error: `verify` requires a <target> path.", file=sys.stderr)
        return 2
    # Input validation for CLI options before branching on directory vs file.
    if args.workers < 1:
        print(f"Error: --workers must be >= 1, got {args.workers!r}.", file=sys.stderr)
        return 2
    if args.dls_seeds < 1:
        print(f"Error: --dls-seeds must be >= 1, got {args.dls_seeds!r}.", file=sys.stderr)
        return 2
    if not math.isfinite(args.penetration_tol) or args.penetration_tol < 0.0:
        print(
            f"Error: --penetration-tol must be a finite number >= 0, got {args.penetration_tol!r}.",
            file=sys.stderr,
        )
        return 2

    target = Path(args.target)
    dataset_dir: Path | None = None
    if target.is_dir():
        dataset_dir = target
    elif target.is_file() and target.name == "manifest.yaml":
        dataset_dir = target.parent

    if dataset_dir is not None:
        res = verify_dataset(
            dataset_dir,
            fixed_penetration_tolerance_m=args.penetration_tol,
            dls_ik_seeds=args.dls_seeds,
            workers=args.workers,
        )
        print(
            f"verify {dataset_dir}: passed={res.passed_problems}, "
            f"failed={res.failed_problems}, inconclusive={res.inconclusive_problems}, "
            f"total={res.total_problems}"
        )
        non_passed = [r for r in res.results if r.status != VerifyStatus.PASSED]
        for r in non_passed[:10]:
            detail = (
                r.errors[0]
                if r.errors
                else (r.warnings[0] if r.warnings else "no details")
            )
            print(f"  {r.status.value} {r.sample_id}: {detail}", file=sys.stderr)
        return 0 if res.valid else 1

    single = verify_problem(
        target,
        fixed_penetration_tolerance_m=args.penetration_tol,
        dls_ik_seeds=args.dls_seeds,
    )
    print(f"verify {target}: status={single.status.value}")
    for err in single.errors:
        print(f"  error: {err}", file=sys.stderr)
    for warn in single.warnings:
        print(f"  warning: {warn}", file=sys.stderr)
    return 0 if single.status == VerifyStatus.PASSED else 1


def _infer_view_mode(target: Path) -> ViewMode:
    """Infer ``ViewMode`` from target path when ``--mode`` is omitted."""
    if not target.exists():
        raise FileNotFoundError(f"View target does not exist: {target}")
    if target.is_dir():
        return ViewMode.SAMPLE
    if target.suffix.lower() == ".json":
        return ViewMode.DIAGNOSTIC
    if target.suffix.lower() in (".yaml", ".yml"):
        try:
            doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {target}: {exc}") from exc
        if isinstance(doc, dict) and (
            "recipe_version" in doc or ("scene" in doc and "regions" in doc)
        ):
            return ViewMode.RECIPE
    return ViewMode.SAMPLE


def _cmd_view(args: argparse.Namespace) -> int:
    if not args.target:
        print("Error: `view` requires a <target> path.", file=sys.stderr)
        return 2
    target = Path(args.target)
    mode = ViewMode(args.mode) if args.mode is not None else _infer_view_mode(target)
    config = ViewConfig(
        mode=mode,
        target=target,
        host=args.host,
        port=args.port,
        diagnostic_layer=DiagnosticLayer(args.layer),
    )
    serve_view(config)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point.

    职责：
      解析命令行参数并分发至 ``run`` / ``dry-run`` / ``view`` / ``verify`` 子命令；
      未指定子命令时打印帮助并返回 ``0``。

    边界情况与失败方式：
      - 缺少子命令必需目标参数或传入非法参数（如 ``--workers < 1``、``--dls-seeds < 1``、
        负 ``--penetration-tol``）时打印错误并返回退出码 ``2``（不静默跳过）。
      - ``dry-run`` 全部样本耗尽（``accepted_samples == 0``）时在打印统计与写出轨迹后
        返回退出码 ``1``；部分耗尽（``accepted_samples > 0``）仍返回 ``0``。
      - 底层校验或生成耗尽错误时打印明确诊断信息并返回非零退出码。
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "dry-run":
            return _cmd_dry_run(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "view":
            return _cmd_view(args)
    except (FileNotFoundError, FileExistsError, ValueError, OSError, mw.FormatError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    raise NotImplementedError(f"Command '{args.command}' is not yet implemented.")
