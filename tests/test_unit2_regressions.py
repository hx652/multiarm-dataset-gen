"""Black-box P0 regression tests for Unit 2 (`output.py`, `verify.py`, `cli.py`).

Covers the 4 P0 regression groups from the Unit 2 review:
1. `--overwrite` transactional safety: if a run fails mid-way (e.g. sample exhaustion),
   the existing dataset's `manifest.yaml`, `report.yaml`, and all `problems/` files
   must remain 100% intact.
2. `verify_dataset` manifest integrity: duplicate problem references across distinct
   `sample_id`s, empty `entries: []`, or `..` path traversal escaping `dataset_dir`
   must never be judged `valid() is True`.
3. Provenance snapshot protection: `provenance/` must preserve the actually effective
   configuration used during `run` (immune to mid-run source file mutation) and record
   `generator_git_commit` / `git_commit` from the generator repository rather than a
   temporary external data directory.
4. `--save-trace` / `--trace-out` clobber protection: pointing trace output at an
   input recipe/suite file or formal `problems/` artifact path must be rejected without
   overwriting the target file.
"""

from __future__ import annotations

import copy
import math
import os
import stat
from pathlib import Path
from typing import Any

import multiarm_world as mw
import pytest
import yaml

from multiarm_dataset_gen.cli import main
from multiarm_dataset_gen.config import Recipe, SamplingBudgets
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.output import write_problem_atomic
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.verify import verify_dataset

REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)
REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)


def _reachable_recipe_dict(
    *,
    scene_id: str = "tabletop_divider_mesh",
    scene_path: Path = REAL_SCENE_PATH,
    jitter_rad: float = 0.03,
) -> dict[str, Any]:
    return {
        "recipe_version": "1.0",
        "scene_id": scene_id,
        "scene": str(scene_path),
        "object_perturbations": {
            "right_a": {
                "parent": None,
                "dx_m": [-0.01, 0.01],
                "dy_m": [-0.01, 0.01],
                "dz_m": [0.0, 0.0],
                "yaw_deg": [-10.0, 10.0],
            }
        },
        "initial_q": {
            "by_robot": {
                "ur7e_2f85": {
                    "nominal_rad": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                    "jitter_rad": jitter_rad,
                }
            },
            "clearance": {
                "default_margin_m": 0.01,
                "self_margin_m": 0.0,
                "environment_margin_m": 0.01,
                "inter_arm_margin_m": 0.02,
            },
        },
        "extra_obstacles": {
            "count_range": [1, 1],
            "placement": {
                "parent": "table",
                "x_range_m": [0.38, 0.55],
                "y_range_m": [-0.55, 0.55],
                "surface_z_m": 0.72,
                "anchor": "bottom",
                "yaw_deg_range": [-180.0, 180.0],
            },
            "templates": [
                {
                    "name": "small_box",
                    "shape": "box",
                    "weight": 1.0,
                    "size_x_range_m": [0.06, 0.08],
                    "size_y_range_m": [0.06, 0.08],
                    "size_z_range_m": [0.08, 0.12],
                    "rgba": [0.7, 0.3, 0.2, 1.0],
                }
            ],
        },
        "regions": {
            "arm_a_zone": {
                "parent": "table",
                "box_min_m": [-0.22, -0.32, 1.12],
                "box_max_m": [-0.06, -0.14, 1.24],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-90.0, 90.0],
                "tilt_max_deg": 10.0,
            },
            "arm_b_zone": {
                "parent": "table",
                "box_min_m": [-0.22, 0.36, 1.12],
                "box_max_m": [-0.06, 0.54, 1.24],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-90.0, 90.0],
                "tilt_max_deg": 10.0,
            },
        },
        "arm_tasks": {
            "arm_a": {
                "mode": "pool_random",
                "pool": [{"region_id": "arm_a_zone", "weight": 1.0}],
            },
            "arm_b": {
                "mode": "pool_random",
                "pool": [{"region_id": "arm_b_zone", "weight": 1.0}],
            },
        },
    }


def _write_cloned_scene(dest: Path, *, scene_id: str) -> Path:
    """Write a copy of the real scene.yaml with a distinct scene_id and relative asset paths."""
    scene_dir = REAL_SCENE_PATH.parent
    raw = yaml.safe_load(REAL_SCENE_PATH.read_text(encoding="utf-8"))
    raw["scene_id"] = scene_id
    for arm in raw.get("arms", []):
        abs_robot = (scene_dir / arm["robot"]).resolve()
        arm["robot"] = os.path.relpath(abs_robot, start=dest.parent)
    for obj in raw.get("objects", []):
        for shape in obj.get("shapes", []):
            if "file" in shape:
                abs_mesh = (scene_dir / shape["file"]).resolve()
                shape["file"] = os.path.relpath(abs_mesh, start=dest.parent)
    dest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return dest


def _unreachable_recipe_dict(
    *,
    scene_id: str = "unreachable_scene",
    scene_path: Path = REAL_SCENE_PATH,
) -> dict[str, Any]:
    data = _reachable_recipe_dict(scene_id=scene_id, scene_path=scene_path)
    data["regions"]["arm_a_zone"]["box_min_m"] = [8.0, 8.0, 8.0]
    data["regions"]["arm_a_zone"]["box_max_m"] = [8.1, 8.1, 8.1]
    return data


def _write_suite(
    path: Path,
    *,
    suite_name: str,
    master_seed: int,
    recipe_paths: list[str],
    num_goals: int = 1,
    num_samples: int = 1,
    max_world_attempts: int = 10,
    max_goal_retries: int = 50,
) -> Path:
    suite_data = {
        "suite_version": "1.0",
        "suite_name": suite_name,
        "robot_track": "ur7e_2f85",
        "master_seed": master_seed,
        "tiers": {"short": num_goals},
        "splits": {"dev": num_samples},
        "budgets": {
            "max_world_attempts": max_world_attempts,
            "max_initial_q_retries": 50,
            "max_obstacle_placement_retries": 30,
            "max_goal_retries": max_goal_retries,
        },
        "recipes": recipe_paths,
    }
    path.write_text(yaml.safe_dump(suite_data, sort_keys=False), encoding="utf-8")
    return path


def _snapshot_tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _generate_valid_problem(sample_idx: int = 0) -> mw.Problem:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = Recipe.model_validate(_reachable_recipe_dict())
    plan = draw_plan(
        recipe,
        master_seed=20261219,
        tier="short",
        split="dev",
        sample_idx=sample_idx,
        num_goals=1,
    )
    rules = mw.ProblemRules(
        position_tolerance_m=0.005,
        orientation_tolerance_rad=math.radians(5.0),
        must_stop=False,
        return_home=True,
        home_joint_tolerance_rad=math.radians(2.0),
    )
    budgets = SamplingBudgets(max_world_attempts=10, max_goal_retries=50)
    problem, _ = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=rules,
        budgets=budgets,
        master_seed=20261219,
    )
    assert problem is not None
    return problem


def _assert_dataset_rejected(dataset_dir: Path, reason: str) -> None:
    try:
        result = verify_dataset(dataset_dir, deep=False)
    except ValueError:
        return
    assert not result.valid, f"verify_dataset must not return valid=True for {reason}"


# ---------------------------------------------------------------------------
# P0 Group 1: --overwrite transactional safety on mid-run exhaustion
# ---------------------------------------------------------------------------


def test_overwrite_failure_mid_run_preserves_existing_dataset_100_percent(
    tmp_path: Path,
) -> None:
    """If `run --overwrite` fails mid-way after generating earlier samples,
    the pre-existing dataset's `manifest.yaml`, `report.yaml`, and all
    `problems/` files must remain byte-for-byte identical.
    """
    good_recipe = tmp_path / "good_recipe.yaml"
    good_recipe.write_text(
        yaml.safe_dump(_reachable_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    bad_scene = _write_cloned_scene(
        tmp_path / "unreachable_scene.yaml",
        scene_id="unreachable_scene",
    )
    bad_recipe = tmp_path / "bad_recipe.yaml"
    bad_recipe.write_text(
        yaml.safe_dump(
            _unreachable_recipe_dict(scene_id="unreachable_scene", scene_path=bad_scene),
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    initial_suite = _write_suite(
        tmp_path / "initial_suite.yaml",
        suite_name="initial_v1",
        master_seed=1001,
        recipe_paths=[good_recipe.name],
        num_goals=1,
        num_samples=1,
    )
    out_dir = tmp_path / "published_dataset"
    assert main(["run", str(initial_suite), "--output", str(out_dir)]) == 0

    manifest_before = (out_dir / "manifest.yaml").read_bytes()
    report_before = (out_dir / "report.yaml").read_bytes()
    problems_before = _snapshot_tree_bytes(out_dir / "problems")
    assert len(problems_before) == 1

    # Second suite: first recipe succeeds with a DIFFERENT seed (same problem path),
    # second recipe exhausts immediately.
    failing_suite = _write_suite(
        tmp_path / "failing_suite.yaml",
        suite_name="failing_v2",
        master_seed=9999,
        recipe_paths=[good_recipe.name, bad_recipe.name],
        num_goals=1,
        num_samples=1,
        max_world_attempts=1,
        max_goal_retries=1,
    )
    rc = main(["run", str(failing_suite), "--output", str(out_dir), "--overwrite"])
    assert rc != 0

    assert (out_dir / "manifest.yaml").read_bytes() == manifest_before
    assert (out_dir / "report.yaml").read_bytes() == report_before
    assert _snapshot_tree_bytes(out_dir / "problems") == problems_before


# ---------------------------------------------------------------------------
# P0 Group 2: verify_dataset manifest integrity
# ---------------------------------------------------------------------------


def test_verify_dataset_rejects_duplicate_problem_reference(tmp_path: Path) -> None:
    """Two distinct sample_ids pointing to the same valid Problem must not be valid=True."""
    dataset_dir = tmp_path / "dup_problem_dataset"
    rel_problem = "problems/tabletop_divider_mesh/short/dev/sample_0.yaml"
    write_problem_atomic(_generate_valid_problem(), dataset_dir / rel_problem)

    manifest_doc = {
        "manifest_version": "1.0",
        "suite_name": "dup_test",
        "robot_track": "ur7e_2f85",
        "master_seed": 1,
        "generator_version": "0.1.0",
        "entries": [
            {
                "sample_id": "tabletop_divider_mesh__short__dev__0000",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 1,
                "problem": rel_problem,
            },
            {
                "sample_id": "tabletop_divider_mesh__short__dev__0001",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 1,
                "obstacle_count": 1,
                "problem": rel_problem,
            },
        ],
    }
    (dataset_dir / "manifest.yaml").write_text(
        yaml.safe_dump(manifest_doc, sort_keys=False),
        encoding="utf-8",
    )

    _assert_dataset_rejected(dataset_dir, "duplicate problem path referenced by two sample_ids")


def test_verify_dataset_rejects_empty_entries(tmp_path: Path) -> None:
    """An empty `entries: []` manifest must never be judged valid=True."""
    dataset_dir = tmp_path / "empty_entries_dataset"
    dataset_dir.mkdir(parents=True)
    manifest_doc = {
        "manifest_version": "1.0",
        "suite_name": "empty_test",
        "robot_track": "ur7e_2f85",
        "master_seed": 1,
        "generator_version": "0.1.0",
        "entries": [],
    }
    (dataset_dir / "manifest.yaml").write_text(
        yaml.safe_dump(manifest_doc, sort_keys=False),
        encoding="utf-8",
    )

    _assert_dataset_rejected(dataset_dir, "empty entries list")


def test_verify_dataset_rejects_parent_path_traversal(tmp_path: Path) -> None:
    """A manifest problem path containing `..` escaping dataset_dir must not be valid=True."""
    outside_problem = tmp_path / "escaped_problem.yaml"
    write_problem_atomic(_generate_valid_problem(), outside_problem)

    dataset_dir = tmp_path / "traversal_dataset"
    dataset_dir.mkdir(parents=True)
    manifest_doc = {
        "manifest_version": "1.0",
        "suite_name": "traversal_test",
        "robot_track": "ur7e_2f85",
        "master_seed": 1,
        "generator_version": "0.1.0",
        "entries": [
            {
                "sample_id": "tabletop_divider_mesh__short__dev__0000",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 1,
                "problem": "../escaped_problem.yaml",
            }
        ],
    }
    (dataset_dir / "manifest.yaml").write_text(
        yaml.safe_dump(manifest_doc, sort_keys=False),
        encoding="utf-8",
    )

    _assert_dataset_rejected(dataset_dir, "parent directory traversal (..)")


# ---------------------------------------------------------------------------
# P0 Group 3: Provenance snapshot protection & generator_git_commit
# ---------------------------------------------------------------------------


def test_provenance_records_generator_git_commit_not_temp_data_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`provenance/metadata.yaml` must record the generator repository's commit,
    even when `run` is executed with cwd inside a separate external git data repo.
    """
    fake_generator_commit = "1111111111111111111111111111111111111111"
    fake_data_repo_commit = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef"

    # Build a separate external data directory with its own .git/HEAD
    data_repo = tmp_path / "external_data_repo"
    (data_repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (data_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (data_repo / ".git" / "refs" / "heads" / "main").write_text(
        f"{fake_data_repo_commit}\n",
        encoding="utf-8",
    )

    # Install a deterministic shim `git` on PATH so this test works even in
    # minimal containers without system `git`: queries targeting REPO_ROOT
    # return `fake_generator_commit`, whereas queries targeting `data_repo`
    # (or cwd=data_repo without -C) return `fake_data_repo_commit`.
    shim_bin = tmp_path / "shim_bin"
    shim_bin.mkdir()
    git_shim = shim_bin / "git"
    git_shim.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "target = pathlib.Path(os.getcwd()).resolve()\n"
        "if '-C' in args:\n"
        "    idx = args.index('-C')\n"
        "    if idx + 1 < len(args):\n"
        "        target = pathlib.Path(args[idx + 1]).resolve()\n"
        f"repo_root = pathlib.Path({str(REPO_ROOT.resolve())!r}).resolve()\n"
        f"data_root = pathlib.Path({str(data_repo.resolve())!r}).resolve()\n"
        "if target == repo_root or repo_root in target.parents:\n"
        f"    print({fake_generator_commit!r})\n"
        "    sys.exit(0)\n"
        "if target == data_root or data_root in target.parents:\n"
        f"    print({fake_data_repo_commit!r})\n"
        "    sys.exit(0)\n"
        "sys.exit(128)\n",
        encoding="utf-8",
    )
    git_shim.chmod(git_shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", f"{shim_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    recipe_path = data_repo / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_reachable_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(
        data_repo / "suite.yaml",
        suite_name="external_repo_suite",
        master_seed=42,
        recipe_paths=[recipe_path.name],
        num_goals=1,
        num_samples=1,
    )

    out_dir = tmp_path / "out_from_external_repo"
    monkeypatch.chdir(data_repo)
    assert main(["run", str(suite_path), "--output", str(out_dir)]) == 0

    meta_doc = yaml.safe_load(
        (out_dir / "provenance" / "metadata.yaml").read_text(encoding="utf-8")
    )
    recorded_commit = meta_doc.get("generator_git_commit") or meta_doc.get("git_commit")
    assert recorded_commit is not None and len(str(recorded_commit)) >= 7
    assert recorded_commit != fake_data_repo_commit


def test_provenance_preserves_effective_config_against_mid_run_source_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`provenance/suite.yaml` and `provenance/recipes/<scene_id>.yaml` must
    capture the actually effective configuration loaded at start of `run`, not
    later on-disk edits made while generation is in progress.
    """
    original_recipe = _reachable_recipe_dict(jitter_rad=0.03)
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(original_recipe, sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(
        tmp_path / "suite.yaml",
        suite_name="effective_snapshot_suite",
        master_seed=20261219,
        recipe_paths=[recipe_path.name],
        num_goals=1,
        num_samples=1,
    )

    real_save_problem = mw.save_problem
    mutated = {"done": False}

    def _mutating_save_problem(problem: mw.Problem, path: Path | str) -> None:
        if not mutated["done"]:
            mutated["done"] = True
            # Tamper with source YAML files on disk mid-run
            tampered_suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
            tampered_suite["master_seed"] = 99999999
            suite_path.write_text(
                yaml.safe_dump(tampered_suite, sort_keys=False),
                encoding="utf-8",
            )
            tampered_recipe = copy.deepcopy(original_recipe)
            tampered_recipe["initial_q"]["by_robot"]["ur7e_2f85"]["jitter_rad"] = 1.2345
            recipe_path.write_text(
                yaml.safe_dump(tampered_recipe, sort_keys=False),
                encoding="utf-8",
            )
        real_save_problem(problem, path)

    monkeypatch.setattr(mw, "save_problem", _mutating_save_problem)

    out_dir = tmp_path / "out_effective_snapshot"
    assert main(["run", str(suite_path), "--output", str(out_dir)]) == 0
    assert mutated["done"] is True

    prov_suite = yaml.safe_load(
        (out_dir / "provenance" / "suite.yaml").read_text(encoding="utf-8")
    )
    prov_recipe = yaml.safe_load(
        (out_dir / "provenance" / "recipes" / "tabletop_divider_mesh.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert prov_suite["master_seed"] == 20261219
    assert prov_recipe["initial_q"]["by_robot"]["ur7e_2f85"]["jitter_rad"] == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# P0 Group 4: --save-trace / --trace-out clobber protection
# ---------------------------------------------------------------------------


def test_dry_run_trace_out_rejects_input_recipe_and_suite_without_overwriting(
    tmp_path: Path,
) -> None:
    """`dry-run --trace-out` pointing to input recipe or suite must fail and keep files intact."""
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_reachable_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(
        tmp_path / "suite.yaml",
        suite_name="trace_guard_dry",
        master_seed=11,
        recipe_paths=[recipe_path.name],
    )
    recipe_bytes = recipe_path.read_bytes()
    suite_bytes = suite_path.read_bytes()

    rc_recipe = main(
        ["dry-run", str(recipe_path), "-n", "1", "--trace-out", str(recipe_path)]
    )
    assert rc_recipe != 0
    assert recipe_path.read_bytes() == recipe_bytes

    rc_suite = main(
        [
            "dry-run",
            str(recipe_path),
            "--suite",
            str(suite_path),
            "-n",
            "1",
            "--trace-out",
            str(suite_path),
        ]
    )
    assert rc_suite != 0
    assert suite_path.read_bytes() == suite_bytes


def test_run_save_trace_rejects_input_configs_and_formal_problems_path(
    tmp_path: Path,
) -> None:
    """`run --save-trace` pointing to input suite, input recipe, or formal `problems/`
    artifact path must be rejected without overwriting existing files.
    """
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_reachable_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(
        tmp_path / "suite.yaml",
        suite_name="trace_guard_run",
        master_seed=22,
        recipe_paths=[recipe_path.name],
    )
    recipe_bytes = recipe_path.read_bytes()
    suite_bytes = suite_path.read_bytes()

    # 1. --save-trace targeting suite.yaml
    rc_suite = main(
        [
            "run",
            str(suite_path),
            "--output",
            str(tmp_path / "out_guard_suite"),
            "--save-trace",
            str(suite_path),
        ]
    )
    assert rc_suite != 0
    assert suite_path.read_bytes() == suite_bytes

    # 2. --save-trace targeting recipe.yaml
    rc_recipe = main(
        [
            "run",
            str(suite_path),
            "--output",
            str(tmp_path / "out_guard_recipe"),
            "--save-trace",
            str(recipe_path),
        ]
    )
    assert rc_recipe != 0
    assert recipe_path.read_bytes() == recipe_bytes

    # 3. --save-trace targeting a formal `problems/` artifact path inside output_dir
    out_dir = tmp_path / "out_guard_problems"
    assert main(["run", str(suite_path), "--output", str(out_dir)]) == 0
    manifest_doc = yaml.safe_load((out_dir / "manifest.yaml").read_text(encoding="utf-8"))
    problem_file = out_dir / manifest_doc["entries"][0]["problem"]
    problem_bytes = problem_file.read_bytes()

    rc_problem = main(
        [
            "run",
            str(suite_path),
            "--output",
            str(out_dir),
            "--overwrite",
            "--save-trace",
            str(problem_file),
        ]
    )
    assert rc_problem != 0
    assert problem_file.read_bytes() == problem_bytes
