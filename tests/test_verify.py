"""Black-box tests for consumer-side independent verifier (`verify.py`)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import pytest
import yaml

from multiarm_dataset_gen.config import Recipe, SamplingBudgets
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.verify import (
    VerifyStatus,
    verify_dataset,
    verify_problem,
)

REAL_PILOT_DIR = Path("/home/fainic/data/auto-research/datasets/v1_pilot")
REAL_SCENE_PATH = REAL_PILOT_DIR / "scenes" / "tabletop_divider_mesh" / "scene.yaml"
REAL_ROBOT_YAML = REAL_PILOT_DIR / "robots" / "ur7e_2f85" / "robot.yaml"

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file() or not REAL_ROBOT_YAML.is_file(),
    reason=f"Real pilot assets not available under {REAL_PILOT_DIR}",
)


def _reachable_recipe() -> Recipe:
    return Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "tabletop_divider_mesh",
            "scene": str(REAL_SCENE_PATH),
            "initial_q": {
                "by_robot": {
                    "ur7e_2f85": {
                        "nominal_rad": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                        "jitter_rad": 0.03,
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
    )


def _generate_valid_problem(sample_idx: int = 0) -> mw.Problem:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = _reachable_recipe()
    plan = draw_plan(
        recipe,
        master_seed=20261219,
        tier="short",
        split="dev",
        sample_idx=sample_idx,
        num_goals=2,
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


def _write_manifest(dataset_dir: Path, entries: list[dict[str, Any]]) -> None:
    manifest = {
        "manifest_version": "1.0",
        "suite_name": "verify_test_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 20261219,
        "generator_version": "0.1.0",
        "entries": entries,
    }
    (dataset_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")


def _build_numeric_ik_scene(tmp_path: Path) -> Path:
    """Create a synthetic 1-arm scene using ur7e URDF without `ik_family` (numeric DLS IK only)."""
    robot_dir = REAL_ROBOT_YAML.parent
    for item in robot_dir.iterdir():
        if item.name != "robot.yaml":
            (tmp_path / item.name).symlink_to(item)

    robot_data = yaml.safe_load(REAL_ROBOT_YAML.read_text(encoding="utf-8"))
    robot_data["robot_id"] = "ur7e_numeric_only"
    robot_data.pop("ik_family", None)
    (tmp_path / "robot.yaml").write_text(yaml.safe_dump(robot_data), encoding="utf-8")

    scene_path = tmp_path / "scene.yaml"
    scene_data = {
        "schema_version": "1.0",
        "scene_id": "numeric_ik_scene",
        "world_frame": "world",
        "arms": [
            {
                "id": "arm_a",
                "robot": "robot.yaml",
                "base_pose": {
                    "xyz": [0.0, 0.0, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
            }
        ],
        "objects": [],
    }
    scene_path.write_text(yaml.safe_dump(scene_data), encoding="utf-8")
    return scene_path


# ---------------------------------------------------------------------------
# Valid problem and dataset -> VerifyStatus.PASSED
# ---------------------------------------------------------------------------


def test_verify_problem_and_dataset_pass_on_valid_generated_samples(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "valid_dataset"
    problems_dir = dataset_dir / "problems" / "tabletop_divider_mesh" / "short" / "dev"
    problems_dir.mkdir(parents=True)

    entries: list[dict[str, Any]] = []
    saved_paths: list[Path] = []
    for idx in (0, 1):
        problem = _generate_valid_problem(sample_idx=idx)
        prob_path = problems_dir / f"{problem.sample_id}.yaml"
        mw.save_problem(problem, prob_path)
        saved_paths.append(prob_path)
        entries.append(
            {
                "sample_id": problem.sample_id,
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": idx,
                "obstacle_count": len(problem.extra_obstacles),
                "problem": str(prob_path.relative_to(dataset_dir)),
            }
        )

    # Consumer-side independence: dataset_dir contains ONLY problems/ and manifest.yaml
    # (no Recipe, no report.yaml).
    _write_manifest(dataset_dir, entries)

    # Single-problem verification (analytic IK reachable -> PASSED)
    single_res = verify_problem(saved_paths[0])
    assert single_res.status == VerifyStatus.PASSED
    assert single_res.valid is True
    assert single_res.errors == ()
    assert single_res.problem_path == saved_paths[0]
    assert single_res.sample_id == entries[0]["sample_id"]

    # Dataset verification (workers=1 and workers=2)
    for workers in (1, 2):
        ds_res = verify_dataset(dataset_dir, workers=workers)
        assert ds_res.valid is True
        assert ds_res.dataset_dir == dataset_dir
        assert ds_res.total_problems == 2
        assert ds_res.passed_problems == 2
        assert ds_res.failed_problems == 0
        assert ds_res.inconclusive_problems == 0
        assert [r.sample_id for r in ds_res.results] == [e["sample_id"] for e in entries]
        assert all(r.status == VerifyStatus.PASSED for r in ds_res.results)


# ---------------------------------------------------------------------------
# Corrupted on-disk Problem -> VerifyStatus.FAILED
# ---------------------------------------------------------------------------


def test_verify_problem_fails_on_missing_path_and_corrupted_problems(tmp_path: Path) -> None:
    # 1. Missing / bad path -> FAILED (must not raise)
    missing_path = tmp_path / "does_not_exist.yaml"
    res_missing = verify_problem(missing_path)
    assert res_missing.status == VerifyStatus.FAILED
    assert res_missing.valid is False
    assert len(res_missing.errors) > 0

    # Baseline valid YAML dict for targeted mutations
    valid_problem = _generate_valid_problem(sample_idx=0)
    base_path = tmp_path / "base_valid.yaml"
    mw.save_problem(valid_problem, base_path)
    base_doc: dict[str, Any] = yaml.safe_load(base_path.read_text(encoding="utf-8"))

    # 2. Out-of-bounds initial_q -> FAILED
    bad_q_doc = copy.deepcopy(base_doc)
    bad_q_doc["arms"][0]["initial_q"][0] = 100.0
    bad_q_path = tmp_path / "bad_initial_q.yaml"
    bad_q_path.write_text(yaml.safe_dump(bad_q_doc), encoding="utf-8")
    res_q = verify_problem(bad_q_path)
    assert res_q.status == VerifyStatus.FAILED
    assert res_q.valid is False
    assert len(res_q.errors) > 0

    # 3. Static penetration (extra_obstacle overlapping table / divider_b) -> FAILED
    pen_doc = copy.deepcopy(base_doc)
    pen_doc.setdefault("extra_obstacles", []).append(
        {
            "id": "penetrating_box",
            "pose": {"xyz": [0.0, -0.34, 0.92], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "shapes": [{"type": "box", "size": [0.3, 0.3, 0.3]}],
        }
    )
    pen_path = tmp_path / "static_penetration.yaml"
    pen_path.write_text(yaml.safe_dump(pen_doc), encoding="utf-8")
    res_pen = verify_problem(pen_path)
    assert res_pen.status == VerifyStatus.FAILED
    assert res_pen.valid is False
    assert len(res_pen.errors) > 0

    # 4. Invalid ik_candidates (wrong DOF length) -> FAILED
    bad_ik_doc = copy.deepcopy(base_doc)
    bad_ik_doc["arms"][0]["goals"][0]["ik_candidates"] = [[0.0, 0.0]]
    bad_ik_path = tmp_path / "bad_ik_candidates.yaml"
    bad_ik_path.write_text(yaml.safe_dump(bad_ik_doc), encoding="utf-8")
    res_ik = verify_problem(bad_ik_path)
    assert res_ik.status == VerifyStatus.FAILED
    assert res_ik.valid is False
    assert len(res_ik.errors) > 0


# ---------------------------------------------------------------------------
# Analytic IK unreachable (FAILED) vs Numeric IK non-convergence (INCONCLUSIVE)
# ---------------------------------------------------------------------------


def test_verify_problem_analytic_ik_unreachable_returns_failed(tmp_path: Path) -> None:
    valid_problem = _generate_valid_problem(sample_idx=0)
    base_path = tmp_path / "base_valid.yaml"
    mw.save_problem(valid_problem, base_path)
    doc: dict[str, Any] = yaml.safe_load(base_path.read_text(encoding="utf-8"))

    # Move arm_a's first goal 5m away (well beyond UR7e analytic IK reach)
    doc["arms"][0]["goals"][0]["local_pose"]["xyz"] = [5.0, 5.0, 5.0]
    unreachable_path = tmp_path / "analytic_unreachable.yaml"
    unreachable_path.write_text(yaml.safe_dump(doc), encoding="utf-8")

    res = verify_problem(unreachable_path)
    assert res.status == VerifyStatus.FAILED
    assert res.valid is False
    assert len(res.errors) > 0


def test_verify_problem_numeric_ik_budget_exhausted_returns_inconclusive(tmp_path: Path) -> None:
    scene_dir = tmp_path / "numeric_scene"
    scene_dir.mkdir()
    scene_path = _build_numeric_ik_scene(scene_dir)

    # Confirm the synthetic arm genuinely lacks analytic IK
    wm = mw.SceneModel.load_file(scene_path).instantiate()
    assert wm.arm("arm_a").supports_analytic_ik is False

    # Valid collision-free initial_q, but goal placed 5m away so DLS IK cannot converge
    prob = mw.Problem(
        sample_id="numeric_ik_scene__short__dev__0000",
        scene=str(scene_path),
        rules=mw.ProblemRules(
            position_tolerance_m=0.005,
            orientation_tolerance_rad=math.radians(5.0),
            must_stop=False,
            return_home=False,
        ),
        arms=[
            mw.ArmTask(
                id="arm_a",
                initial_q=[0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                goals=[
                    mw.Goal(
                        parent="world",
                        local_pose=mw.Pose(
                            xyz=(5.0, 5.0, 5.0),
                            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
                        ),
                    )
                ],
            )
        ],
    )
    prob_path = tmp_path / "numeric_inconclusive.yaml"
    mw.save_problem(prob, prob_path)

    res = verify_problem(prob_path, dls_ik_seeds=2, ik_seed=0)
    assert res.status == VerifyStatus.INCONCLUSIVE
    assert res.valid is False
    assert res.errors == ()
    assert len(res.warnings) > 0

    # Also verify dataset aggregation records inconclusive_problems without misclassifying as failed
    dataset_dir = tmp_path / "inconclusive_dataset"
    dataset_dir.mkdir()
    target_prob = dataset_dir / "numeric_inconclusive.yaml"
    mw.save_problem(prob, target_prob)
    _write_manifest(
        dataset_dir,
        [
            {
                "sample_id": prob.sample_id,
                "scene_id": "numeric_ik_scene",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 0,
                "problem": "numeric_inconclusive.yaml",
            }
        ],
    )
    ds_res = verify_dataset(dataset_dir, dls_ik_seeds=2, workers=1)
    assert ds_res.valid is False
    assert ds_res.total_problems == 1
    assert ds_res.passed_problems == 0
    assert ds_res.failed_problems == 0
    assert ds_res.inconclusive_problems == 1


# ---------------------------------------------------------------------------
# Argument validation & error handling
# ---------------------------------------------------------------------------


def test_verify_rejects_invalid_caller_arguments(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.yaml"
    with pytest.raises(ValueError):
        verify_problem(dummy, fixed_penetration_tolerance_m=-0.01)
    with pytest.raises(ValueError):
        verify_problem(dummy, dls_ik_seeds=0)
    with pytest.raises(ValueError):
        verify_problem(dummy, ik_seed=-1)

    with pytest.raises(FileNotFoundError):
        verify_dataset(tmp_path / "missing_dataset_dir")

    empty_ds = tmp_path / "empty_ds"
    empty_ds.mkdir()
    _write_manifest(empty_ds, [])
    with pytest.raises(ValueError):
        verify_dataset(empty_ds, workers=0)
