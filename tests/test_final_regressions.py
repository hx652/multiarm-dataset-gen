"""Final review black-box regression tests.

Covers three critical regressions identified in the final full-repo review:
1. Overwrite safety: ``cli.main(["run", ..., "--output", dir, "--overwrite"])``
   refuses to delete a non-empty directory that is not a dataset directory
   (no ``manifest.yaml``) and leaves sentinel files untouched.
2. Staging cleanup on sampling exhaustion: when ``cli.main(["run", ...])``
   exhausts sampling budgets, it exits non-zero, does not create ``out_dir``,
   and leaves no temporary staging directories in the parent directory.
3. Diagnostic view coordinate consistency under parent-object perturbation:
   ``prepare_diagnostic_view`` maps aggregated region point clouds onto the
   nominal base scene frame via ``local_xyz_m``, while ``build_attempt_snapshot``
   restores the perturbed world object poses matching the attempt's
   ``pose_overrides_objects``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import pytest
import yaml

from multiarm_dataset_gen import cli
from multiarm_dataset_gen.config import Recipe
from multiarm_dataset_gen.output import write_diagnostic_trace
from multiarm_dataset_gen.trace import (
    GoalOutcomeBucket,
    GoalTrial,
    PoseRecord,
    SampleOutcome,
    SampleTrace,
    WorldRejectionReason,
    WorldTrial,
)
from multiarm_dataset_gen.view import (
    build_attempt_snapshot,
    prepare_diagnostic_view,
)

REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)


def _reachable_recipe_dict(scene_path: Path = REAL_SCENE_PATH) -> dict[str, Any]:
    return {
        "recipe_version": "1.0",
        "scene_id": "tabletop_divider_mesh",
        "scene": str(scene_path),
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


def _exhausting_recipe_dict(scene_path: Path = REAL_SCENE_PATH) -> dict[str, Any]:
    """Recipe whose goal regions are far outside robot reach so retries always exhaust."""
    data = _reachable_recipe_dict(scene_path)
    data["regions"]["arm_a_zone"]["box_min_m"] = [5.0, 5.0, 5.0]
    data["regions"]["arm_a_zone"]["box_max_m"] = [5.2, 5.2, 5.2]
    data["regions"]["arm_b_zone"]["box_min_m"] = [5.0, -5.2, 5.0]
    data["regions"]["arm_b_zone"]["box_max_m"] = [5.2, -5.0, 5.2]
    return data


def _write_suite(
    suite_path: Path,
    recipe_filename: str,
    *,
    max_world_attempts: int = 10,
    max_goal_retries: int = 50,
) -> Path:
    suite_data = {
        "suite_version": "1.0",
        "suite_name": "final_regression_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 20261219,
        "tiers": {"short": 1},
        "splits": {"dev": 1},
        "budgets": {
            "max_world_attempts": max_world_attempts,
            "max_initial_q_retries": 30,
            "max_obstacle_placement_retries": 20,
            "max_goal_retries": max_goal_retries,
        },
        "recipes": [recipe_filename],
    }
    suite_path.write_text(yaml.safe_dump(suite_data, sort_keys=False), encoding="utf-8")
    return suite_path


def _quat_equiv_allclose(q1: np.ndarray, q2: np.ndarray, atol: float = 1e-6) -> bool:
    """Compare two xyzw quaternions up to sign (q and -q represent the same rotation)."""
    return bool(np.allclose(q1, q2, atol=atol) or np.allclose(q1, -q2, atol=atol))


# ---------------------------------------------------------------------------
# 1. Non-dataset directory overwrite safety
# ---------------------------------------------------------------------------


def test_cli_run_overwrite_refuses_non_dataset_directory(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    recipe_path = cfg_dir / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_reachable_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(cfg_dir / "suite.yaml", recipe_path.name)

    target_parent = tmp_path / "target_parent"
    target_parent.mkdir()
    non_dataset_dir = target_parent / "user_workspace"
    non_dataset_dir.mkdir()
    sentinel = non_dataset_dir / "important.txt"
    sentinel_content = "critical user data - must never be deleted\n"
    sentinel.write_text(sentinel_content, encoding="utf-8")

    rc = cli.main(
        [
            "run",
            str(suite_path),
            "--output",
            str(non_dataset_dir),
            "--overwrite",
        ]
    )

    assert rc != 0
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == sentinel_content
    assert not (non_dataset_dir / "manifest.yaml").exists()
    assert [p.name for p in target_parent.iterdir()] == ["user_workspace"]


# ---------------------------------------------------------------------------
# 2. Sampling exhaustion failure leaves zero staging residue
# ---------------------------------------------------------------------------


def test_cli_run_exhausted_sampling_leaves_no_staging_residue(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    recipe_path = cfg_dir / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(
        yaml.safe_dump(_exhausting_recipe_dict(), sort_keys=False),
        encoding="utf-8",
    )
    suite_path = _write_suite(
        cfg_dir / "suite.yaml",
        recipe_path.name,
        max_world_attempts=2,
        max_goal_retries=3,
    )

    out_parent = tmp_path / "outputs"
    out_parent.mkdir()
    out_dir = out_parent / "failed_dataset"

    rc = cli.main(
        [
            "run",
            str(suite_path),
            "--output",
            str(out_dir),
        ]
    )

    assert rc != 0
    assert not out_dir.exists()
    assert list(out_parent.iterdir()) == []


# ---------------------------------------------------------------------------
# 3. Diagnostic view coordinate consistency under parent-object perturbation
# ---------------------------------------------------------------------------


def test_diagnostic_view_nominal_cloud_and_attempt_snapshot_pose_overrides(
    tmp_path: Path,
) -> None:
    # Load nominal pose of parent object `right_a` from the real scene.
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    nominal_world = scene_model.instantiate()
    nominal_parent_pose = nominal_world.object_pose("right_a")
    nominal_parent_xyz = np.asarray(nominal_parent_pose.xyz, dtype=float)
    nominal_parent_quat = np.asarray(nominal_parent_pose.quat_xyzw, dtype=float)
    # right_a has identity nominal orientation in tabletop_divider_mesh; verify precondition.
    assert _quat_equiv_allclose(nominal_parent_quat, np.array([0.0, 0.0, 0.0, 1.0]))

    # Recipe whose region `right_a_zone` is attached to parent `right_a`.
    recipe_dict = _reachable_recipe_dict()
    recipe_dict["object_perturbations"] = {
        "right_a": {
            "parent": None,
            "dx_m": [-0.2, 0.2],
            "dy_m": [-0.2, 0.2],
            "dz_m": [-0.1, 0.1],
            "yaw_deg": [-180.0, 180.0],
        }
    }
    recipe_dict["regions"]["right_a_zone"] = {
        "parent": "right_a",
        "box_min_m": [-0.08, -0.08, 0.05],
        "box_max_m": [0.08, 0.08, 0.20],
        "nominal_rpy_deg": [180.0, 0.0, 0.0],
        "yaw_deg_range": [-90.0, 90.0],
        "tilt_max_deg": 10.0,
    }
    recipe_dict["arm_tasks"]["arm_a"]["pool"] = [{"region_id": "right_a_zone", "weight": 1.0}]
    recipe = Recipe.model_validate(recipe_dict)

    # Attempt 0: perturb `right_a` by translation + +90 deg yaw around Z.
    # R_z(+90 deg) * (x, y, z) = (-y, x, z).
    s45 = math.sin(math.pi / 4.0)
    c45 = math.cos(math.pi / 4.0)
    pert0_xyz = (0.42, -0.11, 0.84)
    pert0_quat = (0.0, 0.0, s45, c45)

    local_pass = (0.04, 0.02, 0.15)
    world0_pass = (
        pert0_xyz[0] - local_pass[1],
        pert0_xyz[1] + local_pass[0],
        pert0_xyz[2] + local_pass[2],
    )
    local_fail = (-0.03, 0.05, 0.12)
    world0_fail = (
        pert0_xyz[0] - local_fail[1],
        pert0_xyz[1] + local_fail[0],
        pert0_xyz[2] + local_fail[2],
    )

    # Attempt 1: perturb `right_a` by a different translation + -90 deg yaw around Z.
    # R_z(-90 deg) * (x, y, z) = (y, -x, z).
    pert1_xyz = (0.18, 0.21, 0.76)
    pert1_quat = (0.0, 0.0, -s45, c45)
    world1_pass = (
        pert1_xyz[0] + local_pass[1],
        pert1_xyz[1] - local_pass[0],
        pert1_xyz[2] + local_pass[2],
    )

    nominal_q = (0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0)

    trial0 = WorldTrial(
        attempt_idx=0,
        succeeded=False,
        rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
        obstacle_placement_retries=0,
        initial_q_retries=0,
        failed_arm_id="arm_a",
        failed_goal_idx=0,
        pose_overrides_objects={
            "right_a": PoseRecord(xyz_m=pert0_xyz, quat_xyzw=pert0_quat),
        },
        extra_obstacles=(),
        initial_q={"arm_a": nominal_q, "arm_b": nominal_q},
        goal_trials=(
            GoalTrial(
                attempt_idx=0,
                arm_id="arm_a",
                goal_idx=0,
                retry_idx=0,
                region_id="right_a_zone",
                local_xyz_m=local_fail,
                world_xyz_m=world0_fail,
                world_quat_xyzw=(1.0, 0.0, 0.0, 0.0),
                bucket=GoalOutcomeBucket.STATIC_ENV_COLLISION,
                colliding_object_id="divider_b",
                ik_solution_count=2,
                feasible_ik_count=0,
            ),
            GoalTrial(
                attempt_idx=0,
                arm_id="arm_a",
                goal_idx=0,
                retry_idx=1,
                region_id="right_a_zone",
                local_xyz_m=local_pass,
                world_xyz_m=world0_pass,
                world_quat_xyzw=(1.0, 0.0, 0.0, 0.0),
                bucket=GoalOutcomeBucket.PASSED,
                ik_solution_count=4,
                feasible_ik_count=2,
            ),
        ),
    )

    trial1 = WorldTrial(
        attempt_idx=1,
        succeeded=True,
        rejection_reason=None,
        obstacle_placement_retries=0,
        initial_q_retries=0,
        pose_overrides_objects={
            "right_a": PoseRecord(xyz_m=pert1_xyz, quat_xyzw=pert1_quat),
        },
        extra_obstacles=(),
        initial_q={"arm_a": nominal_q, "arm_b": nominal_q},
        goal_trials=(
            GoalTrial(
                attempt_idx=1,
                arm_id="arm_a",
                goal_idx=0,
                retry_idx=0,
                region_id="right_a_zone",
                local_xyz_m=local_pass,
                world_xyz_m=world1_pass,
                world_quat_xyzw=(1.0, 0.0, 0.0, 0.0),
                bucket=GoalOutcomeBucket.PASSED,
                ik_solution_count=4,
                feasible_ik_count=2,
            ),
        ),
    )

    sample_trace = SampleTrace(
        sample_id="tabletop_divider_mesh_short_dev_0000",
        scene_id="tabletop_divider_mesh",
        tier="short",
        split="dev",
        sample_idx=0,
        obstacle_count=0,
        arm_region_sequences={"arm_a": ("right_a_zone",), "arm_b": ("arm_b_zone",)},
        outcome=SampleOutcome.ACCEPTED,
        accepted_attempt=1,
        world_trials=(trial0, trial1),
    )

    trace_path = tmp_path / "perturbed_diag.json"
    write_diagnostic_trace(
        [sample_trace],
        trace_path,
        scene_paths={"tabletop_divider_mesh": REAL_SCENE_PATH},
        recipes={"tabletop_divider_mesh": recipe},
    )

    diag = prepare_diagnostic_view(trace_path)

    # Layer 1: aggregated cloud maps local_xyz_m onto the NOMINAL parent frame
    matching_clouds = [
        c
        for c in diag.region_clouds
        if c.scene_id == "tabletop_divider_mesh"
        and c.arm_id == "arm_a"
        and c.region_id == "right_a_zone"
    ]
    assert len(matching_clouds) == 1
    cloud = matching_clouds[0]

    expected_nom_pass = nominal_parent_xyz + np.asarray(local_pass, dtype=float)
    expected_nom_fail = nominal_parent_xyz + np.asarray(local_fail, dtype=float)

    assert cloud.passed_points_world.shape == (2, 3)
    assert cloud.failed_points_world.shape == (1, 3)
    # Both passed points (from differently perturbed attempts) must land on the exact nominal point.
    for pt in cloud.passed_points_world:
        np.testing.assert_allclose(pt, expected_nom_pass, atol=1e-6)
        assert not np.allclose(pt, world0_pass, atol=1e-2)
        assert not np.allclose(pt, world1_pass, atol=1e-2)
    np.testing.assert_allclose(cloud.failed_points_world[0], expected_nom_fail, atol=1e-6)
    assert not np.allclose(cloud.failed_points_world[0], world0_fail, atol=1e-2)

    # Nominal world in DiagnosticViewData must remain unperturbed.
    diag_nom_pose = diag.nominal_worlds["tabletop_divider_mesh"].object_pose("right_a")
    np.testing.assert_allclose(diag_nom_pose.xyz, nominal_parent_xyz, atol=1e-6)
    assert _quat_equiv_allclose(
        np.asarray(diag_nom_pose.quat_xyzw, dtype=float),
        nominal_parent_quat,
    )

    # Layer 2: build_attempt_snapshot restores exact pose_overrides_objects for each attempt.
    snap0 = build_attempt_snapshot(diag, sample_trace.sample_id, 0)
    restored0_pose = snap0.world.object_pose("right_a")
    np.testing.assert_allclose(restored0_pose.xyz, pert0_xyz, atol=1e-6)
    assert _quat_equiv_allclose(
        np.asarray(restored0_pose.quat_xyzw, dtype=float),
        np.asarray(pert0_quat, dtype=float),
    )
    assert snap0.passed_points_world.shape == (1, 3)
    assert snap0.failed_points_world.shape == (1, 3)
    np.testing.assert_allclose(snap0.passed_points_world[0], world0_pass, atol=1e-6)
    np.testing.assert_allclose(snap0.failed_points_world[0], world0_fail, atol=1e-6)

    snap1 = build_attempt_snapshot(diag, sample_trace.sample_id, 1)
    restored1_pose = snap1.world.object_pose("right_a")
    np.testing.assert_allclose(restored1_pose.xyz, pert1_xyz, atol=1e-6)
    assert _quat_equiv_allclose(
        np.asarray(restored1_pose.quat_xyzw, dtype=float),
        np.asarray(pert1_quat, dtype=float),
    )
    assert snap1.passed_points_world.shape == (1, 3)
    assert snap1.failed_points_world.shape == (0, 3)
    np.testing.assert_allclose(snap1.passed_points_world[0], world1_pass, atol=1e-6)
