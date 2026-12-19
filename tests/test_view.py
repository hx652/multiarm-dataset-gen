"""Headless black-box tests for `view.py` (Unit 3).

Tests all headless public data-preparation functions on the real
`tabletop_divider_mesh` scene without ever launching a blocking Viser server:
- `prepare_recipe_view` (with and without `extra_obstacles`, plus error cases)
- `prepare_diagnostic_view` + `build_attempt_snapshot` (region-aggregated clouds
  and per-attempt physical world restoration)
- `prepare_sample_view` + `load_sample_snapshot` (dataset directory, `manifest.yaml`,
  and single `problem.yaml`)
- `solve_goal_ik` (feasible goal and unreachable pose)
- `serve_view` fail-fast validation on invalid ports and missing/incompatible paths
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import pytest
import yaml

from multiarm_dataset_gen.cli import main
from multiarm_dataset_gen.view import (
    AttemptSnapshot,
    DiagnosticLayer,
    DiagnosticViewData,
    ObstacleZoneView,
    RecipeViewData,
    RegionBoxView,
    SampleSnapshot,
    SampleViewData,
    ViewConfig,
    ViewMode,
    build_attempt_snapshot,
    load_sample_snapshot,
    prepare_diagnostic_view,
    prepare_recipe_view,
    prepare_sample_view,
    serve_view,
    solve_goal_ik,
)

REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)


def _reachable_recipe_dict(*, with_obstacles: bool = True) -> dict[str, Any]:
    data: dict[str, Any] = {
        "recipe_version": "1.0",
        "scene_id": "tabletop_divider_mesh",
        "scene": str(REAL_SCENE_PATH),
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
    if with_obstacles:
        data["extra_obstacles"] = {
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
        }
    return data


def _write_recipe(path: Path, *, with_obstacles: bool = True) -> Path:
    path.write_text(
        yaml.safe_dump(_reachable_recipe_dict(with_obstacles=with_obstacles), sort_keys=False),
        encoding="utf-8",
    )
    return path


def _build_small_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    recipe_path = _write_recipe(tmp_path / "tabletop_divider_mesh.yaml")
    suite_path = tmp_path / "suite.yaml"
    suite_data = {
        "suite_version": "1.0",
        "suite_name": "view_test_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 20261219,
        "tiers": {"short": 2},
        "splits": {"dev": 2},
        "budgets": {
            "max_world_attempts": 10,
            "max_initial_q_retries": 50,
            "max_obstacle_placement_retries": 30,
            "max_goal_retries": 50,
        },
        "recipes": [recipe_path.name],
    }
    suite_path.write_text(yaml.safe_dump(suite_data, sort_keys=False), encoding="utf-8")
    dataset_dir = tmp_path / "dataset"
    trace_path = tmp_path / "trace.json"
    rc = main(
        [
            "run",
            str(suite_path),
            "--output",
            str(dataset_dir),
            "--save-trace",
            str(trace_path),
        ]
    )
    assert rc == 0
    return recipe_path, dataset_dir, trace_path


# ---------------------------------------------------------------------------
# 1. Recipe view (`prepare_recipe_view`)
# ---------------------------------------------------------------------------


def test_prepare_recipe_view_with_and_without_obstacles(tmp_path: Path) -> None:
    recipe_with_obs = _write_recipe(tmp_path / "recipe_with_obs.yaml", with_obstacles=True)
    view_data = prepare_recipe_view(recipe_with_obs)

    assert isinstance(view_data, RecipeViewData)
    assert view_data.recipe.scene_id == "tabletop_divider_mesh"
    assert isinstance(view_data.world, mw.WorldModel)
    assert set(view_data.world.arm_ids) == {"arm_a", "arm_b"}
    assert view_data.nominal_q_all.shape == (view_data.world.total_dof,)
    assert np.all(np.isfinite(view_data.nominal_q_all))
    assert set(view_data.nominal_q_by_arm.keys()) == {"arm_a", "arm_b"}

    expected_nominal = np.array([0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0], dtype=float)
    for arm_id in ("arm_a", "arm_b"):
        np.testing.assert_allclose(view_data.nominal_q_by_arm[arm_id], expected_nominal, atol=1e-6)

    regions_by_id = {r.region_id: r for r in view_data.regions}
    assert set(regions_by_id.keys()) == {"arm_a_zone", "arm_b_zone"}
    for reg in view_data.regions:
        assert isinstance(reg, RegionBoxView)
        assert reg.parent == "table"
        assert np.allclose(reg.box_size_m, (0.16, 0.18, 0.12), atol=1e-6)
        assert reg.edges_world.ndim >= 2 and reg.edges_world.shape[-1] == 3
        assert np.all(np.isfinite(reg.edges_world))
        assert isinstance(reg.nominal_tcp_pose_world, mw.Pose)
        assert np.all(np.isfinite(reg.nominal_tcp_pose_world.xyz))

    assert isinstance(view_data.obstacle_zone, ObstacleZoneView)
    assert view_data.obstacle_zone.parent == "table"
    assert np.allclose(view_data.obstacle_zone.size_xy_m, (0.17, 1.10), atol=1e-6)
    assert view_data.obstacle_zone.edges_world.ndim >= 2
    assert view_data.obstacle_zone.edges_world.shape[-1] == 3
    assert np.all(np.isfinite(view_data.obstacle_zone.edges_world))

    # Recipe without extra_obstacles should yield obstacle_zone=None
    recipe_no_obs = _write_recipe(tmp_path / "recipe_no_obs.yaml", with_obstacles=False)
    view_no_obs = prepare_recipe_view(recipe_no_obs)
    assert view_no_obs.obstacle_zone is None


def test_prepare_recipe_view_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_recipe_view(tmp_path / "missing_recipe.yaml")

    bad_recipe = tmp_path / "bad_recipe.yaml"
    bad_recipe.write_text("recipe_version: '1.0'\nscene_id: broken\n", encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_recipe_view(bad_recipe)


# ---------------------------------------------------------------------------
# 2. Diagnostic two-layer view (`prepare_diagnostic_view` + `build_attempt_snapshot`)
# ---------------------------------------------------------------------------


def test_prepare_diagnostic_view_and_build_attempt_snapshot(tmp_path: Path) -> None:
    _, _, trace_path = _build_small_dataset(tmp_path)

    diag = prepare_diagnostic_view(trace_path)
    assert isinstance(diag, DiagnosticViewData)
    assert len(diag.samples_by_id) == 2
    assert "tabletop_divider_mesh" in diag.nominal_worlds
    assert "tabletop_divider_mesh" in diag.nominal_q_by_scene
    assert "tabletop_divider_mesh" in diag.recipes_by_scene
    assert len(diag.region_clouds) >= 2

    # Layer 1: region_aggregated clouds preserve exact bucket count conservation
    for cloud in diag.region_clouds:
        assert cloud.scene_id == "tabletop_divider_mesh"
        assert cloud.passed_points_world.ndim == 2 and cloud.passed_points_world.shape[1] == 3
        assert cloud.failed_points_world.ndim == 2 and cloud.failed_points_world.shape[1] == 3
        assert np.all(np.isfinite(cloud.passed_points_world))
        assert np.all(np.isfinite(cloud.failed_points_world))
        assert len(cloud.passed_points_world) == cloud.bucket_counts.get("passed", 0)
        assert len(cloud.passed_points_world) + len(cloud.failed_points_world) == sum(
            cloud.bucket_counts.values()
        )

    # Layer 2: sample_attempt snapshot restores exact world state for an attempt
    sample_id, sample_trace = next(iter(diag.samples_by_id.items()))
    first_trial = sample_trace.world_trials[0]
    snap = build_attempt_snapshot(diag, sample_id, first_trial.attempt_idx)

    assert isinstance(snap, AttemptSnapshot)
    assert snap.sample_id == sample_id
    assert snap.scene_id == "tabletop_divider_mesh"
    assert snap.attempt_idx == first_trial.attempt_idx
    assert isinstance(snap.world, mw.WorldModel)
    assert snap.q_all.shape == (snap.world.total_dof,)
    assert np.all(np.isfinite(snap.q_all))
    assert snap.passed_points_world.ndim == 2 and snap.passed_points_world.shape[1] == 3
    assert snap.failed_points_world.ndim == 2 and snap.failed_points_world.shape[1] == 3
    assert len(snap.passed_points_world) + len(snap.failed_points_world) == len(
        first_trial.goal_trials
    )
    assert sum(snap.bucket_counts.values()) == len(first_trial.goal_trials)

    if first_trial.extra_obstacles:
        world_object_ids = set(snap.world.object_ids)
        for obs in first_trial.extra_obstacles:
            assert obs.obstacle_id in world_object_ids

    # Error handling for unknown sample_id / attempt_idx
    with pytest.raises((KeyError, ValueError)):
        build_attempt_snapshot(diag, "nonexistent_sample_id", 0)
    with pytest.raises((KeyError, ValueError)):
        build_attempt_snapshot(diag, sample_id, 9999)


def test_prepare_diagnostic_view_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_diagnostic_view(tmp_path / "missing_trace.json")

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_diagnostic_view(bad_json)


# ---------------------------------------------------------------------------
# 3. Sample view (`prepare_sample_view`, `load_sample_snapshot`, `solve_goal_ik`)
# ---------------------------------------------------------------------------


def test_prepare_sample_view_all_input_forms_and_snapshot_and_ik(tmp_path: Path) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)

    # Form 1: dataset directory containing manifest.yaml
    dir_view = prepare_sample_view(dataset_dir)
    assert isinstance(dir_view, SampleViewData)
    assert len(dir_view.entries) == 2
    for entry in dir_view.entries:
        assert entry.problem_path.is_file()
        assert entry.scene_id == "tabletop_divider_mesh"
        assert entry.tier == "short"
        assert entry.split == "dev"

    # Form 2: manifest.yaml file directly
    manifest_view = prepare_sample_view(dataset_dir / "manifest.yaml")
    assert len(manifest_view.entries) == 2
    assert [e.sample_id for e in manifest_view.entries] == [
        e.sample_id for e in dir_view.entries
    ]

    # Form 3: single problem.yaml file
    first_problem_path = dir_view.entries[0].problem_path
    single_view = prepare_sample_view(first_problem_path)
    assert len(single_view.entries) == 1
    assert single_view.entries[0].problem_path.resolve() == first_problem_path.resolve()

    # Load snapshot & verify resolved goals
    snap = load_sample_snapshot(dir_view.entries[0])
    assert isinstance(snap, SampleSnapshot)
    assert snap.entry == dir_view.entries[0]
    assert isinstance(snap.problem, mw.Problem)
    assert isinstance(snap.world, mw.WorldModel)
    assert snap.initial_q_all.shape == (snap.world.total_dof,)
    assert np.all(np.isfinite(snap.initial_q_all))
    assert set(snap.goal_poses_world.keys()) == {"arm_a", "arm_b"}
    for arm_id in ("arm_a", "arm_b"):
        assert len(snap.goal_poses_world[arm_id]) == 2
        for pose in snap.goal_poses_world[arm_id]:
            assert isinstance(pose, mw.Pose)
            assert np.all(np.isfinite(pose.xyz))

    # solve_goal_ik: feasible goal succeeds without collision; far pose returns None
    query = snap.world.create_query()
    arm_a_task = next(a for a in snap.problem.arms if a.id == "arm_a")
    arm_a_ref_q = np.asarray(arm_a_task.initial_q, dtype=float)
    q_sol, status = solve_goal_ik(
        snap.world,
        query,
        "arm_a",
        snap.goal_poses_world["arm_a"][0],
        arm_a_ref_q,
    )
    assert q_sol is not None
    assert q_sol.shape == arm_a_ref_q.shape
    assert np.all(np.isfinite(q_sol))
    assert isinstance(status, str) and len(status) > 0
    assert "colliding" not in status.lower()

    unreachable_pose = mw.Pose(xyz=(10.0, 10.0, 10.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
    q_none, status_none = solve_goal_ik(
        snap.world,
        query,
        "arm_a",
        unreachable_pose,
        arm_a_ref_q,
        dls_seeds=4,
        max_iterations=20,
    )
    assert q_none is None
    assert isinstance(status_none, str) and len(status_none) > 0


def test_prepare_sample_view_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_sample_view(tmp_path / "missing_dataset")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        prepare_sample_view(empty_dir)

    bad_yaml = tmp_path / "not_a_problem.yaml"
    bad_yaml.write_text("foo: bar\n", encoding="utf-8")
    with pytest.raises((ValueError, mw.FormatError)):
        prepare_sample_view(bad_yaml)


# ---------------------------------------------------------------------------
# 4. serve_view fail-fast validation (never blocks / never starts Viser)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_port", [0, -1, 65536, 70000])
def test_serve_view_rejects_invalid_port_before_startup(
    tmp_path: Path,
    bad_port: int,
) -> None:
    recipe_path = _write_recipe(tmp_path / "recipe.yaml")
    cfg = ViewConfig(mode=ViewMode.RECIPE, target=recipe_path, port=bad_port)
    with pytest.raises(ValueError):
        serve_view(cfg)


@pytest.mark.parametrize(
    "mode",
    [ViewMode.RECIPE, ViewMode.DIAGNOSTIC, ViewMode.SAMPLE],
)
def test_serve_view_rejects_missing_target_before_startup(
    tmp_path: Path,
    mode: ViewMode,
) -> None:
    cfg = ViewConfig(
        mode=mode,
        target=tmp_path / "does_not_exist.yaml",
        port=8080,
        diagnostic_layer=DiagnosticLayer.REGION_AGGREGATED,
    )
    with pytest.raises(FileNotFoundError):
        serve_view(cfg)


def test_serve_view_rejects_incompatible_target_before_startup(tmp_path: Path) -> None:
    bad_file = tmp_path / "garbage.txt"
    bad_file.write_text("not valid yaml or json {{{", encoding="utf-8")
    for mode in (ViewMode.RECIPE, ViewMode.DIAGNOSTIC, ViewMode.SAMPLE):
        cfg = ViewConfig(mode=mode, target=bad_file, port=8080)
        with pytest.raises((ValueError, mw.FormatError)):
            serve_view(cfg)
