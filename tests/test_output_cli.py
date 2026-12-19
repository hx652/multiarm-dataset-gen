"""Black-box tests for `output.py` writers/loaders and `cli.py` (`dry-run`, `run`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import pytest
import yaml

from multiarm_dataset_gen.cli import build_parser, main
from multiarm_dataset_gen.config import Recipe, SamplingBudgets
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.output import (
    Manifest,
    ManifestEntry,
    ProvenanceMetadata,
    load_diagnostic_trace,
    write_dataset,
    write_diagnostic_trace,
    write_problem_atomic,
)
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.score import make_report, score
from multiarm_dataset_gen.trace import (
    DiagnosticBundle,
    GoalOutcomeBucket,
    GoalTrial,
    ObstacleRecord,
    PlacedObstacleRecord,
    PoseRecord,
    SampleOutcome,
    SampleTrace,
    WorldRejectionReason,
    WorldTrial,
)

REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)


def _reachable_recipe_dict(scene_path: Path = REAL_SCENE_PATH) -> dict[str, Any]:
    return {
        "recipe_version": "1.0",
        "scene_id": "tabletop_divider_mesh",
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


def _generate_valid_sample() -> tuple[mw.Problem, SampleTrace, Recipe]:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = Recipe.model_validate(_reachable_recipe_dict())
    plan = draw_plan(
        recipe,
        master_seed=20261219,
        tier="short",
        split="dev",
        sample_idx=0,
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
    problem, trace = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=rules,
        budgets=budgets,
        master_seed=20261219,
    )
    assert problem is not None
    return problem, trace, recipe


def _synthetic_recipe() -> Recipe:
    return Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "diag_scene",
            "scene": "/abs/path/diag_scene/scene.yaml",
            "initial_q": {
                "by_robot": {
                    "ur7e": {
                        "nominal_rad": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
                        "jitter_rad": 0.05,
                    }
                }
            },
            "regions": {
                "reg_a": {
                    "parent": "world",
                    "box_min_m": [-0.1, -0.1, 0.2],
                    "box_max_m": [0.1, 0.1, 0.4],
                },
                "reg_b": {
                    "parent": "world",
                    "box_min_m": [0.2, -0.1, 0.2],
                    "box_max_m": [0.4, 0.1, 0.4],
                },
            },
            "arm_tasks": {
                "arm_0": {
                    "mode": "alternating",
                    "pool_a": [{"region_id": "reg_a", "weight": 1.0}],
                    "pool_b": [{"region_id": "reg_b", "weight": 1.0}],
                }
            },
        }
    )


def _rich_sample_trace() -> SampleTrace:
    """Build a multi-attempt SampleTrace exercising all WorldTrial/GoalTrial fields."""
    gt_static = GoalTrial(
        attempt_idx=0,
        arm_id="arm_0",
        goal_idx=0,
        retry_idx=0,
        region_id="reg_a",
        local_xyz_m=(0.01, -0.02, 0.25),
        world_xyz_m=(0.01, -0.02, 0.25),
        world_quat_xyzw=(1.0, 0.0, 0.0, 0.0),
        bucket=GoalOutcomeBucket.STATIC_ENV_COLLISION,
        colliding_object_id="divider_b",
        colliding_neighbor_arm_id=None,
        ik_solution_count=4,
        feasible_ik_count=0,
    )
    gt_neighbor = GoalTrial(
        attempt_idx=0,
        arm_id="arm_0",
        goal_idx=0,
        retry_idx=1,
        region_id="reg_a",
        local_xyz_m=(0.02, -0.01, 0.26),
        world_xyz_m=(0.02, -0.01, 0.26),
        world_quat_xyzw=(0.0, 1.0, 0.0, 0.0),
        bucket=GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION,
        colliding_object_id=None,
        colliding_neighbor_arm_id="arm_1",
        ik_solution_count=2,
        feasible_ik_count=0,
    )
    gt_pass_0 = GoalTrial(
        attempt_idx=1,
        arm_id="arm_0",
        goal_idx=0,
        retry_idx=0,
        region_id="reg_a",
        local_xyz_m=(0.0, 0.0, 0.3),
        world_xyz_m=(0.0, 0.0, 0.3),
        world_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bucket=GoalOutcomeBucket.PASSED,
        ik_solution_count=6,
        feasible_ik_count=3,
    )
    gt_pass_1 = GoalTrial(
        attempt_idx=1,
        arm_id="arm_0",
        goal_idx=1,
        retry_idx=0,
        region_id="reg_b",
        local_xyz_m=(0.3, 0.0, 0.3),
        world_xyz_m=(0.3, 0.0, 0.3),
        world_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bucket=GoalOutcomeBucket.PASSED,
        ik_solution_count=8,
        feasible_ik_count=5,
    )

    wt_fail = WorldTrial(
        attempt_idx=0,
        succeeded=False,
        rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
        obstacle_placement_retries=1,
        initial_q_retries=2,
        failed_arm_id="arm_0",
        failed_goal_idx=0,
        pose_overrides_objects={
            "divider_b": PoseRecord(xyz_m=(0.01, -0.34, 0.92), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
        },
        extra_obstacles=(
            PlacedObstacleRecord(
                obstacle_id="obs_0",
                shape="box",
                dimensions_m=(0.08, 0.08, 0.12),
                pose=PoseRecord(xyz_m=(0.42, 0.10, 0.78), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),
                rgba=(0.7, 0.3, 0.2, 1.0),
            ),
        ),
        initial_q={"arm_0": (0.0, -1.5, 1.2, -1.2, -1.5, 0.0)},
        goal_trials=(gt_static, gt_neighbor),
    )
    wt_ok = WorldTrial(
        attempt_idx=1,
        succeeded=True,
        rejection_reason=None,
        obstacle_placement_retries=0,
        initial_q_retries=0,
        failed_arm_id=None,
        failed_goal_idx=None,
        pose_overrides_objects={
            "divider_b": PoseRecord(xyz_m=(0.0, -0.33, 0.92), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
        },
        extra_obstacles=(
            PlacedObstacleRecord(
                obstacle_id="obs_0",
                shape="box",
                dimensions_m=(0.08, 0.08, 0.12),
                pose=PoseRecord(xyz_m=(0.45, -0.10, 0.78), quat_xyzw=(0.0, 0.0, 0.0, 1.0)),
                rgba=(0.7, 0.3, 0.2, 1.0),
            ),
        ),
        initial_q={"arm_0": (0.01, -1.51, 1.21, -1.19, -1.52, 0.02)},
        goal_trials=(gt_pass_0, gt_pass_1),
    )

    return SampleTrace(
        sample_id="diag_scene__short__dev__0000",
        scene_id="diag_scene",
        tier="short",
        split="dev",
        sample_idx=0,
        obstacle_count=1,
        arm_region_sequences={"arm_0": ("reg_a", "reg_b")},
        outcome=SampleOutcome.ACCEPTED,
        accepted_attempt=1,
        world_trials=(wt_fail, wt_ok),
        obstacles=(
            ObstacleRecord(
                obstacle_id="obs_0",
                template_name="small_box",
                shape="box",
                dimensions_m=(0.08, 0.08, 0.12),
                rgba=(0.7, 0.3, 0.2, 1.0),
            ),
        ),
        alternating_start_phases={"arm_0": 0},
    )


# ---------------------------------------------------------------------------
# write_problem_atomic tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_write_problem_atomic_round_trip_and_no_leftover_temps(tmp_path: Path) -> None:
    problem, _, _ = _generate_valid_sample()
    target = tmp_path / "problems" / "tabletop_divider_mesh" / "short" / "sample_0.yaml"

    write_problem_atomic(problem, target)

    assert target.is_file()
    assert list(target.parent.iterdir()) == [target]

    loaded = mw.load_problem(target)
    assert loaded.sample_id == problem.sample_id
    assert Path(loaded.scene) == Path(problem.scene)
    assert len(loaded.arms) == len(problem.arms)
    for arm_orig, arm_loaded in zip(problem.arms, loaded.arms, strict=True):
        assert arm_orig.id == arm_loaded.id
        np.testing.assert_allclose(arm_orig.initial_q, arm_loaded.initial_q)
        assert len(arm_orig.goals) == len(arm_loaded.goals)


def test_write_problem_atomic_invalid_object_leaves_no_stray_files(tmp_path: Path) -> None:
    bad_problem = mw.Problem(
        sample_id="",
        scene="/nonexistent/scene.yaml",
        rules=mw.ProblemRules(
            position_tolerance_m=0.005,
            orientation_tolerance_rad=0.1,
            return_home=False,
        ),
        arms=[],
    )

    # Case 1: target does not exist yet
    new_dir = tmp_path / "fresh_dir"
    target = new_dir / "bad_problem.yaml"
    with pytest.raises((mw.FormatError, ValueError, OSError)):
        write_problem_atomic(bad_problem, target)
    assert not target.exists()
    if new_dir.exists():
        assert list(new_dir.iterdir()) == []

    # Case 2: existing target must remain intact and no temp files left behind
    existing = tmp_path / "existing.yaml"
    existing.write_text("sentinel: intact\n", encoding="utf-8")
    with pytest.raises((mw.FormatError, ValueError, OSError)):
        write_problem_atomic(bad_problem, existing)
    assert existing.read_text(encoding="utf-8") == "sentinel: intact\n"
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == ["existing.yaml"]


# ---------------------------------------------------------------------------
# write_dataset tests
# ---------------------------------------------------------------------------


def test_write_dataset_publishes_full_layout_and_enforces_overwrite(tmp_path: Path) -> None:
    recipe = _synthetic_recipe()
    trace = _rich_sample_trace()
    report = make_report(score(trace, recipe), recipes={recipe.scene_id: recipe})

    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    suite_src = src_dir / "suite.yaml"
    suite_src.write_text("suite_version: '1.0'\nsuite_name: test_suite\n", encoding="utf-8")
    recipe_src = src_dir / "diag_scene.yaml"
    recipe_src.write_text("recipe_version: '1.0'\nscene_id: diag_scene\n", encoding="utf-8")

    manifest = Manifest(
        manifest_version="1.0",
        suite_name="test_suite",
        robot_track="ur7e",
        master_seed=20261219,
        generator_version="0.1.0",
        entries=(
            ManifestEntry(
                sample_id=trace.sample_id,
                scene_id=trace.scene_id,
                tier=trace.tier,
                split=trace.split,
                sample_idx=trace.sample_idx,
                obstacle_count=trace.obstacle_count,
                problem="problems/diag_scene/short/dev/diag_scene__short__dev__0000.yaml",
            ),
        ),
    )
    provenance = ProvenanceMetadata(
        generator_version="0.1.0",
        multiarm_world_schema_version=mw.SCHEMA_VERSION,
        created_at_utc="2026-12-19T00:00:00Z",
        git_commit="abc1234",
    )

    out_dir = tmp_path / "dataset_out"
    write_dataset(
        out_dir,
        manifest=manifest,
        report=report,
        suite_source=suite_src,
        recipe_sources={recipe.scene_id: recipe_src},
        provenance=provenance,
        overwrite=False,
    )

    # Check manifest.yaml
    manifest_doc = yaml.safe_load((out_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest_doc["manifest_version"] == "1.0"
    assert manifest_doc["suite_name"] == "test_suite"
    assert manifest_doc["robot_track"] == "ur7e"
    assert manifest_doc["master_seed"] == 20261219
    assert len(manifest_doc["entries"]) == 1
    assert manifest_doc["entries"][0]["sample_id"] == trace.sample_id

    # Check report.yaml
    report_doc = yaml.safe_load((out_dir / "report.yaml").read_text(encoding="utf-8"))
    assert report_doc["total_samples"] == 1
    assert report_doc["accepted_samples"] == 1
    assert report_doc["exhausted_samples"] == 0
    assert "world_acceptance" in report_doc
    assert "arm_region_stats" in report_doc
    assert "region_tvd" in report_doc
    assert "same_region_step_m" in report_doc
    assert "cross_region_step_m" in report_doc

    # Check provenance snapshots
    assert (out_dir / "provenance" / "suite.yaml").read_text(encoding="utf-8") == (
        suite_src.read_text(encoding="utf-8")
    )
    assert (out_dir / "provenance" / "recipes" / "diag_scene.yaml").read_text(
        encoding="utf-8"
    ) == recipe_src.read_text(encoding="utf-8")
    meta_doc = yaml.safe_load(
        (out_dir / "provenance" / "metadata.yaml").read_text(encoding="utf-8")
    )
    assert meta_doc["generator_version"] == "0.1.0"
    assert meta_doc["multiarm_world_schema_version"] == mw.SCHEMA_VERSION
    assert meta_doc["created_at_utc"] == "2026-12-19T00:00:00Z"
    assert meta_doc["git_commit"] == "abc1234"

    # overwrite=False must protect non-empty output_dir
    with pytest.raises(FileExistsError):
        write_dataset(
            out_dir,
            manifest=manifest,
            report=report,
            suite_source=suite_src,
            recipe_sources={recipe.scene_id: recipe_src},
            provenance=provenance,
            overwrite=False,
        )

    # overwrite=True must succeed and update artifacts
    updated_manifest = Manifest(
        manifest_version="1.0",
        suite_name="updated_suite",
        robot_track="ur7e",
        master_seed=999,
        generator_version="0.1.0",
        entries=manifest.entries,
    )
    write_dataset(
        out_dir,
        manifest=updated_manifest,
        report=report,
        suite_source=suite_src,
        recipe_sources={recipe.scene_id: recipe_src},
        provenance=provenance,
        overwrite=True,
    )
    manifest_doc2 = yaml.safe_load((out_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest_doc2["suite_name"] == "updated_suite"
    assert manifest_doc2["master_seed"] == 999


def test_write_dataset_missing_source_raises_file_not_found(tmp_path: Path) -> None:
    recipe = _synthetic_recipe()
    trace = _rich_sample_trace()
    report = make_report(score(trace, recipe), recipes={recipe.scene_id: recipe})
    manifest = Manifest(
        manifest_version="1.0",
        suite_name="s",
        robot_track="ur7e",
        master_seed=0,
        generator_version="0.1.0",
        entries=(),
    )
    provenance = ProvenanceMetadata(
        generator_version="0.1.0",
        multiarm_world_schema_version=mw.SCHEMA_VERSION,
        created_at_utc="2026-12-19T00:00:00Z",
    )

    with pytest.raises(FileNotFoundError):
        write_dataset(
            tmp_path / "out_missing_suite",
            manifest=manifest,
            report=report,
            suite_source=tmp_path / "no_such_suite.yaml",
            recipe_sources={},
            provenance=provenance,
            overwrite=False,
        )


# ---------------------------------------------------------------------------
# write_diagnostic_trace / load_diagnostic_trace tests
# ---------------------------------------------------------------------------


def test_diagnostic_trace_lossless_round_trip_with_world_trial_state(tmp_path: Path) -> None:
    recipe = _synthetic_recipe()
    trace = _rich_sample_trace()
    trace_path = tmp_path / "traces" / "diag_bundle.json"

    write_diagnostic_trace(
        [trace],
        trace_path,
        scene_paths={recipe.scene_id: Path("/abs/path/diag_scene/scene.yaml")},
        recipes={recipe.scene_id: recipe},
    )
    assert trace_path.is_file()

    bundle = load_diagnostic_trace(trace_path)
    assert isinstance(bundle, DiagnosticBundle)
    assert bundle.scene_paths == {"diag_scene": "/abs/path/diag_scene/scene.yaml"}
    assert "diag_scene" in bundle.recipes
    assert Recipe.model_validate(bundle.recipes["diag_scene"]) == recipe
    assert bundle.traces == (trace,)

    # Spot-check WorldTrial scene parameters preserved losslessly
    wt0 = bundle.traces[0].world_trials[0]
    assert wt0.pose_overrides_objects is not None
    assert "divider_b" in wt0.pose_overrides_objects
    assert wt0.extra_obstacles is not None and len(wt0.extra_obstacles) == 1
    assert wt0.initial_q == {"arm_0": (0.0, -1.5, 1.2, -1.2, -1.5, 0.0)}
    assert wt0.goal_trials[0].colliding_object_id == "divider_b"
    assert wt0.goal_trials[1].colliding_neighbor_arm_id == "arm_1"


def test_diagnostic_trace_empty_and_error_handling(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty_trace.json"
    write_diagnostic_trace([], empty_path)
    bundle = load_diagnostic_trace(empty_path)
    assert bundle.traces == ()

    with pytest.raises(FileNotFoundError):
        load_diagnostic_trace(tmp_path / "does_not_exist.json")

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_diagnostic_trace(corrupt)

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text('{"format_version": "1.0", "traces": [{"bad": true}]}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_diagnostic_trace(bad_schema)


# ---------------------------------------------------------------------------
# CLI dry-run and run end-to-end tests
# ---------------------------------------------------------------------------


def test_cli_parser_and_no_subcommand_returns_zero() -> None:
    parser = build_parser()
    assert parser is not None
    assert main([]) == 0


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_dry_run_default_context_and_suite_tier_override(tmp_path: Path) -> None:
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(yaml.safe_dump(_reachable_recipe_dict()), encoding="utf-8")

    # 1. dry-run without --suite uses default context (num_goals=4, tier/split="dry_run", seed=0)
    trace_default = tmp_path / "dry_default.json"
    rc = main(["dry-run", str(recipe_path), "-n", "2", "--trace-out", str(trace_default)])
    assert rc == 0
    assert trace_default.is_file()

    bundle_default = load_diagnostic_trace(trace_default)
    assert len(bundle_default.traces) == 2
    for st in bundle_default.traces:
        assert st.tier == "dry_run"
        assert st.split == "dry_run"
        assert st.scene_id == "tabletop_divider_mesh"
        for seq in st.arm_region_sequences.values():
            assert len(seq) == 4

    # 2. dry-run with --suite and --tier/--split overrides inherits suite tier num_goals
    suite_path = tmp_path / "suite.yaml"
    suite_data = {
        "suite_version": "1.0",
        "suite_name": "pilot_dry_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 777,
        "tiers": {"short": 2, "long": 5},
        "splits": {"dev": 1},
        "budgets": {"max_world_attempts": 10, "max_goal_retries": 50},
        "recipes": [recipe_path.name],
    }
    suite_path.write_text(yaml.safe_dump(suite_data), encoding="utf-8")

    trace_override = tmp_path / "dry_override.json"
    rc2 = main(
        [
            "dry-run",
            str(recipe_path),
            "-n",
            "1",
            "--suite",
            str(suite_path),
            "--tier",
            "short",
            "--split",
            "dev",
            "--trace-out",
            str(trace_override),
        ]
    )
    assert rc2 == 0
    bundle_override = load_diagnostic_trace(trace_override)
    assert len(bundle_override.traces) == 1
    st0 = bundle_override.traces[0]
    assert st0.tier == "short"
    assert st0.split == "dev"
    for seq in st0.arm_region_sequences.values():
        assert len(seq) == 2


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_run_end_to_end_and_overwrite_protection(tmp_path: Path) -> None:
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(yaml.safe_dump(_reachable_recipe_dict()), encoding="utf-8")

    suite_path = tmp_path / "suite.yaml"
    suite_data = {
        "suite_version": "1.0",
        "suite_name": "pilot_e2e",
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
    suite_path.write_text(yaml.safe_dump(suite_data), encoding="utf-8")

    out_dir = tmp_path / "generated_dataset"
    trace_out = tmp_path / "saved_trace.json"

    rc = main(
        [
            "run",
            str(suite_path),
            "-o",
            str(out_dir),
            "--save-trace",
            str(trace_out),
        ]
    )
    assert rc == 0

    # Verify full output layout
    assert (out_dir / "manifest.yaml").is_file()
    assert (out_dir / "report.yaml").is_file()
    assert (out_dir / "provenance" / "suite.yaml").is_file()
    assert (out_dir / "provenance" / "metadata.yaml").is_file()
    assert (out_dir / "provenance" / "recipes" / "tabletop_divider_mesh.yaml").is_file()
    assert trace_out.is_file()

    manifest_doc = yaml.safe_load((out_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest_doc["suite_name"] == "pilot_e2e"
    assert len(manifest_doc["entries"]) == 2
    for entry in manifest_doc["entries"]:
        prob_path = out_dir / entry["problem"]
        assert prob_path.is_file()
        loaded = mw.load_problem(prob_path)
        world = mw.WorldModel.from_problem(loaded)
        mw.validate_problem(world, loaded)

    report_doc = yaml.safe_load((out_dir / "report.yaml").read_text(encoding="utf-8"))
    assert report_doc["total_samples"] == 2
    assert report_doc["accepted_samples"] == 2
    assert report_doc["exhausted_samples"] == 0

    bundle = load_diagnostic_trace(trace_out)
    assert len(bundle.traces) == 2

    # Second run into non-empty output_dir without --overwrite must fail with non-zero exit code
    rc_no_overwrite = main(["run", str(suite_path), "-o", str(out_dir)])
    assert rc_no_overwrite != 0

    # Second run with --overwrite must succeed
    rc_overwrite = main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc_overwrite == 0
