"""Black-box integration tests for `generate_one` on the real tabletop_divider_mesh scene."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import pytest

from multiarm_dataset_gen.config import Recipe, SamplingBudgets
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.trace import (
    GoalOutcomeBucket,
    SampleOutcome,
    WorldRejectionReason,
)

REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)


def _default_rules() -> mw.ProblemRules:
    return mw.ProblemRules(
        position_tolerance_m=0.005,
        orientation_tolerance_rad=math.radians(5.0),
        must_stop=False,
        return_home=True,
        home_joint_tolerance_rad=math.radians(2.0),
    )


def _reachable_recipe() -> Recipe:
    """Build a valid reachable recipe for tabletop_divider_mesh (arm_a, arm_b, ur7e_2f85)."""
    return Recipe.model_validate(
        {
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
    )


def _compile_recipe_clearance(world: mw.WorldModel, recipe: Recipe) -> mw.CompiledClearance:
    cfg = recipe.initial_q.clearance
    policy = mw.ClearancePolicy(
        default_margin_m=cfg.default_margin_m,
        self_margin_m=cfg.self_margin_m,
        environment_margin_m=cfg.environment_margin_m,
        inter_arm_margin_m=cfg.inter_arm_margin_m,
    )
    return world.compile_clearance(policy)


def test_generate_one_valid_problem_clearance_and_empty_ik_candidates() -> None:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = _reachable_recipe()
    budgets = SamplingBudgets(
        max_world_attempts=10,
        max_initial_q_retries=50,
        max_obstacle_placement_retries=30,
        max_goal_retries=50,
    )
    plan = draw_plan(
        recipe,
        master_seed=20261219,
        tier="short",
        split="dev",
        sample_idx=0,
        num_goals=2,
    )

    problem, trace = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=_default_rules(),
        budgets=budgets,
        master_seed=20261219,
    )

    assert problem is not None
    assert trace.outcome == SampleOutcome.ACCEPTED
    assert trace.accepted_attempt is not None
    assert 0 <= trace.accepted_attempt < len(trace.world_trials)
    assert trace.world_trials[trace.accepted_attempt].succeeded is True
    assert trace.obstacle_count == len(plan.obstacles) == 1

    # Round-trip into multiarm_world WorldModel and validate_problem
    world = mw.WorldModel.from_problem(problem)
    mw.validate_problem(world, problem)

    # Extra obstacles count matches locked plan
    assert len(problem.extra_obstacles) == len(plan.obstacles)

    # Every goal must have empty ik_candidates by default
    arms_by_id = {arm.id: arm for arm in problem.arms}
    assert set(arms_by_id.keys()) == {"arm_a", "arm_b"}
    for arm_id, arm_task in arms_by_id.items():
        assert len(arm_task.goals) == 2
        for goal in arm_task.goals:
            assert len(goal.ik_candidates) == 0
        assert world.within_position_limits(arm_id, arm_task.initial_q)

    # Full-world joint initial_q satisfies ClearancePolicy and static environment has no penetration
    query = world.create_query()
    compiled_clearance = _compile_recipe_clearance(world, recipe)
    q_all = np.concatenate(
        [np.asarray(arms_by_id[aid].initial_q, dtype=np.float64) for aid in world.arm_ids]
    )
    assert not query.within_world_distance(q_all, compiled_clearance)
    assert not query.check_fixed_penetration(tolerance_m=budgets.fixed_penetration_tolerance_m)


def test_generate_one_is_deterministic() -> None:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = _reachable_recipe()
    budgets = SamplingBudgets(max_world_attempts=10, max_goal_retries=50)
    plan = draw_plan(
        recipe,
        master_seed=123456,
        tier="short",
        split="dev",
        sample_idx=1,
        num_goals=2,
    )

    prob1, trace1 = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=_default_rules(),
        budgets=budgets,
        master_seed=123456,
    )
    prob2, trace2 = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=_default_rules(),
        budgets=budgets,
        master_seed=123456,
    )

    assert prob1 is not None
    assert prob2 is not None
    assert trace1 == trace2
    assert prob1.sample_id == prob2.sample_id
    assert len(prob1.arms) == len(prob2.arms)
    for arm1, arm2 in zip(prob1.arms, prob2.arms, strict=True):
        assert arm1.id == arm2.id
        np.testing.assert_allclose(arm1.initial_q, arm2.initial_q)
        assert len(arm1.goals) == len(arm2.goals)
        for g1, g2 in zip(arm1.goals, arm2.goals, strict=True):
            assert g1.parent == g2.parent
            np.testing.assert_allclose(g1.local_pose.xyz, g2.local_pose.xyz)
            np.testing.assert_allclose(g1.local_pose.quat_xyzw, g2.local_pose.quat_xyzw)


def test_generate_one_unreachable_dead_zone_exhausts_gracefully() -> None:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    raw: dict[str, Any] = _reachable_recipe().model_dump()
    raw["extra_obstacles"] = {"count_range": [0, 0]}
    # Place arm_a's target region 5+ meters away (well beyond UR7e reach)
    raw["regions"]["arm_a_zone"] = {
        "parent": "world",
        "box_min_m": [5.0, 5.0, 5.0],
        "box_max_m": [5.1, 5.1, 5.1],
        "nominal_rpy_deg": [180.0, 0.0, 0.0],
        "yaw_deg_range": [0.0, 0.0],
        "tilt_max_deg": 0.0,
    }
    unreachable_recipe = Recipe.model_validate(raw)
    budgets = SamplingBudgets(
        max_world_attempts=3,
        max_initial_q_retries=20,
        max_obstacle_placement_retries=10,
        max_goal_retries=4,
    )
    plan = draw_plan(
        unreachable_recipe,
        master_seed=99,
        tier="short",
        split="dev",
        sample_idx=0,
        num_goals=2,
    )

    problem, trace = generate_one(
        scene_model,
        unreachable_recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=_default_rules(),
        budgets=budgets,
        master_seed=99,
    )

    assert problem is None
    assert trace.outcome == SampleOutcome.EXHAUSTED
    assert trace.accepted_attempt is None
    assert len(trace.world_trials) == budgets.max_world_attempts
    for idx, wt in enumerate(trace.world_trials):
        assert wt.attempt_idx == idx
        assert wt.succeeded is False
        assert wt.rejection_reason == WorldRejectionReason.GOAL_BUDGET_EXHAUSTED
        assert wt.failed_arm_id == "arm_a"
        assert wt.failed_goal_idx == 0
        assert len(wt.goal_trials) == budgets.max_goal_retries
        assert all(gt.bucket == GoalOutcomeBucket.IK_NO_SOLUTION for gt in wt.goal_trials)


def test_generate_one_rejects_scene_mismatch_and_relative_scene_path() -> None:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = _reachable_recipe()
    budgets = SamplingBudgets(max_world_attempts=2, max_goal_retries=2)
    plan = draw_plan(recipe, master_seed=1, tier="short", split="dev", sample_idx=0, num_goals=1)

    # Relative scene_path must raise ValueError
    with pytest.raises(ValueError):
        generate_one(
            scene_model,
            recipe,
            plan,
            scene_path=Path("scenes/tabletop_divider_mesh/scene.yaml"),
            rules=_default_rules(),
            budgets=budgets,
            master_seed=1,
        )

    # Mismatched scene_id must raise ValueError
    bad_raw = recipe.model_dump()
    bad_raw["scene_id"] = "other_scene"
    bad_recipe = Recipe.model_validate(bad_raw)
    bad_plan = draw_plan(
        bad_recipe, master_seed=1, tier="short", split="dev", sample_idx=0, num_goals=1
    )
    with pytest.raises(ValueError):
        generate_one(
            scene_model,
            bad_recipe,
            bad_plan,
            scene_path=REAL_SCENE_PATH,
            rules=_default_rules(),
            budgets=budgets,
            master_seed=1,
        )
