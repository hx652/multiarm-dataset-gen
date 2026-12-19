"""Unit 1 P0 regression tests covering Stage A, weight validation, return_home, and ID safety."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import pydantic
import pytest
import yaml

from multiarm_dataset_gen.config import Recipe, SamplingBudgets, Suite
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.trace import SampleOutcome, WorldRejectionReason

REAL_PILOT_DIR = Path("/home/fainic/data/auto-research/datasets/v1_pilot")
REAL_SCENE_PATH = REAL_PILOT_DIR / "scenes" / "tabletop_divider_mesh" / "scene.yaml"
REAL_ROBOT_YAML = REAL_PILOT_DIR / "robots" / "ur7e_2f85" / "robot.yaml"


def _minimal_recipe_dict() -> dict[str, Any]:
    return {
        "recipe_version": "1.0",
        "scene_id": "test_scene",
        "scene": "scenes/test_scene/scene.yaml",
        "initial_q": {
            "by_robot": {
                "ur7e": {
                    "nominal_rad": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
                    "jitter_rad": 0.05,
                }
            },
            "clearance": {"default_margin_m": 0.01},
        },
        "regions": {
            "reg_a": {
                "parent": "world",
                "box_min_m": [-0.1, -0.1, 0.2],
                "box_max_m": [0.1, 0.1, 0.4],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-180.0, 180.0],
                "tilt_max_deg": 15.0,
            },
            "reg_b": {
                "parent": "world",
                "box_min_m": [0.2, -0.1, 0.2],
                "box_max_m": [0.4, 0.1, 0.4],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-90.0, 90.0],
                "tilt_max_deg": 0.0,
            },
        },
        "arm_tasks": {
            "arm_0": {
                "mode": "pool_random",
                "pool": [
                    {"region_id": "reg_a", "weight": 1.0},
                    {"region_id": "reg_b", "weight": 1.0},
                ],
                "avoid_consecutive_same": True,
            }
        },
    }


def _minimal_suite_dict() -> dict[str, Any]:
    return {
        "suite_version": "1.0",
        "suite_name": "test_suite",
        "robot_track": "ur7e",
        "master_seed": 42,
        "tiers": {"short": 4},
        "splits": {"dev": 5},
        "recipes": ["recipe_a.yaml"],
    }


def _build_penetrating_scene(tmp_path: Path) -> Path:
    """Create a minimal scene with two overlapping static objects (unperturbed penetration)."""
    robot_dir = REAL_ROBOT_YAML.parent
    for item in robot_dir.iterdir():
        (tmp_path / item.name).symlink_to(item)

    scene_path = tmp_path / "scene.yaml"
    scene_data = {
        "schema_version": "1.0",
        "scene_id": "penetrating_base_scene",
        "world_frame": "world",
        "arms": [
            {
                "id": "arm_a",
                "robot": "robot.yaml",
                "base_pose": {
                    "xyz": [-0.58, 0.0, 0.72],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
            }
        ],
        "objects": [
            {
                "id": "overlap_a",
                "pose": {"xyz": [0.4, 0.0, 0.5], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                "shapes": [{"type": "box", "size": [0.2, 0.2, 0.2]}],
            },
            {
                "id": "overlap_b",
                "pose": {"xyz": [0.45, 0.0, 0.5], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                "shapes": [{"type": "box", "size": [0.2, 0.2, 0.2]}],
            },
        ],
    }
    scene_path.write_text(yaml.safe_dump(scene_data), encoding="utf-8")
    return scene_path


# ---------------------------------------------------------------------------
# Regression 1: Unperturbed base scene with fixed penetration and k=0 rejected
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_ROBOT_YAML.is_file(),
    reason=f"Real pilot robot not available at {REAL_ROBOT_YAML}",
)
def test_stage_a_rejects_unperturbed_fixed_penetration_with_zero_obstacles(
    tmp_path: Path,
) -> None:
    scene_path = _build_penetrating_scene(tmp_path)
    scene_model = mw.SceneModel.load_file(scene_path)

    recipe = Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "penetrating_base_scene",
            "scene": str(scene_path),
            "object_perturbations": {},
            "initial_q": {
                "by_robot": {
                    "ur7e_2f85": {
                        "nominal_rad": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                        "jitter_rad": 0.02,
                    }
                }
            },
            "extra_obstacles": {"count_range": [0, 0]},
            "regions": {
                "arm_a_zone": {
                    "parent": "world",
                    "box_min_m": [-0.22, -0.10, 1.12],
                    "box_max_m": [-0.06, 0.10, 1.24],
                    "nominal_rpy_deg": [180.0, 0.0, 0.0],
                    "yaw_deg_range": [-45.0, 45.0],
                    "tilt_max_deg": 5.0,
                }
            },
            "arm_tasks": {
                "arm_a": {
                    "mode": "pool_random",
                    "pool": [{"region_id": "arm_a_zone", "weight": 1.0}],
                }
            },
        }
    )

    plan = draw_plan(
        recipe,
        master_seed=101,
        tier="short",
        split="dev",
        sample_idx=0,
        num_goals=1,
    )
    assert plan.obstacles == ()

    budgets = SamplingBudgets(
        max_world_attempts=2,
        max_initial_q_retries=10,
        max_obstacle_placement_retries=10,
        max_goal_retries=10,
        fixed_penetration_tolerance_m=0.0001,
    )
    rules = mw.ProblemRules(
        position_tolerance_m=0.005,
        orientation_tolerance_rad=math.radians(5.0),
        must_stop=False,
        return_home=False,
    )

    problem, trace = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=scene_path,
        rules=rules,
        budgets=budgets,
        master_seed=101,
    )

    assert problem is None
    assert trace.outcome == SampleOutcome.EXHAUSTED
    assert trace.accepted_attempt is None
    assert len(trace.world_trials) == budgets.max_world_attempts
    for wt in trace.world_trials:
        assert wt.succeeded is False
        assert wt.rejection_reason == WorldRejectionReason.FIXED_PENETRATION
        assert wt.obstacle_placement_retries is None
        assert wt.initial_q_retries is None
        assert wt.goal_trials == ()


# ---------------------------------------------------------------------------
# Regression 2: Tiny but vastly unequal weights with avoid_consecutive_same=True
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("w_a", "w_b"),
    [
        (1e-15, 9e-13),
        (1e-14, 2e-14),
        (1e-12, 5e-12),
    ],
)
def test_avoid_consecutive_same_rejects_tiny_unequal_weights(w_a: float, w_b: float) -> None:
    data = _minimal_recipe_dict()
    data["arm_tasks"]["arm_0"] = {
        "mode": "pool_random",
        "pool": [
            {"region_id": "reg_a", "weight": w_a},
            {"region_id": "reg_b", "weight": w_b},
        ],
        "avoid_consecutive_same": True,
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(data)


def test_avoid_consecutive_same_accepts_tiny_equal_weights() -> None:
    data = _minimal_recipe_dict()
    data["arm_tasks"]["arm_0"] = {
        "mode": "pool_random",
        "pool": [
            {"region_id": "reg_a", "weight": 1e-15},
            {"region_id": "reg_b", "weight": 1e-15},
        ],
        "avoid_consecutive_same": True,
    }
    recipe = Recipe.model_validate(data)
    assert recipe.scene_id == "test_scene"


# ---------------------------------------------------------------------------
# Regression 3: return_home=True without matching joint tolerance raises ValueError
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
@pytest.mark.parametrize(
    "home_joint_tolerance_m",
    [None, 0.01],
)
def test_generate_one_rejects_return_home_missing_revolute_tolerance(
    home_joint_tolerance_m: float | None,
) -> None:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = Recipe.model_validate(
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
                }
            },
            "regions": {
                "arm_a_zone": {
                    "parent": "table",
                    "box_min_m": [-0.22, -0.32, 1.12],
                    "box_max_m": [-0.06, -0.14, 1.24],
                },
                "arm_b_zone": {
                    "parent": "table",
                    "box_min_m": [-0.22, 0.36, 1.12],
                    "box_max_m": [-0.06, 0.54, 1.24],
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
    plan = draw_plan(
        recipe,
        master_seed=7,
        tier="short",
        split="dev",
        sample_idx=0,
        num_goals=1,
    )
    rules = mw.ProblemRules(
        position_tolerance_m=0.005,
        orientation_tolerance_rad=math.radians(5.0),
        must_stop=False,
        return_home=True,
        home_joint_tolerance_rad=None,
        home_joint_tolerance_m=home_joint_tolerance_m,
    )
    budgets = SamplingBudgets(max_world_attempts=2, max_goal_retries=5)

    with pytest.raises(ValueError):
        generate_one(
            scene_model,
            recipe,
            plan,
            scene_path=REAL_SCENE_PATH,
            rules=rules,
            budgets=budgets,
            master_seed=7,
        )


# ---------------------------------------------------------------------------
# Regression 4: Reject '__' or path separators in scene_id / tier / split
# ---------------------------------------------------------------------------

BAD_IDENTIFIERS = (
    "a__b",
    "__leading",
    "trailing__",
    "a/b",
    "a\\b",
    "../escape",
    "/abs",
)


@pytest.mark.parametrize("bad_id", BAD_IDENTIFIERS)
def test_recipe_rejects_unsafe_scene_id(bad_id: str) -> None:
    data = _minimal_recipe_dict()
    data["scene_id"] = bad_id
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(data)


@pytest.mark.parametrize("bad_id", BAD_IDENTIFIERS)
def test_suite_rejects_unsafe_tier_and_split_names(bad_id: str) -> None:
    bad_tier = copy.deepcopy(_minimal_suite_dict())
    bad_tier["tiers"] = {bad_id: 4}
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(bad_tier)

    bad_split = copy.deepcopy(_minimal_suite_dict())
    bad_split["splits"] = {bad_id: 5}
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(bad_split)


@pytest.mark.parametrize("bad_id", BAD_IDENTIFIERS)
def test_draw_plan_rejects_unsafe_tier_and_split(bad_id: str) -> None:
    recipe = Recipe.model_validate(_minimal_recipe_dict())
    with pytest.raises(ValueError):
        draw_plan(
            recipe,
            master_seed=1,
            tier=bad_id,
            split="dev",
            sample_idx=0,
            num_goals=2,
        )
    with pytest.raises(ValueError):
        draw_plan(
            recipe,
            master_seed=1,
            tier="short",
            split=bad_id,
            sample_idx=0,
            num_goals=2,
        )
