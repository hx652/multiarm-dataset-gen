"""Black-box tests for Recipe and Suite Pydantic schemas and YAML loaders."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml

from multiarm_dataset_gen.config import (
    Recipe,
    Suite,
    load_recipe,
    load_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_RECIPE = REPO_ROOT / "examples" / "recipe_minimal.yaml"
EXAMPLE_SUITE = REPO_ROOT / "examples" / "suite_minimal.yaml"


def _minimal_recipe_dict() -> dict[str, Any]:
    """Return a valid raw Recipe mapping for mutation-based negative tests."""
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
    """Return a valid raw Suite mapping for mutation-based negative tests."""
    return {
        "suite_version": "1.0",
        "suite_name": "test_suite",
        "robot_track": "ur7e",
        "master_seed": 42,
        "tiers": {"short": 4},
        "splits": {"dev": 5},
        "recipes": ["recipe_a.yaml"],
    }


# ---------------------------------------------------------------------------
# YAML loader tests (examples & error handling)
# ---------------------------------------------------------------------------


def test_load_example_recipe_resolves_scene_path() -> None:
    recipe = load_recipe(EXAMPLE_RECIPE)
    assert recipe.recipe_version == "1.0"
    assert recipe.scene_id == "tabletop_divider_mesh"
    scene_path = Path(recipe.scene)
    assert scene_path.is_absolute()
    expected_scene = (EXAMPLE_RECIPE.parent / "scenes/tabletop_divider_mesh/scene.yaml").resolve()
    assert scene_path == expected_scene
    assert set(recipe.regions.keys()) == {"shared_center", "left_private"}
    assert set(recipe.arm_tasks.keys()) == {"arm_0", "arm_1"}


def test_load_example_suite_resolves_recipe_paths() -> None:
    suite = load_suite(EXAMPLE_SUITE)
    assert suite.suite_version == "1.0"
    assert suite.suite_name == "example_v1"
    assert suite.robot_track == "ur7e"
    assert suite.master_seed == 20261219
    assert suite.tiers == {"short": 4, "long": 10}
    assert suite.splits == {"dev": 20, "test": 30}
    assert len(suite.recipes) == 1
    resolved = Path(suite.recipes[0])
    assert resolved.is_absolute()
    assert resolved == EXAMPLE_RECIPE.resolve()


def test_load_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_recipe(tmp_path / "does_not_exist.yaml")
    with pytest.raises(FileNotFoundError):
        load_suite(tmp_path / "does_not_exist.yaml")


def test_load_yaml_syntax_error_and_non_mapping_raise_value_error(tmp_path: Path) -> None:
    bad_syntax = tmp_path / "bad_syntax.yaml"
    bad_syntax.write_text("scene_id: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_recipe(bad_syntax)
    with pytest.raises(ValueError):
        load_suite(bad_syntax)

    non_mapping = tmp_path / "list_top.yaml"
    non_mapping.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_recipe(non_mapping)
    with pytest.raises(ValueError):
        load_suite(non_mapping)


def test_load_duplicate_yaml_keys_raises_value_error(tmp_path: Path) -> None:
    dup_recipe = tmp_path / "dup_recipe.yaml"
    dup_recipe.write_text(
        EXAMPLE_RECIPE.read_text(encoding="utf-8") + "\nscene_id: duplicate_id\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_recipe(dup_recipe)

    dup_suite = tmp_path / "dup_suite.yaml"
    dup_suite.write_text(
        EXAMPLE_SUITE.read_text(encoding="utf-8") + "\nsuite_name: duplicate_name\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_suite(dup_suite)


def test_load_invalid_schema_raises_validation_error(tmp_path: Path) -> None:
    raw = _minimal_recipe_dict()
    raw["unknown_extra_field"] = 123
    bad_recipe = tmp_path / "bad_recipe.yaml"
    bad_recipe.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_recipe(bad_recipe)

    raw_suite = _minimal_suite_dict()
    raw_suite["master_seed"] = -1
    bad_suite = tmp_path / "bad_suite.yaml"
    bad_suite.write_text(yaml.safe_dump(raw_suite), encoding="utf-8")
    with pytest.raises(pydantic.ValidationError):
        load_suite(bad_suite)


# ---------------------------------------------------------------------------
# Recipe schema validation tests
# ---------------------------------------------------------------------------


def test_recipe_forbids_suite_fields_and_unknown_fields() -> None:
    for forbidden in ("num_goals", "split", "seed", "unknown_field"):
        data = _minimal_recipe_dict()
        data[forbidden] = 1
        with pytest.raises(pydantic.ValidationError):
            Recipe.model_validate(data)


def test_avoid_consecutive_same_rejects_single_region_and_unequal_weights() -> None:
    # Single region in pool
    single = _minimal_recipe_dict()
    single["arm_tasks"]["arm_0"] = {
        "mode": "pool_random",
        "pool": [{"region_id": "reg_a", "weight": 1.0}],
        "avoid_consecutive_same": True,
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(single)

    # Unequal weights in pool
    unequal = _minimal_recipe_dict()
    unequal["arm_tasks"]["arm_0"] = {
        "mode": "pool_random",
        "pool": [
            {"region_id": "reg_a", "weight": 1.0},
            {"region_id": "reg_b", "weight": 2.0},
        ],
        "avoid_consecutive_same": True,
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(unequal)

    # Equal weights (non-1.0) should be accepted
    equal_non_unit = _minimal_recipe_dict()
    equal_non_unit["arm_tasks"]["arm_0"] = {
        "mode": "pool_random",
        "pool": [
            {"region_id": "reg_a", "weight": 2.5},
            {"region_id": "reg_b", "weight": 2.5},
        ],
        "avoid_consecutive_same": True,
    }
    recipe = Recipe.model_validate(equal_non_unit)
    assert recipe.scene_id == "test_scene"


def test_extra_obstacles_rejects_invalid_shapes_anchor_and_missing_fields() -> None:
    # Unsupported shape (e.g. sphere / mesh)
    for bad_shape in ("sphere", "mesh", "capsule"):
        data = _minimal_recipe_dict()
        data["extra_obstacles"] = {
            "count_range": [0, 1],
            "placement": {
                "parent": "world",
                "x_range_m": [-0.2, 0.2],
                "y_range_m": [-0.2, 0.2],
                "surface_z_m": 0.0,
                "anchor": "bottom",
            },
            "templates": [
                {
                    "name": "bad_obs",
                    "shape": bad_shape,
                    "weight": 1.0,
                    "radius_range_m": [0.03, 0.05],
                }
            ],
        }
        with pytest.raises(pydantic.ValidationError):
            Recipe.model_validate(data)

    # Unsupported anchor (only "bottom" allowed in v1)
    bad_anchor = _minimal_recipe_dict()
    bad_anchor["extra_obstacles"] = {
        "count_range": [0, 1],
        "placement": {
            "parent": "world",
            "x_range_m": [-0.2, 0.2],
            "y_range_m": [-0.2, 0.2],
            "surface_z_m": 0.0,
            "anchor": "center",
        },
        "templates": [
            {
                "name": "box1",
                "shape": "box",
                "size_x_range_m": [0.05, 0.1],
                "size_y_range_m": [0.05, 0.1],
                "size_z_range_m": [0.05, 0.1],
            }
        ],
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(bad_anchor)

    # count_range[1] > 0 requires placement and non-empty templates
    missing_placement = _minimal_recipe_dict()
    missing_placement["extra_obstacles"] = {
        "count_range": [0, 1],
        "templates": [
            {
                "name": "box1",
                "shape": "box",
                "size_x_range_m": [0.05, 0.1],
                "size_y_range_m": [0.05, 0.1],
                "size_z_range_m": [0.05, 0.1],
            }
        ],
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(missing_placement)

    missing_templates = _minimal_recipe_dict()
    missing_templates["extra_obstacles"] = {
        "count_range": [1, 2],
        "placement": {
            "parent": "world",
            "x_range_m": [-0.2, 0.2],
            "y_range_m": [-0.2, 0.2],
            "surface_z_m": 0.0,
        },
        "templates": [],
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(missing_templates)

    # Non-positive obstacle dimensions rejected
    zero_size = _minimal_recipe_dict()
    zero_size["extra_obstacles"] = {
        "count_range": [0, 1],
        "placement": {
            "parent": "world",
            "x_range_m": [-0.2, 0.2],
            "y_range_m": [-0.2, 0.2],
            "surface_z_m": 0.0,
        },
        "templates": [
            {
                "name": "cyl1",
                "shape": "cylinder",
                "radius_range_m": [0.0, 0.05],
                "length_range_m": [0.1, 0.2],
            }
        ],
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(zero_size)


def test_recipe_rejects_missing_required_fields_and_invalid_ranges() -> None:
    # Missing required top-level fields
    for required_field in ("scene_id", "scene", "initial_q", "regions", "arm_tasks"):
        data = _minimal_recipe_dict()
        del data[required_field]
        with pytest.raises(pydantic.ValidationError):
            Recipe.model_validate(data)

    # Empty initial_q (neither by_arm nor by_robot)
    empty_init = _minimal_recipe_dict()
    empty_init["initial_q"] = {}
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(empty_init)

    # Inverted region box_min_m > box_max_m
    bad_box = _minimal_recipe_dict()
    bad_box["regions"]["reg_a"]["box_min_m"] = [0.2, -0.1, 0.2]
    bad_box["regions"]["reg_a"]["box_max_m"] = [0.1, 0.1, 0.4]
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(bad_box)

    # Zero-thickness planar region (min == max on an axis) is allowed
    planar = _minimal_recipe_dict()
    planar["regions"]["reg_a"]["box_min_m"] = [-0.1, -0.1, 0.25]
    planar["regions"]["reg_a"]["box_max_m"] = [0.1, 0.1, 0.25]
    Recipe.model_validate(planar)

    # tilt_max_deg outside [0, 180]
    for bad_tilt in (-1.0, 180.1, float("nan")):
        bad_t = _minimal_recipe_dict()
        bad_t["regions"]["reg_a"]["tilt_max_deg"] = bad_tilt
        with pytest.raises(pydantic.ValidationError):
            Recipe.model_validate(bad_t)

    # Unknown region_id in arm_tasks
    unknown_reg = _minimal_recipe_dict()
    unknown_reg["arm_tasks"]["arm_0"]["pool"][0]["region_id"] = "nonexistent"
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(unknown_reg)

    # Object perturbation self-parent and 2-level parent chain rejected
    self_parent = _minimal_recipe_dict()
    self_parent["object_perturbations"] = {"obj_a": {"parent": "obj_a"}}
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(self_parent)

    two_level = _minimal_recipe_dict()
    two_level["object_perturbations"] = {
        "obj_a": {"parent": "table"},
        "obj_b": {"parent": "obj_a"},
    }
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(two_level)

    # Negative clearance margin rejected
    neg_margin = _minimal_recipe_dict()
    neg_margin["initial_q"]["clearance"]["default_margin_m"] = -0.01
    with pytest.raises(pydantic.ValidationError):
        Recipe.model_validate(neg_margin)


# ---------------------------------------------------------------------------
# Suite schema validation tests
# ---------------------------------------------------------------------------


def test_suite_rejects_missing_fields_and_invalid_ranges() -> None:
    # Valid baseline
    base = _minimal_suite_dict()
    Suite.model_validate(base)

    # Missing required fields
    required_suite_fields = (
        "suite_name",
        "robot_track",
        "master_seed",
        "tiers",
        "splits",
        "recipes",
    )
    for required_field in required_suite_fields:
        data = copy.deepcopy(base)
        del data[required_field]
        with pytest.raises(pydantic.ValidationError):
            Suite.model_validate(data)

    # Non-positive tier goals or split counts
    bad_tier = copy.deepcopy(base)
    bad_tier["tiers"] = {"short": 0}
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(bad_tier)

    bad_split = copy.deepcopy(base)
    bad_split["splits"] = {"dev": 0}
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(bad_split)

    # Empty recipes list
    empty_recipes = copy.deepcopy(base)
    empty_recipes["recipes"] = []
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(empty_recipes)

    # Invalid budgets
    bad_budget = copy.deepcopy(base)
    bad_budget["budgets"] = {"max_world_attempts": 0}
    with pytest.raises(pydantic.ValidationError):
        Suite.model_validate(bad_budget)
