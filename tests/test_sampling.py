"""Black-box tests for deterministic sha256 substreams, draw_plan, and sample_region_pose."""

from __future__ import annotations

import math

import multiarm_world as mw
import numpy as np
import pytest

from multiarm_dataset_gen.config import Recipe, RegionSpec
from multiarm_dataset_gen.sampling import SubstreamKey, draw_plan, make_rng, sample_region_pose


def _sample_recipe() -> Recipe:
    """Build a valid multi-arm Recipe exercising obstacles, alternating, and pool_random."""
    return Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "sampling_test_scene",
            "scene": "/abs/path/scene.yaml",
            "initial_q": {
                "by_robot": {
                    "ur7e": {
                        "nominal_rad": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
                        "jitter_rad": 0.05,
                    }
                }
            },
            "extra_obstacles": {
                "count_range": [1, 3],
                "placement": {
                    "parent": "world",
                    "x_range_m": [-0.3, 0.3],
                    "y_range_m": [-0.3, 0.3],
                    "surface_z_m": 0.0,
                    "anchor": "bottom",
                },
                "templates": [
                    {
                        "name": "small_box",
                        "shape": "box",
                        "weight": 1.0,
                        "size_x_range_m": [0.05, 0.12],
                        "size_y_range_m": [0.05, 0.12],
                        "size_z_range_m": [0.06, 0.16],
                    },
                    {
                        "name": "tall_cyl",
                        "shape": "cylinder",
                        "weight": 1.0,
                        "radius_range_m": [0.03, 0.06],
                        "length_range_m": [0.10, 0.20],
                    },
                ],
            },
            "regions": {
                "r_shared": {
                    "parent": "world",
                    "box_min_m": [-0.1, -0.1, 0.2],
                    "box_max_m": [0.1, 0.1, 0.4],
                },
                "r_left": {
                    "parent": "world",
                    "box_min_m": [-0.4, -0.2, 0.2],
                    "box_max_m": [-0.2, 0.2, 0.4],
                },
                "r_right": {
                    "parent": "world",
                    "box_min_m": [0.2, -0.2, 0.2],
                    "box_max_m": [0.4, 0.2, 0.4],
                },
            },
            "arm_tasks": {
                "arm_alt": {
                    "mode": "alternating",
                    "pool_a": [{"region_id": "r_shared", "weight": 1.0}],
                    "pool_b": [
                        {"region_id": "r_left", "weight": 1.0},
                        {"region_id": "r_right", "weight": 1.0},
                    ],
                },
                "arm_pool": {
                    "mode": "pool_random",
                    "pool": [
                        {"region_id": "r_shared", "weight": 1.0},
                        {"region_id": "r_left", "weight": 1.0},
                        {"region_id": "r_right", "weight": 1.0},
                    ],
                    "avoid_consecutive_same": True,
                },
            },
        }
    )


def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 3x3 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Substream RNG determinism & isolation
# ---------------------------------------------------------------------------


def test_make_rng_determinism_and_field_isolation() -> None:
    base = SubstreamKey(
        master_seed=20261219,
        scene_id="scene_a",
        tier="short",
        split="dev",
        sample_idx=0,
        attempt_idx=0,
        substream="goals",
    )
    seq_a = make_rng(base).random(16)
    seq_b = make_rng(base).random(16)
    np.testing.assert_array_equal(seq_a, seq_b)

    # Changing any single field must produce an independent substream
    variants = [
        SubstreamKey(20261220, "scene_a", "short", "dev", 0, 0, "goals"),
        SubstreamKey(20261219, "scene_b", "short", "dev", 0, 0, "goals"),
        SubstreamKey(20261219, "scene_a", "long", "dev", 0, 0, "goals"),
        SubstreamKey(20261219, "scene_a", "short", "test", 0, 0, "goals"),
        SubstreamKey(20261219, "scene_a", "short", "dev", 1, 0, "goals"),
        SubstreamKey(20261219, "scene_a", "short", "dev", 0, 1, "goals"),
        SubstreamKey(20261219, "scene_a", "short", "dev", 0, 0, "obstacles_plan"),
    ]
    for variant in variants:
        seq_v = make_rng(variant).random(16)
        assert not np.array_equal(seq_a, seq_v)


def test_make_rng_rejects_invalid_key_fields() -> None:
    bad_keys = [
        SubstreamKey(-1, "s", "t", "sp", 0, 0, "sub"),
        SubstreamKey(0, "s", "t", "sp", -1, 0, "sub"),
        SubstreamKey(0, "s", "t", "sp", 0, -1, "sub"),
        SubstreamKey(0, "", "t", "sp", 0, 0, "sub"),
        SubstreamKey(0, "s", "", "sp", 0, 0, "sub"),
        SubstreamKey(0, "s", "t", "", 0, 0, "sub"),
        SubstreamKey(0, "s", "t", "sp", 0, 0, ""),
    ]
    for key in bad_keys:
        with pytest.raises(ValueError):
            make_rng(key)


# ---------------------------------------------------------------------------
# draw_plan determinism, isolation, and Sample-level locking properties
# ---------------------------------------------------------------------------


def test_draw_plan_deterministic_and_isolated_across_tier_split_sample() -> None:
    recipe = _sample_recipe()
    p1 = draw_plan(recipe, master_seed=100, tier="short", split="dev", sample_idx=3, num_goals=8)
    p2 = draw_plan(recipe, master_seed=100, tier="short", split="dev", sample_idx=3, num_goals=8)
    assert p1 == p2

    # Different tier, split, or sample_idx should not collide across a batch of samples
    plans_dev = [
        draw_plan(recipe, master_seed=100, tier="short", split="dev", sample_idx=i, num_goals=8)
        for i in range(10)
    ]
    plans_test = [
        draw_plan(recipe, master_seed=100, tier="short", split="test", sample_idx=i, num_goals=8)
        for i in range(10)
    ]
    plans_long = [
        draw_plan(recipe, master_seed=100, tier="long", split="dev", sample_idx=i, num_goals=8)
        for i in range(10)
    ]
    assert [p.arm_region_sequences for p in plans_dev] != [
        p.arm_region_sequences for p in plans_test
    ]
    assert [p.arm_region_sequences for p in plans_dev] != [
        p.arm_region_sequences for p in plans_long
    ]
    assert [p.obstacles for p in plans_dev] != [p.obstacles for p in plans_test]


def test_draw_plan_locks_obstacles_sequences_and_alternating_phase() -> None:
    recipe = _sample_recipe()
    phases_seen: set[int] = set()
    counts_seen: set[int] = set()

    for idx in range(40):
        plan = draw_plan(
            recipe, master_seed=777, tier="short", split="dev", sample_idx=idx, num_goals=10
        )
        # Obstacles within [1, 3] and valid dimensions
        assert 1 <= len(plan.obstacles) <= 3
        counts_seen.add(len(plan.obstacles))
        for obs in plan.obstacles:
            if obs.shape == "box":
                assert len(obs.dimensions_m) == 3
                assert all(d > 0.0 for d in obs.dimensions_m)
            else:
                assert obs.shape == "cylinder"
                assert len(obs.dimensions_m) == 2
                assert all(d > 0.0 for d in obs.dimensions_m)

        # pool_random with avoid_consecutive_same=True never repeats adjacent regions
        seq_pool = plan.arm_region_sequences["arm_pool"]
        assert len(seq_pool) == 10
        for prev_r, next_r in zip(seq_pool, seq_pool[1:], strict=False):
            assert prev_r != next_r

        # alternating strictly alternates pool_a <-> pool_b according to start phase
        phase = plan.alternating_start_phases["arm_alt"]
        assert phase in (0, 1)
        phases_seen.add(phase)
        seq_alt = plan.arm_region_sequences["arm_alt"]
        assert len(seq_alt) == 10
        for goal_idx, region_id in enumerate(seq_alt):
            if (goal_idx + phase) % 2 == 0:
                assert region_id == "r_shared"
            else:
                assert region_id in ("r_left", "r_right")

    # Over 40 samples, both alternating start phases (0 and 1) and multiple obstacle counts occur
    assert phases_seen == {0, 1}
    assert len(counts_seen) >= 2


def test_draw_plan_edge_cases_and_invalid_args() -> None:
    recipe = _sample_recipe()
    # num_goals == 1 with avoid_consecutive_same=True works
    p_one = draw_plan(recipe, master_seed=0, tier="t", split="s", sample_idx=0, num_goals=1)
    assert len(p_one.arm_region_sequences["arm_pool"]) == 1
    assert len(p_one.arm_region_sequences["arm_alt"]) == 1

    # Zero obstacles recipe produces empty obstacles tuple
    zero_obs_data = recipe.model_dump()
    zero_obs_data["extra_obstacles"] = {"count_range": [0, 0]}
    zero_obs_recipe = Recipe.model_validate(zero_obs_data)
    p_zero = draw_plan(
        zero_obs_recipe, master_seed=0, tier="t", split="s", sample_idx=0, num_goals=3
    )
    assert p_zero.obstacles == ()

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError):
        draw_plan(recipe, master_seed=-1, tier="t", split="s", sample_idx=0, num_goals=1)
    with pytest.raises(ValueError):
        draw_plan(recipe, master_seed=0, tier="", split="s", sample_idx=0, num_goals=1)
    with pytest.raises(ValueError):
        draw_plan(recipe, master_seed=0, tier="t", split="", sample_idx=0, num_goals=1)
    with pytest.raises(ValueError):
        draw_plan(recipe, master_seed=0, tier="t", split="s", sample_idx=-1, num_goals=1)
    with pytest.raises(ValueError):
        draw_plan(recipe, master_seed=0, tier="t", split="s", sample_idx=0, num_goals=0)


# ---------------------------------------------------------------------------
# sample_region_pose: bounds, zero-thickness, tool +Z yaw & spherical-cap tilt
# ---------------------------------------------------------------------------


def test_sample_region_pose_bounds_zero_thickness_and_unit_quaternion() -> None:
    region = RegionSpec(
        parent="table",
        box_min_m=(-0.2, 0.1, 0.3),
        box_max_m=(0.2, 0.1, 0.5),  # zero-thickness in Y
        nominal_rpy_deg=(180.0, 0.0, 0.0),
        yaw_deg_range=(-45.0, 45.0),
        tilt_max_deg=25.0,
    )
    rng1 = np.random.default_rng(12345)
    rng2 = np.random.default_rng(12345)
    pose1 = sample_region_pose(region, rng1)
    pose2 = sample_region_pose(region, rng2)
    np.testing.assert_allclose(pose1.xyz, pose2.xyz)
    np.testing.assert_allclose(pose1.quat_xyzw, pose2.quat_xyzw)

    for _ in range(200):
        pose = sample_region_pose(region, rng1)
        x, y, z = float(pose.xyz[0]), float(pose.xyz[1]), float(pose.xyz[2])
        assert -0.2 <= x <= 0.2
        assert y == pytest.approx(0.1, abs=1e-12)
        assert 0.3 <= z <= 0.5
        q = tuple(float(v) for v in pose.quat_xyzw)
        norm = math.sqrt(sum(v * v for v in q))
        assert abs(norm - 1.0) <= mw.QUATERNION_NORM_TOLERANCE


def test_sample_region_pose_zero_tilt_preserves_tool_z_and_applies_yaw() -> None:
    # Downward-facing nominal tool +Z = (0, 0, -1)
    region = RegionSpec(
        parent="world",
        box_min_m=(0.0, 0.0, 0.0),
        box_max_m=(0.0, 0.0, 0.0),
        nominal_rpy_deg=(180.0, 0.0, 0.0),
        yaw_deg_range=(-180.0, 180.0),
        tilt_max_deg=0.0,
    )
    rng = np.random.default_rng(2026)
    nominal_z = np.array([0.0, 0.0, -1.0])
    x_angles: list[float] = []

    for _ in range(300):
        pose = sample_region_pose(region, rng)
        rot = _quat_xyzw_to_rotmat(pose.quat_xyzw)
        tool_z = rot[:, 2]
        np.testing.assert_allclose(tool_z, nominal_z, atol=1e-6)
        tool_x = rot[:, 0]
        x_angles.append(math.atan2(float(tool_x[1]), float(tool_x[0])))

    # Yaw should span the full circle
    assert min(x_angles) < -2.8
    assert max(x_angles) > 2.8


@pytest.mark.parametrize(
    ("nominal_rpy_deg", "expected_nominal_z"),
    [
        ((180.0, 0.0, 0.0), np.array([0.0, 0.0, -1.0])),  # downward-facing gripper
        ((0.0, 90.0, 0.0), np.array([1.0, 0.0, 0.0])),  # side-facing gripper
    ],
)
def test_sample_region_pose_spherical_cap_uniform_tilt(
    nominal_rpy_deg: tuple[float, float, float],
    expected_nominal_z: np.ndarray,
) -> None:
    """Verify tool +Z tilt follows cos(tilt) ~ U(cos(tilt_max), 1) with no pole bunching."""
    tilt_max_deg = 60.0
    cos_min = math.cos(math.radians(tilt_max_deg))  # 0.5
    region = RegionSpec(
        parent="world",
        box_min_m=(0.0, 0.0, 0.0),
        box_max_m=(0.0, 0.0, 0.0),
        nominal_rpy_deg=nominal_rpy_deg,
        yaw_deg_range=(-180.0, 180.0),
        tilt_max_deg=tilt_max_deg,
    )
    rng = np.random.default_rng(999)
    n_samples = 4000
    cos_tilts = np.empty(n_samples, dtype=float)

    for i in range(n_samples):
        pose = sample_region_pose(region, rng)
        rot = _quat_xyzw_to_rotmat(pose.quat_xyzw)
        tool_z = rot[:, 2]
        cos_t = float(np.clip(np.dot(tool_z, expected_nominal_z), -1.0, 1.0))
        assert cos_t >= cos_min - 1e-6
        cos_tilts[i] = cos_t

    # For cos(tilt) ~ U(0.5, 1.0): mean = 0.75, median = 0.75, std = 0.5 / sqrt(12) ~= 0.1443.
    # (By contrast, naive uniform-in-angle tilt ~ U(0, 60 deg) has mean cos ~= 0.827.)
    expected_mean = 0.5 * (1.0 + cos_min)
    expected_std = (1.0 - cos_min) / math.sqrt(12.0)
    assert abs(float(np.mean(cos_tilts)) - expected_mean) < 0.015
    assert abs(float(np.median(cos_tilts)) - expected_mean) < 0.02
    assert abs(float(np.std(cos_tilts)) - expected_std) < 0.015
