"""Black-box tests for pure-function scoreboard (`score`, `merge`, `make_report`)."""

from __future__ import annotations

import copy
import math

import pytest

from multiarm_dataset_gen.config import Recipe
from multiarm_dataset_gen.score import make_report, merge, score
from multiarm_dataset_gen.trace import (
    GoalOutcomeBucket,
    GoalTrial,
    SampleOutcome,
    SampleTrace,
    WorldRejectionReason,
    WorldTrial,
)

IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


def _walkthrough_recipe() -> Recipe:
    """Recipe matching Section 4 of docs/recipe-format.md (with zero-thickness Z option)."""
    return Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "tabletop_divider_mesh",
            "scene": "/abs/tabletop_divider_mesh/scene.yaml",
            "initial_q": {
                "by_robot": {
                    "ur7e": {
                        "nominal_rad": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
                        "jitter_rad": 0.05,
                    }
                }
            },
            "regions": {
                "shared_center": {
                    "parent": "table",
                    "box_min_m": [0.0, 0.0, 0.2],
                    "box_max_m": [1.0, 1.0, 0.2],  # zero-thickness Z axis (L == 0)
                },
                "left_private": {
                    "parent": "table",
                    "box_min_m": [0.0, 0.0, 0.0],
                    "box_max_m": [1.0, 1.0, 1.0],
                },
            },
            "arm_tasks": {
                "arm_0": {
                    "mode": "alternating",
                    "pool_a": [{"region_id": "shared_center", "weight": 1.0}],
                    "pool_b": [{"region_id": "left_private", "weight": 1.0}],
                },
                "arm_1": {
                    "mode": "pool_random",
                    "pool": [
                        {"region_id": "shared_center", "weight": 1.0},
                        {"region_id": "left_private", "weight": 1.0},
                    ],
                    "avoid_consecutive_same": True,
                },
            },
        }
    )


def _walkthrough_trace() -> SampleTrace:
    """Handcrafted SampleTrace matching docs/recipe-format.md Section 4:

    - Attempt 0 fails at arm_0 goal 1 (5 GoalTrials: 1 PASSED, 2 STATIC_ENV_COLLISION
      [divider, obs_0], 1 IK_NO_SOLUTION, 1 NEIGHBOR_BASE_COLLISION [arm_1]).
    - Attempt 1 succeeds (5 GoalTrials: 1 SELF_COLLISION, 4 PASSED).
    Total: 10 GoalTrials; only Attempt 1's 4 PASSED goals enter admitted stats.
    """
    attempt_0_trials = (
        GoalTrial(
            attempt_idx=0,
            arm_id="arm_0",
            goal_idx=0,
            retry_idx=0,
            region_id="shared_center",
            local_xyz_m=(0.95, 0.95, 0.2),
            world_xyz_m=(0.95, 0.95, 0.2),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.STATIC_ENV_COLLISION,
            colliding_object_id="divider",
            ik_solution_count=4,
            feasible_ik_count=0,
        ),
        # Locally PASSED in discarded Attempt 0 — placed in bin 4 (0.9) and far in world space
        # so we can assert it NEVER pollutes admitted histogram or step distances.
        GoalTrial(
            attempt_idx=0,
            arm_id="arm_0",
            goal_idx=0,
            retry_idx=1,
            region_id="shared_center",
            local_xyz_m=(0.9, 0.9, 0.2),
            world_xyz_m=(99.0, 99.0, 0.2),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.PASSED,
            ik_solution_count=6,
            feasible_ik_count=2,
        ),
        GoalTrial(
            attempt_idx=0,
            arm_id="arm_0",
            goal_idx=1,
            retry_idx=0,
            region_id="left_private",
            local_xyz_m=(0.5, 0.5, 0.5),
            world_xyz_m=(0.5, 0.5, 0.5),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.IK_NO_SOLUTION,
            ik_solution_count=0,
            feasible_ik_count=0,
        ),
        GoalTrial(
            attempt_idx=0,
            arm_id="arm_0",
            goal_idx=1,
            retry_idx=1,
            region_id="left_private",
            local_xyz_m=(0.5, 0.5, 0.5),
            world_xyz_m=(0.5, 0.5, 0.5),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.STATIC_ENV_COLLISION,
            colliding_object_id="obs_0",
            ik_solution_count=3,
            feasible_ik_count=0,
        ),
        GoalTrial(
            attempt_idx=0,
            arm_id="arm_0",
            goal_idx=1,
            retry_idx=2,
            region_id="left_private",
            local_xyz_m=(0.5, 0.5, 0.5),
            world_xyz_m=(0.5, 0.5, 0.5),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION,
            colliding_neighbor_arm_id="arm_1",
            ik_solution_count=2,
            feasible_ik_count=0,
        ),
    )

    attempt_1_trials = (
        # arm_0 goal 0 in bin 0 (x=0.1, y=0.1)
        GoalTrial(
            attempt_idx=1,
            arm_id="arm_0",
            goal_idx=0,
            retry_idx=0,
            region_id="shared_center",
            local_xyz_m=(0.1, 0.1, 0.2),
            world_xyz_m=(0.0, 0.0, 0.2),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.PASSED,
            ik_solution_count=4,
            feasible_ik_count=2,
        ),
        # arm_0 goal 1: retry 0 self_collision, retry 1 passed (step distance from goal 0 = 0.3 m)
        GoalTrial(
            attempt_idx=1,
            arm_id="arm_0",
            goal_idx=1,
            retry_idx=0,
            region_id="left_private",
            local_xyz_m=(0.3, 0.3, 0.3),
            world_xyz_m=(0.3, 0.3, 0.3),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.SELF_COLLISION,
            ik_solution_count=2,
            feasible_ik_count=0,
        ),
        GoalTrial(
            attempt_idx=1,
            arm_id="arm_0",
            goal_idx=1,
            retry_idx=1,
            region_id="left_private",
            local_xyz_m=(0.3, 0.3, 0.3),
            world_xyz_m=(0.3, 0.0, 0.2),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.PASSED,
            ik_solution_count=4,
            feasible_ik_count=1,
        ),
        # arm_1 goal 0 & goal 1 (cross-region step distance = 0.5 m)
        GoalTrial(
            attempt_idx=1,
            arm_id="arm_1",
            goal_idx=0,
            retry_idx=0,
            region_id="left_private",
            local_xyz_m=(0.5, 0.5, 0.5),
            world_xyz_m=(0.0, 0.0, 0.0),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.PASSED,
            ik_solution_count=4,
            feasible_ik_count=2,
        ),
        GoalTrial(
            attempt_idx=1,
            arm_id="arm_1",
            goal_idx=1,
            retry_idx=0,
            region_id="shared_center",
            local_xyz_m=(0.7, 0.7, 0.2),
            world_xyz_m=(0.3, 0.4, 0.0),
            world_quat_xyzw=IDENTITY_QUAT,
            bucket=GoalOutcomeBucket.PASSED,
            ik_solution_count=4,
            feasible_ik_count=3,
        ),
    )

    return SampleTrace(
        sample_id="tabletop_divider_mesh__short__dev__0000",
        scene_id="tabletop_divider_mesh",
        tier="short",
        split="dev",
        sample_idx=0,
        obstacle_count=1,
        arm_region_sequences={
            "arm_0": ("shared_center", "left_private"),
            "arm_1": ("left_private", "shared_center"),
        },
        outcome=SampleOutcome.ACCEPTED,
        accepted_attempt=1,
        world_trials=(
            WorldTrial(
                attempt_idx=0,
                succeeded=False,
                rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
                obstacle_placement_retries=1,
                initial_q_retries=2,
                failed_arm_id="arm_0",
                failed_goal_idx=1,
                goal_trials=attempt_0_trials,
            ),
            WorldTrial(
                attempt_idx=1,
                succeeded=True,
                rejection_reason=None,
                obstacle_placement_retries=0,
                initial_q_retries=1,
                goal_trials=attempt_1_trials,
            ),
        ),
    )


def test_walkthrough_5_bucket_conservation_and_accepted_attempt_isolation() -> None:
    recipe = _walkthrough_recipe()
    trace = _walkthrough_trace()
    report = make_report(score(trace, recipe), recipes={recipe.scene_id: recipe})

    # Top-level counts
    assert report.total_samples == 1
    assert report.accepted_samples == 1
    assert report.exhausted_samples == 0

    # Group 1: world_acceptance
    assert len(report.world_acceptance) == 1
    wa = report.world_acceptance[0]
    assert (wa.scene_id, wa.tier, wa.obstacle_count) == ("tabletop_divider_mesh", "short", 1)
    assert wa.total_samples == 1
    assert wa.accepted_samples == 1
    assert wa.exhausted_samples == 0
    assert wa.total_world_attempts == 2
    assert wa.world_acceptance_rate == pytest.approx(0.5)
    assert wa.sample_discard_rate == pytest.approx(0.0)
    assert wa.obstacle_placement_retries.p50 is not None
    assert wa.initial_q_retries.p50 is not None
    assert wa.goal_retries.p50 is not None

    # Group 2: 5-bucket conservation across all 10 GoalTrials
    total_proposals = sum(s.total_proposals for s in report.arm_region_stats)
    total_admitted = sum(s.admitted_goals for s in report.arm_region_stats)
    assert total_proposals == 10
    assert total_admitted == 4  # Attempt 0's local PASSED is excluded!

    totals_by_bucket = {bucket: 0 for bucket in GoalOutcomeBucket}
    for stat in report.arm_region_stats:
        assert sum(stat.bucket_counts.values()) == stat.total_proposals
        assert sum(stat.bucket_rates.values()) == pytest.approx(1.0)
        for bucket, count in stat.bucket_counts.items():
            totals_by_bucket[bucket] += count

    assert totals_by_bucket == {
        GoalOutcomeBucket.PASSED: 5,
        GoalOutcomeBucket.STATIC_ENV_COLLISION: 2,
        GoalOutcomeBucket.IK_NO_SOLUTION: 1,
        GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION: 1,
        GoalOutcomeBucket.SELF_COLLISION: 1,
    }

    # Verify Attempt 0's local PASSED outlier (local x=0.9, bin 4) did NOT enter arm_0/shared_center
    stats_by_key = {(s.arm_id, s.region_id): s for s in report.arm_region_stats}
    arm0_shared = stats_by_key[("arm_0", "shared_center")]
    assert arm0_shared.total_proposals == 3  # Attempt 0 (2) + Attempt 1 (1)
    assert arm0_shared.admitted_goals == 1  # Attempt 1 only
    assert arm0_shared.top_colliding_objects == (("divider", 1),)
    assert arm0_shared.x_stats.histogram_5bin == (1, 0, 0, 0, 0)
    assert arm0_shared.z_stats.spread_ratio is None  # zero-thickness Z axis and n < 2

    arm0_left = stats_by_key[("arm_0", "left_private")]
    assert arm0_left.top_colliding_objects == (("obs_0", 1),)

    # Group 3: region_tvd (both arms observed 50/50 matching theoretical 50/50 -> TVD == 0)
    tvd_by_arm = {t.arm_id: t for t in report.region_tvd}
    assert set(tvd_by_arm.keys()) == {"arm_0", "arm_1"}
    for arm_id in ("arm_0", "arm_1"):
        tvd_stat = tvd_by_arm[arm_id]
        assert tvd_stat.admitted_goals == 2
        assert tvd_stat.observed_proportions["shared_center"] == pytest.approx(0.5)
        assert tvd_stat.observed_proportions["left_private"] == pytest.approx(0.5)
        assert tvd_stat.theoretical_proportions["shared_center"] == pytest.approx(0.5)
        assert tvd_stat.theoretical_proportions["left_private"] == pytest.approx(0.5)
        assert tvd_stat.tvd == pytest.approx(0.0)

    # Group 4: step distances (Attempt 1 has 2 cross-region steps: 0.3 m and 0.5 m; 0 same-region)
    assert report.same_region_step_m.count == 0
    assert report.same_region_step_m.min_m is None
    assert report.same_region_step_m.p50_m is None
    assert report.cross_region_step_m.count == 2
    assert report.cross_region_step_m.min_m == pytest.approx(0.3)
    assert report.cross_region_step_m.p50_m == pytest.approx(0.4)


def test_merge_associativity_purity_and_empty_accumulator() -> None:
    # Empty merge produces valid empty report
    empty_report = make_report(merge([]), recipes={})
    assert empty_report.total_samples == 0
    assert empty_report.accepted_samples == 0
    assert empty_report.exhausted_samples == 0
    assert empty_report.world_acceptance == ()
    assert empty_report.arm_region_stats == ()
    assert empty_report.region_tvd == ()
    assert empty_report.same_region_step_m.count == 0
    assert empty_report.same_region_step_m.min_m is None
    assert empty_report.cross_region_step_m.count == 0
    assert empty_report.cross_region_step_m.p90_m is None

    recipe = _walkthrough_recipe()
    t0 = _walkthrough_trace()
    # Second accepted sample
    t1 = SampleTrace(
        sample_id="tabletop_divider_mesh__short__dev__0001",
        scene_id="tabletop_divider_mesh",
        tier="short",
        split="dev",
        sample_idx=1,
        obstacle_count=1,
        arm_region_sequences={
            "arm_0": ("left_private", "shared_center"),
            "arm_1": ("shared_center", "shared_center"),
        },
        outcome=SampleOutcome.ACCEPTED,
        accepted_attempt=0,
        world_trials=(
            WorldTrial(
                attempt_idx=0,
                succeeded=True,
                goal_trials=(
                    GoalTrial(
                        attempt_idx=0,
                        arm_id="arm_0",
                        goal_idx=0,
                        retry_idx=0,
                        region_id="left_private",
                        local_xyz_m=(0.1, 0.2, 0.3),
                        world_xyz_m=(0.0, 0.0, 0.0),
                        world_quat_xyzw=IDENTITY_QUAT,
                        bucket=GoalOutcomeBucket.PASSED,
                        ik_solution_count=2,
                        feasible_ik_count=1,
                    ),
                    GoalTrial(
                        attempt_idx=0,
                        arm_id="arm_0",
                        goal_idx=1,
                        retry_idx=0,
                        region_id="shared_center",
                        local_xyz_m=(0.9, 0.8, 0.2),
                        world_xyz_m=(0.0, 0.2, 0.0),
                        world_quat_xyzw=IDENTITY_QUAT,
                        bucket=GoalOutcomeBucket.PASSED,
                        ik_solution_count=2,
                        feasible_ik_count=1,
                    ),
                    GoalTrial(
                        attempt_idx=0,
                        arm_id="arm_1",
                        goal_idx=0,
                        retry_idx=0,
                        region_id="shared_center",
                        local_xyz_m=(0.1, 0.1, 0.2),
                        world_xyz_m=(1.0, 0.0, 0.0),
                        world_quat_xyzw=IDENTITY_QUAT,
                        bucket=GoalOutcomeBucket.PASSED,
                        ik_solution_count=2,
                        feasible_ik_count=1,
                    ),
                    GoalTrial(
                        attempt_idx=0,
                        arm_id="arm_1",
                        goal_idx=1,
                        retry_idx=0,
                        region_id="shared_center",
                        local_xyz_m=(0.9, 0.9, 0.2),
                        world_xyz_m=(1.0, 0.6, 0.0),
                        world_quat_xyzw=IDENTITY_QUAT,
                        bucket=GoalOutcomeBucket.PASSED,
                        ik_solution_count=2,
                        feasible_ik_count=1,
                    ),
                ),
            ),
        ),
    )
    # Third exhausted sample
    t2 = SampleTrace(
        sample_id="tabletop_divider_mesh__short__dev__0002",
        scene_id="tabletop_divider_mesh",
        tier="short",
        split="dev",
        sample_idx=2,
        obstacle_count=1,
        arm_region_sequences={
            "arm_0": ("shared_center", "left_private"),
            "arm_1": ("shared_center", "left_private"),
        },
        outcome=SampleOutcome.EXHAUSTED,
        accepted_attempt=None,
        world_trials=(
            WorldTrial(
                attempt_idx=0,
                succeeded=False,
                rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
                failed_arm_id="arm_0",
                failed_goal_idx=0,
                goal_trials=(
                    GoalTrial(
                        attempt_idx=0,
                        arm_id="arm_0",
                        goal_idx=0,
                        retry_idx=0,
                        region_id="shared_center",
                        local_xyz_m=(0.5, 0.5, 0.2),
                        world_xyz_m=(0.5, 0.5, 0.2),
                        world_quat_xyzw=IDENTITY_QUAT,
                        bucket=GoalOutcomeBucket.IK_NO_SOLUTION,
                    ),
                ),
            ),
        ),
    )

    a0 = score(t0, recipe)
    a1 = score(t1, recipe)
    a2 = score(t2, recipe)
    a0_snapshot = copy.deepcopy(a0)

    r_flat = make_report(merge([a0, a1, a2]), recipes={recipe.scene_id: recipe})
    r_left = make_report(merge([merge([a0, a1]), a2]), recipes={recipe.scene_id: recipe})
    r_right = make_report(merge([a0, merge([a1, a2])]), recipes={recipe.scene_id: recipe})

    assert r_flat == r_left == r_right
    # Purity check: merge must not mutate input accumulators
    assert a0 == a0_snapshot
    # Exhausted trace counted in samples & world_acceptance, but not in admitted_goals
    assert r_flat.total_samples == 3
    assert r_flat.accepted_samples == 2
    assert r_flat.exhausted_samples == 1
    assert sum(s.admitted_goals for s in r_flat.arm_region_stats) == 8
    # Same-region step from t1 arm_1 (0.6 m) is captured separately from cross-region steps
    assert r_flat.same_region_step_m.count == 1
    assert r_flat.same_region_step_m.min_m == pytest.approx(0.6)
    assert r_flat.same_region_step_m.p50_m == pytest.approx(0.6)


def test_spread_ratio_histogram_tvd_and_step_quantiles() -> None:
    """Verify spread_ratio, 5-bin histogram, weighted TVD, and same/cross-region step quantiles."""
    recipe = Recipe.model_validate(
        {
            "recipe_version": "1.0",
            "scene_id": "dist_scene",
            "scene": "/abs/dist_scene/scene.yaml",
            "initial_q": {
                "by_robot": {"ur7e": {"nominal_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}
            },
            "regions": {
                "r_uniform": {
                    "parent": "world",
                    "box_min_m": [0.0, 0.0, 0.5],
                    "box_max_m": [1.0, 1.0, 0.5],  # Z is zero-thickness
                },
                "r_other": {
                    "parent": "world",
                    "box_min_m": [0.0, 0.0, 0.0],
                    "box_max_m": [1.0, 1.0, 1.0],
                },
            },
            "arm_tasks": {
                "arm_0": {
                    "mode": "pool_random",
                    "pool": [
                        {"region_id": "r_uniform", "weight": 3.0},
                        {"region_id": "r_other", "weight": 1.0},
                    ],
                },
            },
        }
    )

    # 100 admitted goals in r_uniform: X evenly spaced across [0.005, 0.995] (20 per bin),
    # Y tightly concentrated around 0.5 (low spread_ratio), Z constant 0.5 (L == 0 -> None).
    # All 100 goals are in r_uniform (p_obs = 1.0 vs p_ref = 0.75 -> TVD = 0.25).
    trials = []
    for i in range(100):
        x = (i + 0.5) / 100.0
        y = 0.5 + (0.01 if i % 2 == 0 else -0.01)
        trials.append(
            GoalTrial(
                attempt_idx=0,
                arm_id="arm_0",
                goal_idx=i,
                retry_idx=0,
                region_id="r_uniform",
                local_xyz_m=(x, y, 0.5),
                world_xyz_m=(float(i) * 0.1, 0.0, 0.5),  # consecutive step == 0.1 m
                world_quat_xyzw=IDENTITY_QUAT,
                bucket=GoalOutcomeBucket.PASSED,
                ik_solution_count=2,
                feasible_ik_count=1,
            )
        )

    trace = SampleTrace(
        sample_id="dist_scene__long__dev__0000",
        scene_id="dist_scene",
        tier="long",
        split="dev",
        sample_idx=0,
        obstacle_count=0,
        arm_region_sequences={"arm_0": tuple("r_uniform" for _ in range(100))},
        outcome=SampleOutcome.ACCEPTED,
        accepted_attempt=0,
        world_trials=(WorldTrial(attempt_idx=0, succeeded=True, goal_trials=tuple(trials)),),
    )

    report = make_report(score(trace, recipe), recipes={recipe.scene_id: recipe})
    stat = report.arm_region_stats[0]
    assert stat.admitted_goals == 100
    assert stat.x_stats.histogram_5bin == (20, 20, 20, 20, 20)
    assert stat.x_stats.spread_ratio is not None
    assert math.isclose(stat.x_stats.spread_ratio, 1.0, abs_tol=0.03)
    assert stat.y_stats.spread_ratio is not None
    assert stat.y_stats.spread_ratio < 0.1
    assert stat.z_stats.spread_ratio is None

    # TVD: p_obs = {r_uniform: 1.0, r_other: 0.0}, p_ref = {r_uniform: 0.75, r_other: 0.25}
    assert len(report.region_tvd) == 1
    tvd_stat = report.region_tvd[0]
    assert tvd_stat.theoretical_proportions["r_uniform"] == pytest.approx(0.75)
    assert tvd_stat.theoretical_proportions["r_other"] == pytest.approx(0.25)
    assert tvd_stat.tvd == pytest.approx(0.25)

    # Same-region steps: 99 steps all equal to 0.1 m
    assert report.same_region_step_m.count == 99
    assert report.same_region_step_m.min_m == pytest.approx(0.1)
    assert report.same_region_step_m.p10_m == pytest.approx(0.1)
    assert report.same_region_step_m.p50_m == pytest.approx(0.1)
    assert report.same_region_step_m.p90_m == pytest.approx(0.1)
    assert report.cross_region_step_m.count == 0


def test_score_and_make_report_error_conditions() -> None:
    recipe = _walkthrough_recipe()
    trace = _walkthrough_trace()

    # Mismatched scene_id in score -> ValueError
    other_data = recipe.model_dump()
    other_data["scene_id"] = "different_scene"
    other_recipe = Recipe.model_validate(other_data)
    with pytest.raises(ValueError):
        score(trace, other_recipe)

    # Unknown region_id in trace -> ValueError
    bad_trial = GoalTrial(
        attempt_idx=0,
        arm_id="arm_0",
        goal_idx=0,
        retry_idx=0,
        region_id="nonexistent_region",
        local_xyz_m=(0.0, 0.0, 0.0),
        world_xyz_m=(0.0, 0.0, 0.0),
        world_quat_xyzw=IDENTITY_QUAT,
        bucket=GoalOutcomeBucket.IK_NO_SOLUTION,
    )
    bad_trace = SampleTrace(
        sample_id="s0",
        scene_id=recipe.scene_id,
        tier="short",
        split="dev",
        sample_idx=0,
        obstacle_count=0,
        arm_region_sequences={"arm_0": ("nonexistent_region",)},
        outcome=SampleOutcome.EXHAUSTED,
        accepted_attempt=None,
        world_trials=(
            WorldTrial(
                attempt_idx=0,
                succeeded=False,
                rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
                failed_arm_id="arm_0",
                failed_goal_idx=0,
                goal_trials=(bad_trial,),
            ),
        ),
    )
    with pytest.raises(ValueError):
        score(bad_trace, recipe)

    # Missing scene_id in make_report recipes -> KeyError
    acc = score(trace, recipe)
    with pytest.raises(KeyError):
        make_report(acc, recipes={})
