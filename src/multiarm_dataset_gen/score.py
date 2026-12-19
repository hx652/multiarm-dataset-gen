"""Pure-function projection scoreboard (`score`, `merge`, `make_report`).

职责：
  作为全系统唯一统计投影点，将单样本不可变 ``SampleTrace`` 投影为可结合合并的
  ``ScoreAccumulator``，经 ``merge`` 汇总后由 ``make_report`` 生成 4 组高信噪比
  去偏体检指标（``AuditReport``）。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .config import AlternatingTaskSpec, ArmTaskSpec, PoolRandomTaskSpec, Recipe, RegionSpec
from .trace import GoalOutcomeBucket, SampleOutcome, SampleTrace


@dataclass(frozen=True, slots=True)
class RetryQuantiles:
    """P50 and P95 retry counts for one sampling stage (``None`` when sample count is 0)."""

    p50: float | None
    p95: float | None


@dataclass(frozen=True, slots=True)
class WorldAcceptanceStats:
    """Metric group 1: world acceptance, discard rate, and retry quantiles.

    Grouped by ``(scene_id, tier, obstacle_count)``.
    """

    scene_id: str
    tier: str
    obstacle_count: int
    total_samples: int
    accepted_samples: int
    exhausted_samples: int
    total_world_attempts: int
    world_acceptance_rate: float
    sample_discard_rate: float
    obstacle_placement_retries: RetryQuantiles
    initial_q_retries: RetryQuantiles
    goal_retries: RetryQuantiles


@dataclass(frozen=True, slots=True)
class AxisDistributionStats:
    """Spatial uniformity along one local axis of a ``RegionSpec``.

    ``spread_ratio`` 为 ``empirical_std / (L / sqrt(12))``；当区域在该轴长度 ``L == 0``
    （零厚平面/线段区域）或样本数不足 2 时为 ``None``。
    ``histogram_5bin`` 为将 ``[box_min, box_max]`` 等分 5 桶的入卷目标计数。
    """

    spread_ratio: float | None
    histogram_5bin: tuple[int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class ArmRegionStats:
    """Metric group 2: 5-bucket rejection rates and spatial spread per `(scene, arm, region)`.

    口径说明：
      - ``bucket_counts`` 与 ``bucket_rates`` 统计**全部** ``GoalTrial``（含作废尝试），
        严格满足 ``sum(bucket_counts.values()) == total_proposals``。
      - ``x_stats`` / ``y_stats`` / ``z_stats`` 与 ``admitted_goals`` **仅统计最终入卷**
        （``attempt_idx == accepted_attempt`` 且 ``bucket == PASSED``）的目标。
    """

    scene_id: str
    arm_id: str
    region_id: str
    total_proposals: int
    admitted_goals: int
    bucket_counts: dict[GoalOutcomeBucket, int]
    bucket_rates: dict[GoalOutcomeBucket, float]
    top_colliding_objects: tuple[tuple[str, int], ...]
    x_stats: AxisDistributionStats
    y_stats: AxisDistributionStats
    z_stats: AxisDistributionStats


@dataclass(frozen=True, slots=True)
class RegionTvdStats:
    """Metric group 3: observed vs theoretical region proportions and TVD.

    Grouped by ``(scene_id, tier, arm_id)``.
    """

    scene_id: str
    tier: str
    arm_id: str
    admitted_goals: int
    observed_proportions: dict[str, float]
    theoretical_proportions: dict[str, float]
    tvd: float


@dataclass(frozen=True, slots=True)
class StepDistanceStats:
    """Metric group 4: Euclidean step distance quantiles between consecutive admitted goals."""

    count: int
    min_m: float | None
    p10_m: float | None
    p50_m: float | None
    p90_m: float | None


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Complete high-SNR debiasing audit report serialized to `report.yaml`."""

    total_samples: int
    accepted_samples: int
    exhausted_samples: int
    world_acceptance: tuple[WorldAcceptanceStats, ...]
    arm_region_stats: tuple[ArmRegionStats, ...]
    region_tvd: tuple[RegionTvdStats, ...]
    same_region_step_m: StepDistanceStats
    cross_region_step_m: StepDistanceStats


@dataclass
class ScoreAccumulator:
    """Composable sufficient-statistics accumulator produced by ``score`` and combined by ``merge``.

    职责：
      在多进程/分批生成时作为轻量中间聚合态，保证 ``merge([score(t1), score(t2)])``
      与逐条顺序累加结果完全等价，避免重复持有全部原始 ``SampleTrace``。
    """

    total_samples: int = 0
    accepted_samples: int = 0
    exhausted_samples: int = 0
    traces_by_key: dict[str, list[SampleTrace]] = field(default_factory=dict)


def _group_key(trace: SampleTrace) -> str:
    return f"{trace.scene_id}\0{trace.tier}\0{trace.obstacle_count}"


def _retry_quantiles(values: list[int]) -> RetryQuantiles:
    if not values:
        return RetryQuantiles(p50=None, p95=None)
    p50, p95 = np.percentile(np.asarray(values, dtype=np.float64), [50.0, 95.0])
    return RetryQuantiles(p50=float(p50), p95=float(p95))


def _step_stats(values: list[float]) -> StepDistanceStats:
    if not values:
        return StepDistanceStats(count=0, min_m=None, p10_m=None, p50_m=None, p90_m=None)
    arr = np.asarray(values, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10.0, 50.0, 90.0])
    return StepDistanceStats(
        count=len(values),
        min_m=float(np.min(arr)),
        p10_m=float(p10),
        p50_m=float(p50),
        p90_m=float(p90),
    )


def _axis_distribution(
    values: list[float],
    lo: float,
    hi: float,
) -> AxisDistributionStats:
    length = hi - lo
    bins = [0, 0, 0, 0, 0]
    if length == 0.0:
        bins[0] = len(values)
        return AxisDistributionStats(
            spread_ratio=None,
            histogram_5bin=(bins[0], bins[1], bins[2], bins[3], bins[4]),
        )

    for val in values:
        idx = int(math.floor(((val - lo) / length) * 5.0))
        bins[max(0, min(4, idx))] += 1

    if len(values) < 2:
        spread_ratio: float | None = None
    else:
        empirical_std = float(np.std(np.asarray(values, dtype=np.float64), ddof=0))
        uniform_std = length / math.sqrt(12.0)
        spread_ratio = empirical_std / uniform_std

    return AxisDistributionStats(
        spread_ratio=spread_ratio,
        histogram_5bin=(bins[0], bins[1], bins[2], bins[3], bins[4]),
    )


def _theoretical_proportions(task: ArmTaskSpec) -> dict[str, float]:
    props: dict[str, float] = defaultdict(float)
    if isinstance(task, PoolRandomTaskSpec):
        total = sum(ref.weight for ref in task.pool)
        for ref in task.pool:
            props[ref.region_id] += ref.weight / total
    elif isinstance(task, AlternatingTaskSpec):
        total_a = sum(ref.weight for ref in task.pool_a)
        total_b = sum(ref.weight for ref in task.pool_b)
        for ref in task.pool_a:
            props[ref.region_id] += 0.5 * (ref.weight / total_a)
        for ref in task.pool_b:
            props[ref.region_id] += 0.5 * (ref.weight / total_b)
    return dict(props)


def score(trace: SampleTrace, recipe: Recipe) -> ScoreAccumulator:
    """Project a single ``SampleTrace`` into a ``ScoreAccumulator``.

    职责：
      无副作用纯函数。读取单条 ``SampleTrace`` 与对应 ``Recipe``，提取 4 组体检指标
      所需的全部充分统计量：
        - 主拒绝表覆盖 ``trace.world_trials`` 中的全部 ``GoalTrial``（按“一次目标提议”守恒）。
        - 空间展布、5 桶直方图、区域占比 TVD 与相邻步距严格过滤至
          ``trace.outcome == SampleOutcome.ACCEPTED`` 且 ``attempt_idx == trace.accepted_attempt``
          中的最终入卷目标。

    输入要求：
      - ``trace.scene_id == recipe.scene_id``。
      - ``trace`` 中引用的 ``arm_id`` 与 ``region_id`` 均存在于 ``recipe``。

    边界情况与失败方式：
      - ``trace.outcome == SampleOutcome.EXHAUSTED`` 时正常计入世界接受率/丢弃率与主拒绝表，
        不向入卷空间分布、TVD 或步距贡献样本。
      - ``scene_id`` 不匹配或包含 ``recipe`` 未知的 ``region_id`` 时抛出 ``ValueError``。
    """
    # Input validation
    if trace.scene_id != recipe.scene_id:
        raise ValueError(
            f"scene_id mismatch: trace={trace.scene_id!r}, recipe={recipe.scene_id!r}"
        )
    for arm_id, seq in trace.arm_region_sequences.items():
        if arm_id not in recipe.arm_tasks:
            raise ValueError(f"trace references unknown arm_id {arm_id!r}")
        for region_id in seq:
            if region_id not in recipe.regions:
                raise ValueError(f"trace references unknown region_id {region_id!r}")
    for wt in trace.world_trials:
        for gt in wt.goal_trials:
            if gt.arm_id not in recipe.arm_tasks:
                raise ValueError(f"GoalTrial references unknown arm_id {gt.arm_id!r}")
            if gt.region_id not in recipe.regions:
                raise ValueError(f"GoalTrial references unknown region_id {gt.region_id!r}")

    accepted = 1 if trace.outcome == SampleOutcome.ACCEPTED else 0
    exhausted = 1 - accepted
    return ScoreAccumulator(
        total_samples=1,
        accepted_samples=accepted,
        exhausted_samples=exhausted,
        traces_by_key={_group_key(trace): [trace]},
    )


def merge(accumulators: Sequence[ScoreAccumulator]) -> ScoreAccumulator:
    """Merge a sequence of ``ScoreAccumulator`` instances into a single combined accumulator.

    职责：
      纯函数，不修改任何输入对象；满足结合律（``merge([a, b, c])`` 与分批合并等价），
      可直接用于多进程 worker 结果汇总。

    边界情况与失败方式：
      - ``accumulators`` 为空时返回全零空 ``ScoreAccumulator``。
    """
    total_samples = 0
    accepted_samples = 0
    exhausted_samples = 0
    merged_traces: dict[str, list[SampleTrace]] = {}

    for acc in accumulators:
        total_samples += acc.total_samples
        accepted_samples += acc.accepted_samples
        exhausted_samples += acc.exhausted_samples
        for key, traces in acc.traces_by_key.items():
            if key not in merged_traces:
                merged_traces[key] = []
            merged_traces[key].extend(traces)

    return ScoreAccumulator(
        total_samples=total_samples,
        accepted_samples=accepted_samples,
        exhausted_samples=exhausted_samples,
        traces_by_key=merged_traces,
    )


def make_report(
    accumulator: ScoreAccumulator,
    *,
    recipes: Mapping[str, Recipe],
) -> AuditReport:
    """Finalize an ``AuditReport`` from a merged ``ScoreAccumulator``.

    职责：
      纯函数，计算全部 4 组去偏体检指标并按确定性键序排序输出：
        1. ``world_acceptance``：按 ``(scene_id, tier, obstacle_count)`` 升序。
        2. ``arm_region_stats``：按 ``(scene_id, arm_id, region_id)`` 升序，
           ``top_colliding_objects`` 按碰撞次数降序、物体 ID 升序。
        3. ``region_tvd``：按 ``(scene_id, tier, arm_id)`` 升序；理论参照占比按
           ``pool_random``（权重归一化）或 ``alternating``（``0.5 * pool_a + 0.5 * pool_b``）
           计算，``TVD = 0.5 * sum(|p_obs - p_ref|)``。
        4. ``same_region_step_m`` / ``cross_region_step_m``：相邻入卷目标世界系欧氏距离分位数。

    输入要求：
      - ``recipes`` 必须包含 ``accumulator`` 中出现过的全部 ``scene_id``。

    边界情况与失败方式：
      - 空 ``accumulator``（0 样本）返回全空元组与 ``None`` 分位数的合法 ``AuditReport``。
      - 缺少对应 ``scene_id`` 的 ``Recipe`` 时抛出 ``KeyError``。
    """
    all_traces = [trace for group in accumulator.traces_by_key.values() for trace in group]
    if not all_traces:
        return AuditReport(
            total_samples=0,
            accepted_samples=0,
            exhausted_samples=0,
            world_acceptance=(),
            arm_region_stats=(),
            region_tvd=(),
            same_region_step_m=_step_stats([]),
            cross_region_step_m=_step_stats([]),
        )

    world_groups: dict[tuple[str, str, int], list[SampleTrace]] = defaultdict(list)
    region_buckets: dict[tuple[str, str, str], Counter[GoalOutcomeBucket]] = defaultdict(Counter)
    region_colliding_objs: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    region_admitted_xyz: dict[tuple[str, str, str], list[tuple[float, float, float]]] = defaultdict(
        list
    )
    tvd_observed: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    same_steps: list[float] = []
    cross_steps: list[float] = []

    for trace in all_traces:
        # Ensure recipe exists for every seen scene_id (raises KeyError if missing).
        _ = recipes[trace.scene_id]
        world_groups[(trace.scene_id, trace.tier, trace.obstacle_count)].append(trace)

        accepted_wt = None
        for wt in trace.world_trials:
            if trace.outcome == SampleOutcome.ACCEPTED and wt.attempt_idx == trace.accepted_attempt:
                accepted_wt = wt
            for gt in wt.goal_trials:
                rkey = (trace.scene_id, gt.arm_id, gt.region_id)
                region_buckets[rkey][gt.bucket] += 1
                if (
                    gt.bucket == GoalOutcomeBucket.STATIC_ENV_COLLISION
                    and gt.colliding_object_id is not None
                ):
                    region_colliding_objs[rkey][gt.colliding_object_id] += 1

        if accepted_wt is not None:
            by_arm_passed: dict[str, list] = defaultdict(list)
            for gt in accepted_wt.goal_trials:
                if gt.bucket == GoalOutcomeBucket.PASSED:
                    rkey = (trace.scene_id, gt.arm_id, gt.region_id)
                    region_admitted_xyz[rkey].append(gt.local_xyz_m)
                    tvd_observed[(trace.scene_id, trace.tier, gt.arm_id)][gt.region_id] += 1
                    by_arm_passed[gt.arm_id].append(gt)
            for goals in by_arm_passed.values():
                goals.sort(key=lambda g: g.goal_idx)
                for prev_g, curr_g in zip(goals, goals[1:], strict=False):
                    dist = math.dist(prev_g.world_xyz_m, curr_g.world_xyz_m)
                    if prev_g.region_id == curr_g.region_id:
                        same_steps.append(dist)
                    else:
                        cross_steps.append(dist)

    # 1. world_acceptance
    world_acceptance_list: list[WorldAcceptanceStats] = []
    for scene_id, tier, obs_count in sorted(world_groups.keys()):
        traces = world_groups[(scene_id, tier, obs_count)]
        n_total = len(traces)
        n_accepted = sum(1 for t in traces if t.outcome == SampleOutcome.ACCEPTED)
        n_exhausted = n_total - n_accepted
        n_attempts = sum(len(t.world_trials) for t in traces)
        obs_retries = [wt.obstacle_placement_retries for t in traces for wt in t.world_trials]
        init_retries = [wt.initial_q_retries for t in traces for wt in t.world_trials]
        goal_retries = [
            sum(1 for gt in wt.goal_trials if gt.bucket != GoalOutcomeBucket.PASSED)
            for t in traces
            for wt in t.world_trials
        ]
        world_acceptance_list.append(
            WorldAcceptanceStats(
                scene_id=scene_id,
                tier=tier,
                obstacle_count=obs_count,
                total_samples=n_total,
                accepted_samples=n_accepted,
                exhausted_samples=n_exhausted,
                total_world_attempts=n_attempts,
                world_acceptance_rate=(n_accepted / n_attempts if n_attempts > 0 else 0.0),
                sample_discard_rate=(n_exhausted / n_total if n_total > 0 else 0.0),
                obstacle_placement_retries=_retry_quantiles(obs_retries),
                initial_q_retries=_retry_quantiles(init_retries),
                goal_retries=_retry_quantiles(goal_retries),
            )
        )

    # 2. arm_region_stats
    arm_region_list: list[ArmRegionStats] = []
    for scene_id, arm_id, region_id in sorted(region_buckets.keys()):
        rkey = (scene_id, arm_id, region_id)
        counts_raw = region_buckets[rkey]
        bucket_counts = {bucket: counts_raw.get(bucket, 0) for bucket in GoalOutcomeBucket}
        total_proposals = sum(bucket_counts.values())
        bucket_rates = {
            bucket: (count / total_proposals if total_proposals > 0 else 0.0)
            for bucket, count in bucket_counts.items()
        }
        top_objs = tuple(
            sorted(
                region_colliding_objs[rkey].items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )
        admitted_pts = region_admitted_xyz[rkey]
        region_spec: RegionSpec = recipes[scene_id].regions[region_id]
        xs = [pt[0] for pt in admitted_pts]
        ys = [pt[1] for pt in admitted_pts]
        zs = [pt[2] for pt in admitted_pts]
        arm_region_list.append(
            ArmRegionStats(
                scene_id=scene_id,
                arm_id=arm_id,
                region_id=region_id,
                total_proposals=total_proposals,
                admitted_goals=len(admitted_pts),
                bucket_counts=bucket_counts,
                bucket_rates=bucket_rates,
                top_colliding_objects=top_objs,
                x_stats=_axis_distribution(xs, region_spec.box_min_m[0], region_spec.box_max_m[0]),
                y_stats=_axis_distribution(ys, region_spec.box_min_m[1], region_spec.box_max_m[1]),
                z_stats=_axis_distribution(zs, region_spec.box_min_m[2], region_spec.box_max_m[2]),
            )
        )

    # 3. region_tvd
    tvd_list: list[RegionTvdStats] = []
    for scene_id, tier, arm_id in sorted(tvd_observed.keys()):
        obs_counter = tvd_observed[(scene_id, tier, arm_id)]
        admitted_total = sum(obs_counter.values())
        theo_props = _theoretical_proportions(recipes[scene_id].arm_tasks[arm_id])
        all_region_ids = sorted(set(theo_props.keys()) | set(obs_counter.keys()))
        obs_props = {
            rid: (obs_counter.get(rid, 0) / admitted_total if admitted_total > 0 else 0.0)
            for rid in all_region_ids
        }
        ref_props = {rid: theo_props.get(rid, 0.0) for rid in all_region_ids}
        tvd = 0.5 * sum(abs(obs_props[rid] - ref_props[rid]) for rid in all_region_ids)
        tvd_list.append(
            RegionTvdStats(
                scene_id=scene_id,
                tier=tier,
                arm_id=arm_id,
                admitted_goals=admitted_total,
                observed_proportions=obs_props,
                theoretical_proportions=ref_props,
                tvd=tvd,
            )
        )

    # 4. step distance quantiles
    total_samples = len(all_traces)
    accepted_samples = sum(1 for t in all_traces if t.outcome == SampleOutcome.ACCEPTED)
    exhausted_samples = total_samples - accepted_samples
    return AuditReport(
        total_samples=total_samples,
        accepted_samples=accepted_samples,
        exhausted_samples=exhausted_samples,
        world_acceptance=tuple(world_acceptance_list),
        arm_region_stats=tuple(arm_region_list),
        region_tvd=tuple(tvd_list),
        same_region_step_m=_step_stats(same_steps),
        cross_region_step_m=_step_stats(cross_steps),
    )
