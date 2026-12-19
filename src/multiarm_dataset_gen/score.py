"""Pure-function projection scoreboard (`score`, `merge`, `make_report`).

职责：
  作为全系统唯一统计投影点，将单样本不可变 ``SampleTrace`` 投影为可结合合并的
  ``ScoreAccumulator``，经 ``merge`` 汇总后由 ``make_report`` 生成 4 组高信噪比
  去偏体检指标（``AuditReport``）。
"""

from __future__ import annotations

import math
from collections import defaultdict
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

    - ``spread_ratio`` 为 ``empirical_std / (L / sqrt(12))``（``empirical_std`` 固定
      ``ddof=0``）；当区域在该轴长度 ``L == 0``（零厚平面/线段区域）或样本数不足 2 时为
      ``None``。
    - ``histogram_5bin`` 为将 ``[box_min, box_max]`` 等分 5 桶（左闭右开 ``[a, b)``，
      最后一桶右闭）的入卷目标计数；当 ``L == 0`` 时为 ``None``。
    """

    spread_ratio: float | None
    histogram_5bin: tuple[int, int, int, int, int] | None


@dataclass(frozen=True, slots=True)
class ArmRegionStats:
    """Metric group 2: 5-bucket rejection rates and spatial spread per `(scene, arm, region)`.

    口径说明：
      - ``bucket_counts`` 与 ``bucket_rates`` 统计**全部** ``GoalTrial``（含作废尝试），
        严格满足 ``sum(bucket_counts.values()) == total_proposals``。
      - ``top_colliding_objects`` 最多保留前 5 个碰撞物体（按次数降序、物体 ID 升序）。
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

    Grouped by ``(scene_id, tier, arm_id)``. ``tvd`` is ``None`` when ``admitted_goals == 0``.
    """

    scene_id: str
    tier: str
    arm_id: str
    admitted_goals: int
    observed_proportions: dict[str, float]
    theoretical_proportions: dict[str, float]
    tvd: float | None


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


_TOP_COLLIDING_OBJECTS_LIMIT = 5


@dataclass
class _WorldGroupAcc:
    total_samples: int = 0
    accepted_samples: int = 0
    exhausted_samples: int = 0
    total_world_attempts: int = 0
    obstacle_placement_retries: list[int] = field(default_factory=list)
    initial_q_retries: list[int] = field(default_factory=list)
    goal_retries: list[int] = field(default_factory=list)


@dataclass
class _ArmRegionAcc:
    bucket_counts: dict[GoalOutcomeBucket, int] = field(default_factory=dict)
    colliding_objects: dict[str, int] = field(default_factory=dict)
    admitted_local_xyz: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class ScoreAccumulator:
    """Composable sufficient-statistics accumulator produced by ``score`` and combined by ``merge``.

    职责：
      在多进程/分批生成时作为轻量中间聚合态（不留存完整原始 ``SampleTrace``），
      保证 ``merge([score(t1), score(t2)])`` 无副作用、满足结合律，且与逐条顺序累加
      结果完全等价。
    """

    total_samples: int = 0
    accepted_samples: int = 0
    exhausted_samples: int = 0
    _world_groups: dict[tuple[str, str, int], _WorldGroupAcc] = field(
        default_factory=dict, repr=False
    )
    _arm_regions: dict[tuple[str, str, str], _ArmRegionAcc] = field(
        default_factory=dict, repr=False
    )
    _tvd_observed: dict[tuple[str, str, str], dict[str, int]] = field(
        default_factory=dict, repr=False
    )
    _same_region_steps_m: list[float] = field(default_factory=list, repr=False)
    _cross_region_steps_m: list[float] = field(default_factory=list, repr=False)


def _retry_quantiles(values: list[int]) -> RetryQuantiles:
    if not values:
        return RetryQuantiles(p50=None, p95=None)
    p50, p95 = np.percentile(
        np.asarray(values, dtype=np.float64), [50.0, 95.0], method="linear"
    )
    return RetryQuantiles(p50=float(p50), p95=float(p95))


def _step_stats(values: list[float]) -> StepDistanceStats:
    if not values:
        return StepDistanceStats(count=0, min_m=None, p10_m=None, p50_m=None, p90_m=None)
    arr = np.asarray(values, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10.0, 50.0, 90.0], method="linear")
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
    if length == 0.0:
        return AxisDistributionStats(spread_ratio=None, histogram_5bin=None)

    edges = np.linspace(lo, hi, 6, dtype=np.float64)
    bins = [0, 0, 0, 0, 0]
    if values:
        arr = np.asarray(values, dtype=np.float64)
        # Left-closed right-open [a, b), with final bin closed at box_max.
        bin_indices = np.searchsorted(edges[1:-1], arr, side="right")
        for idx in bin_indices:
            bins[int(idx)] += 1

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


def _normalized_weights(weights: list[float]) -> list[float]:
    max_w = max(weights)
    scaled = [w / max_w for w in weights]
    total = sum(scaled)
    return [s / total for s in scaled]


def _theoretical_proportions(task: ArmTaskSpec) -> dict[str, float]:
    props: dict[str, float] = defaultdict(float)
    if isinstance(task, PoolRandomTaskSpec):
        if task.avoid_consecutive_same:
            uniform_p = 1.0 / len(task.pool)
            for ref in task.pool:
                props[ref.region_id] = uniform_p
        else:
            for ref, prob in zip(
                task.pool, _normalized_weights([r.weight for r in task.pool]), strict=True
            ):
                props[ref.region_id] += prob
    elif isinstance(task, AlternatingTaskSpec):
        for ref, prob in zip(
            task.pool_a, _normalized_weights([r.weight for r in task.pool_a]), strict=True
        ):
            props[ref.region_id] += 0.5 * prob
        for ref, prob in zip(
            task.pool_b, _normalized_weights([r.weight for r in task.pool_b]), strict=True
        ):
            props[ref.region_id] += 0.5 * prob
    return dict(props)


def score(trace: SampleTrace, recipe: Recipe) -> ScoreAccumulator:
    """Project a single ``SampleTrace`` into a ``ScoreAccumulator``.

    职责：
      无副作用纯函数。读取单条 ``SampleTrace`` 与对应 ``Recipe``，提取 4 组体检指标
      所需的全部标量充分统计量（不留存原始 ``SampleTrace``）：
        - 主拒绝表覆盖 ``trace.world_trials`` 中的全部 ``GoalTrial``（按“一次目标提议”守恒）。
        - 空间展布、5 桶直方图、区域占比 TVD 与相邻步距严格过滤至
          ``trace.outcome == SampleOutcome.ACCEPTED`` 且 ``attempt_idx == trace.accepted_attempt``
          中的最终入卷目标。
        - 未执行到的阶段（重试计数为 ``None``）不计入重试分位数；``goal_retries`` 按每站
          统计失败提议次数（首次即成功记 ``0``）。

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

    is_accepted = trace.outcome == SampleOutcome.ACCEPTED
    wg = _WorldGroupAcc(
        total_samples=1,
        accepted_samples=1 if is_accepted else 0,
        exhausted_samples=0 if is_accepted else 1,
        total_world_attempts=len(trace.world_trials),
    )

    arm_regions: dict[tuple[str, str, str], _ArmRegionAcc] = {}
    tvd_obs: dict[tuple[str, str, str], dict[str, int]] = {}
    same_steps: list[float] = []
    cross_steps: list[float] = []

    def _get_region_acc(key: tuple[str, str, str]) -> _ArmRegionAcc:
        acc = arm_regions.get(key)
        if acc is None:
            acc = _ArmRegionAcc()
            arm_regions[key] = acc
        return acc

    accepted_wt = None
    for wt in trace.world_trials:
        if wt.obstacle_placement_retries is not None:
            wg.obstacle_placement_retries.append(wt.obstacle_placement_retries)
        if wt.initial_q_retries is not None:
            wg.initial_q_retries.append(wt.initial_q_retries)
        if is_accepted and wt.attempt_idx == trace.accepted_attempt:
            accepted_wt = wt

        # Count goal retries per attempted station (rejected GoalTrials in that station).
        station_rejections: dict[tuple[str, int], int] = {}
        for gt in wt.goal_trials:
            rkey = (trace.scene_id, gt.arm_id, gt.region_id)
            racc = _get_region_acc(rkey)
            racc.bucket_counts[gt.bucket] = racc.bucket_counts.get(gt.bucket, 0) + 1
            if (
                gt.bucket == GoalOutcomeBucket.STATIC_ENV_COLLISION
                and gt.colliding_object_id is not None
            ):
                racc.colliding_objects[gt.colliding_object_id] = (
                    racc.colliding_objects.get(gt.colliding_object_id, 0) + 1
                )
            skey = (gt.arm_id, gt.goal_idx)
            station_rejections.setdefault(skey, 0)
            if gt.bucket != GoalOutcomeBucket.PASSED:
                station_rejections[skey] += 1
        wg.goal_retries.extend(station_rejections.values())

    if accepted_wt is not None:
        by_arm_passed: dict[str, list] = defaultdict(list)
        for gt in accepted_wt.goal_trials:
            if gt.bucket == GoalOutcomeBucket.PASSED:
                rkey = (trace.scene_id, gt.arm_id, gt.region_id)
                _get_region_acc(rkey).admitted_local_xyz.append(gt.local_xyz_m)
                tkey = (trace.scene_id, trace.tier, gt.arm_id)
                tcounts = tvd_obs.setdefault(tkey, {})
                tcounts[gt.region_id] = tcounts.get(gt.region_id, 0) + 1
                by_arm_passed[gt.arm_id].append(gt)
        for goals in by_arm_passed.values():
            goals.sort(key=lambda g: g.goal_idx)
            for prev_g, curr_g in zip(goals, goals[1:], strict=False):
                dist = math.dist(prev_g.world_xyz_m, curr_g.world_xyz_m)
                if prev_g.region_id == curr_g.region_id:
                    same_steps.append(dist)
                else:
                    cross_steps.append(dist)

    wkey = (trace.scene_id, trace.tier, trace.obstacle_count)
    return ScoreAccumulator(
        total_samples=1,
        accepted_samples=1 if is_accepted else 0,
        exhausted_samples=0 if is_accepted else 1,
        _world_groups={wkey: wg},
        _arm_regions=arm_regions,
        _tvd_observed=tvd_obs,
        _same_region_steps_m=same_steps,
        _cross_region_steps_m=cross_steps,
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
    world_groups: dict[tuple[str, str, int], _WorldGroupAcc] = {}
    arm_regions: dict[tuple[str, str, str], _ArmRegionAcc] = {}
    tvd_observed: dict[tuple[str, str, str], dict[str, int]] = {}
    same_steps: list[float] = []
    cross_steps: list[float] = []

    for acc in accumulators:
        total_samples += acc.total_samples
        accepted_samples += acc.accepted_samples
        exhausted_samples += acc.exhausted_samples

        for wkey, wg in acc._world_groups.items():
            dst = world_groups.get(wkey)
            if dst is None:
                dst = _WorldGroupAcc()
                world_groups[wkey] = dst
            dst.total_samples += wg.total_samples
            dst.accepted_samples += wg.accepted_samples
            dst.exhausted_samples += wg.exhausted_samples
            dst.total_world_attempts += wg.total_world_attempts
            dst.obstacle_placement_retries.extend(wg.obstacle_placement_retries)
            dst.initial_q_retries.extend(wg.initial_q_retries)
            dst.goal_retries.extend(wg.goal_retries)

        for rkey, racc in acc._arm_regions.items():
            dst_r = arm_regions.get(rkey)
            if dst_r is None:
                dst_r = _ArmRegionAcc()
                arm_regions[rkey] = dst_r
            for bucket, count in racc.bucket_counts.items():
                dst_r.bucket_counts[bucket] = dst_r.bucket_counts.get(bucket, 0) + count
            for obj_id, count in racc.colliding_objects.items():
                dst_r.colliding_objects[obj_id] = dst_r.colliding_objects.get(obj_id, 0) + count
            dst_r.admitted_local_xyz.extend(racc.admitted_local_xyz)

        for tkey, counts in acc._tvd_observed.items():
            dst_t = tvd_observed.setdefault(tkey, {})
            for region_id, count in counts.items():
                dst_t[region_id] = dst_t.get(region_id, 0) + count

        same_steps.extend(acc._same_region_steps_m)
        cross_steps.extend(acc._cross_region_steps_m)

    return ScoreAccumulator(
        total_samples=total_samples,
        accepted_samples=accepted_samples,
        exhausted_samples=exhausted_samples,
        _world_groups=world_groups,
        _arm_regions=arm_regions,
        _tvd_observed=tvd_observed,
        _same_region_steps_m=same_steps,
        _cross_region_steps_m=cross_steps,
    )


def make_report(
    accumulator: ScoreAccumulator,
    *,
    recipes: Mapping[str, Recipe],
) -> AuditReport:
    """Finalize an ``AuditReport`` from a merged ``ScoreAccumulator``.

    职责：
      纯函数，计算全部 4 组去偏体检指标并按确定性键序排序输出：
        1. ``world_acceptance``：按 ``(scene_id, tier, obstacle_count)`` 升序；
           分位数采用 ``linear`` 线性插值，未执行阶段已从分位数排除。
        2. ``arm_region_stats``：按 ``(scene_id, arm_id, region_id)`` 升序；
           ``top_colliding_objects`` 取前 5 个（按碰撞次数降序、物体 ID 升序）；
           ``empirical_std`` 固定 ``ddof=0``；5 桶直方图左闭右开且末桶右闭；
           零厚轴（``L == 0``）展布比与直方图均为 ``None``。
        3. ``region_tvd``：按 ``(scene_id, tier, arm_id)`` 升序；理论参照占比按
           ``pool_random``（权重归一化）或 ``alternating``（``0.5 * pool_a + 0.5 * pool_b``）
           计算，``TVD = 0.5 * sum(|p_obs - p_ref|)``；入卷目标数为 0 时 ``tvd`` 为 ``None``。
        4. ``same_region_step_m`` / ``cross_region_step_m``：相邻入卷目标世界系欧氏距离
           ``linear`` 分位数。

    输入要求：
      - ``recipes`` 必须包含 ``accumulator`` 中出现过的全部 ``scene_id``。

    边界情况与失败方式：
      - 空 ``accumulator``（0 样本）返回全空元组与 ``None`` 分位数的合法 ``AuditReport``。
      - 缺少对应 ``scene_id`` 的 ``Recipe`` 时抛出 ``KeyError``。
    """
    if accumulator.total_samples == 0 and not accumulator._world_groups:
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

    # Validate recipes cover all seen scene_ids up front (raises KeyError if missing).
    seen_scenes = {scene_id for scene_id, _, _ in accumulator._world_groups.keys()} | {
        scene_id for scene_id, _, _ in accumulator._arm_regions.keys()
    }
    for scene_id in seen_scenes:
        _ = recipes[scene_id]

    # 1. world_acceptance
    world_acceptance_list: list[WorldAcceptanceStats] = []
    for scene_id, tier, obs_count in sorted(accumulator._world_groups.keys()):
        wg = accumulator._world_groups[(scene_id, tier, obs_count)]
        world_acceptance_list.append(
            WorldAcceptanceStats(
                scene_id=scene_id,
                tier=tier,
                obstacle_count=obs_count,
                total_samples=wg.total_samples,
                accepted_samples=wg.accepted_samples,
                exhausted_samples=wg.exhausted_samples,
                total_world_attempts=wg.total_world_attempts,
                world_acceptance_rate=(
                    wg.accepted_samples / wg.total_world_attempts
                    if wg.total_world_attempts > 0
                    else 0.0
                ),
                sample_discard_rate=(
                    wg.exhausted_samples / wg.total_samples if wg.total_samples > 0 else 0.0
                ),
                obstacle_placement_retries=_retry_quantiles(wg.obstacle_placement_retries),
                initial_q_retries=_retry_quantiles(wg.initial_q_retries),
                goal_retries=_retry_quantiles(wg.goal_retries),
            )
        )

    # 2. arm_region_stats
    arm_region_list: list[ArmRegionStats] = []
    for scene_id, arm_id, region_id in sorted(accumulator._arm_regions.keys()):
        racc = accumulator._arm_regions[(scene_id, arm_id, region_id)]
        bucket_counts = {bucket: racc.bucket_counts.get(bucket, 0) for bucket in GoalOutcomeBucket}
        total_proposals = sum(bucket_counts.values())
        bucket_rates = {
            bucket: (count / total_proposals if total_proposals > 0 else 0.0)
            for bucket, count in bucket_counts.items()
        }
        top_objs = tuple(
            sorted(racc.colliding_objects.items(), key=lambda kv: (-kv[1], kv[0]))[
                :_TOP_COLLIDING_OBJECTS_LIMIT
            ]
        )
        admitted_pts = racc.admitted_local_xyz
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

    # 3. region_tvd (include all seen (scene_id, tier, arm_id) groups even if 0 admitted goals)
    tvd_keys: set[tuple[str, str, str]] = set(accumulator._tvd_observed.keys())
    for scene_id, tier, _obs_count in accumulator._world_groups.keys():
        for arm_id in recipes[scene_id].arm_tasks.keys():
            tvd_keys.add((scene_id, tier, arm_id))

    tvd_list: list[RegionTvdStats] = []
    for scene_id, tier, arm_id in sorted(tvd_keys):
        obs_counts = accumulator._tvd_observed.get((scene_id, tier, arm_id), {})
        admitted_total = sum(obs_counts.values())
        theo_props = _theoretical_proportions(recipes[scene_id].arm_tasks[arm_id])
        all_region_ids = sorted(set(theo_props.keys()) | set(obs_counts.keys()))
        obs_props = {
            rid: (obs_counts.get(rid, 0) / admitted_total if admitted_total > 0 else 0.0)
            for rid in all_region_ids
        }
        ref_props = {rid: theo_props.get(rid, 0.0) for rid in all_region_ids}
        tvd: float | None = (
            None
            if admitted_total == 0
            else 0.5 * sum(abs(obs_props[rid] - ref_props[rid]) for rid in all_region_ids)
        )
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
    return AuditReport(
        total_samples=accumulator.total_samples,
        accepted_samples=accumulator.accepted_samples,
        exhausted_samples=accumulator.exhausted_samples,
        world_acceptance=tuple(world_acceptance_list),
        arm_region_stats=tuple(arm_region_list),
        region_tvd=tuple(tvd_list),
        same_region_step_m=_step_stats(accumulator._same_region_steps_m),
        cross_region_step_m=_step_stats(accumulator._cross_region_steps_m),
    )
