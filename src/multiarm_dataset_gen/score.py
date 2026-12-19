"""Pure-function projection scoreboard (`score`, `merge`, `make_report`).

职责：
  作为全系统唯一统计投影点，将单样本不可变 ``SampleTrace`` 投影为可结合合并的
  ``ScoreAccumulator``，经 ``merge`` 汇总后由 ``make_report`` 生成 4 组高信噪比
  去偏体检指标（``AuditReport``）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .config import Recipe
from .trace import GoalOutcomeBucket, SampleTrace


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
    raise NotImplementedError


def merge(accumulators: Sequence[ScoreAccumulator]) -> ScoreAccumulator:
    """Merge a sequence of ``ScoreAccumulator`` instances into a single combined accumulator.

    职责：
      纯函数，不修改任何输入对象；满足结合律（``merge([a, b, c])`` 与分批合并等价），
      可直接用于多进程 worker 结果汇总。

    边界情况与失败方式：
      - ``accumulators`` 为空时返回全零空 ``ScoreAccumulator``。
    """
    raise NotImplementedError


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
    raise NotImplementedError
