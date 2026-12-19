"""Pure data trace records emitted during sampling (`WorldTrial`, `GoalTrial`, `SampleOutcome`).

本模块仅定义不可变纯数据记录类型，不包含任何物理查询或 I/O 逻辑。
统计口径共享规则：
  1. 主拒绝表按“一次目标提议（一条 GoalTrial）”严格守恒：每条 ``GoalTrial`` 归入
     且仅归入 ``GoalOutcomeBucket`` 5 桶之一，五桶计数之和等于总提议次数。
  2. 局部成功与最终入卷通过 ``SampleTrace.accepted_attempt`` 严格区分：
     - 作废尝试（``attempt_idx != accepted_attempt``）中 ``bucket == PASSED`` 的记录
       仍计入主拒绝表的 ``passed`` 桶（真实反映提议通过率），但**不计入**入卷空间分布、
       区域占比 TVD 与相邻步距统计。
     - 仅当 ``outcome == SampleOutcome.ACCEPTED`` 且 ``attempt_idx == accepted_attempt``
       时，该次尝试中每站唯一 ``PASSED`` 的目标才是最终入卷目标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

Vec3 = tuple[float, float, float]
QuatXyzw = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class PoseRecord:
    """JSON-friendly immutable rigid pose snapshot (world frame)."""

    xyz_m: Vec3
    quat_xyzw: QuatXyzw


@dataclass(frozen=True, slots=True)
class ObstacleRecord:
    """Sample-level locked extra obstacle specification recorded in diagnostic trace."""

    obstacle_id: str
    template_name: str
    shape: Literal["box", "cylinder"]
    dimensions_m: tuple[float, ...]
    rgba: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class PlacedObstacleRecord:
    """Concrete obstacle placement (world-frame pose) realized within one ``WorldTrial``."""

    obstacle_id: str
    shape: Literal["box", "cylinder"]
    dimensions_m: tuple[float, ...]
    pose: PoseRecord
    rgba: tuple[float, float, float, float] | None = None


class GoalOutcomeBucket(StrEnum):
    """Five mutually exclusive outcome buckets for a single goal pose proposal.

    归因规则（当某次提议存在多个 IK 解且全部碰撞时，对全部碰撞解执行多数派投票归因；
    平票时按以下优先级顺序取胜）：
      1. ``IK_NO_SOLUTION``：无任何运动学 IK 解收敛/存在。
      2. ``SELF_COLLISION``：IK 解存在，但静态校验命中同臂自碰。
      3. ``STATIC_ENV_COLLISION``：IK 解存在，但静态校验命中环境物体碰撞。
      4. ``NEIGHBOR_BASE_COLLISION``：IK 解存在，但静态校验命中邻臂固定底座碰撞。
      5. ``PASSED``：至少存在 1 个静态无碰 IK 解（中立单站准入通过）。
    """

    IK_NO_SOLUTION = "ik_no_solution"
    SELF_COLLISION = "self_collision"
    STATIC_ENV_COLLISION = "static_env_collision"
    NEIGHBOR_BASE_COLLISION = "neighbor_base_collision"
    PASSED = "passed"


class WorldRejectionReason(StrEnum):
    """Reason why a single world attempt did not produce an admitted ``Problem``."""

    FIXED_PENETRATION = "fixed_penetration"
    OBSTACLE_PLACEMENT_EXHAUSTED = "obstacle_placement_exhausted"
    INITIAL_Q_EXHAUSTED = "initial_q_exhausted"
    GOAL_BUDGET_EXHAUSTED = "goal_budget_exhausted"


class SampleOutcome(StrEnum):
    """Terminal outcome of generating a single sample across all world attempts."""

    ACCEPTED = "accepted"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True, slots=True)
class GoalTrial:
    """Immutable record of one single goal pose proposal during a world attempt.

    职责：
      记录单次目标提议的局部/世界位姿、5 桶分类结果及碰撞归因信息，供 ``score``
      统计与 ``view`` 诊断点云渲染消费。

    不变量：
      - ``ik_solution_count == 0`` 当且仅当 ``bucket == GoalOutcomeBucket.IK_NO_SOLUTION``。
      - ``feasible_ik_count > 0`` 当且仅当 ``bucket == GoalOutcomeBucket.PASSED``。
      - ``colliding_object_id`` 仅在 ``bucket == STATIC_ENV_COLLISION`` 时非空。
      - ``colliding_neighbor_arm_id`` 仅在 ``bucket == NEIGHBOR_BASE_COLLISION`` 时非空。
    """

    attempt_idx: int
    arm_id: str
    goal_idx: int
    retry_idx: int
    region_id: str
    local_xyz_m: Vec3
    world_xyz_m: Vec3
    world_quat_xyzw: QuatXyzw
    bucket: GoalOutcomeBucket
    colliding_object_id: str | None = None
    colliding_neighbor_arm_id: str | None = None
    ik_solution_count: int = 0
    feasible_ik_count: int = 0


@dataclass(frozen=True, slots=True)
class WorldTrial:
    """Immutable record of one world attempt (``attempt_idx = 0, 1, ...``).

    职责：
      记录单次世界尝试的成败原因、各阶段重试消耗、实际已产生的世界现场参数
      （未执行到对应阶段时为 ``None``），以及该次尝试中全部按时间顺序产生的
      ``goal_trials``。

    不变量：
      - ``succeeded is True`` 时 ``rejection_reason is None``；
        ``succeeded is False`` 时 ``rejection_reason is not None``。
      - ``failed_arm_id`` 与 ``failed_goal_idx`` 仅在
        ``rejection_reason == WorldRejectionReason.GOAL_BUDGET_EXHAUSTED`` 时非空。
      - 未执行的阶段其重试计数为 ``None``，统计分位数时自动排除：
        - ``obstacle_placement_retries`` 在 ``FIXED_PENETRATION`` 提前终止时为 ``None``。
        - ``initial_q_retries`` 在 ``FIXED_PENETRATION`` 或 ``OBSTACLE_PLACEMENT_EXHAUSTED``
          提前终止时为 ``None``。
    """

    attempt_idx: int
    succeeded: bool
    rejection_reason: WorldRejectionReason | None = None
    obstacle_placement_retries: int | None = None
    initial_q_retries: int | None = None
    failed_arm_id: str | None = None
    failed_goal_idx: int | None = None
    pose_overrides_objects: dict[str, PoseRecord] | None = None
    extra_obstacles: tuple[PlacedObstacleRecord, ...] | None = None
    initial_q: dict[str, tuple[float, ...]] | None = None
    goal_trials: tuple[GoalTrial, ...] = ()


@dataclass(frozen=True, slots=True)
class SampleTrace:
    """Complete immutable trace emitted for one sample at its transactional boundary.

    职责：
      作为 ``generate_one`` 的唯一诊断副产物与 ``score`` 的唯一统计输入，完整记录
      Sample 级锁死变量（障碍规格列表、各臂区域序列与 ``alternating`` 起始相位）、
      全部 ``world_trials`` 与最终入卷标识 ``accepted_attempt``。

    不变量：
      - ``outcome == SampleOutcome.ACCEPTED`` 当且仅当 ``accepted_attempt is not None``，
        且 ``world_trials[accepted_attempt].succeeded is True``。
      - ``outcome == SampleOutcome.EXHAUSTED`` 当且仅当 ``accepted_attempt is None``，
        且所有 ``world_trials`` 的 ``succeeded`` 均为 ``False``。
    """

    sample_id: str
    scene_id: str
    tier: str
    split: str
    sample_idx: int
    obstacle_count: int
    arm_region_sequences: dict[str, tuple[str, ...]]
    outcome: SampleOutcome
    accepted_attempt: int | None
    world_trials: tuple[WorldTrial, ...]
    obstacles: tuple[ObstacleRecord, ...] = ()
    alternating_start_phases: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiagnosticBundle:
    """Self-contained diagnostic trace file payload for ``view --mode diagnostic``.

    职责：
      在 ``traces`` 之外一并保存文件级 ``scene_paths`` 与 ``recipes`` 快照，
      使 ``view --mode diagnostic --layer sample_attempt`` 能完整还原任意
      ``(sample_id, attempt_idx)`` 现场而无需猜测外部路径。
    """

    format_version: str
    scene_paths: dict[str, str]
    recipes: dict[str, dict[str, object]]
    traces: tuple[SampleTrace, ...]
