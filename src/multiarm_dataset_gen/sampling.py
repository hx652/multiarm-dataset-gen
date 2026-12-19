"""Deterministic sha256 substream RNG, SamplePlan, and geometric/pose proposals.

职责：
  提供确定性子流派生（禁用 Python 内置 ``hash()``）、Sample 级锁死变量抽取
  （``draw_plan``）以及区域内 6D 局部目标位姿提议（``sample_region_pose``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import multiarm_world as mw
import numpy as np

from .config import Recipe, RegionSpec, RgbaColor


@dataclass(frozen=True, slots=True)
class SubstreamKey:
    """Stable identifier for deriving an isolated deterministic RNG substream.

    所有字段按固定规范序列化后经 SHA-256 哈希映射为 PCG64 种子，确保不同
    ``tier`` / ``split`` / ``sample_idx`` / ``attempt_idx`` / ``substream`` 之间
    严格统计隔离，且跨进程、跨平台完全可复现。
    """

    master_seed: int
    scene_id: str
    tier: str
    split: str
    sample_idx: int
    attempt_idx: int
    substream: str


@dataclass(frozen=True, slots=True)
class PlannedObstacle:
    """Sample-level locked obstacle specification (invariant across world retries).

    不变量：
      - ``shape == "box"`` 时 ``dimensions_m`` 为 3 元组 ``(size_x, size_y, size_z)``，均 > 0。
      - ``shape == "cylinder"`` 时 ``dimensions_m`` 为 2 元组 ``(radius, length)``，均 > 0。
    """

    obstacle_id: str
    template_name: str
    shape: Literal["box", "cylinder"]
    dimensions_m: tuple[float, ...]
    rgba: RgbaColor | None = None


@dataclass(frozen=True, slots=True)
class SamplePlan:
    """Sample-level locked structural variables preserved across all world attempts.

    职责：
      锁死障碍数量 ``k``、各障碍类型与尺寸、各臂 ``region_id`` 序列及 ``alternating``
      模式的起始相位，防止世界重试悄悄把多障碍、大物体或困难区域序列洗成简单题。
    """

    sample_id: str
    scene_id: str
    tier: str
    split: str
    sample_idx: int
    obstacles: tuple[PlannedObstacle, ...]
    arm_region_sequences: dict[str, tuple[str, ...]]
    alternating_start_phases: dict[str, int]


def make_rng(key: SubstreamKey) -> np.random.Generator:
    """Create a deterministic ``numpy.random.Generator`` from ``key`` via SHA-256.

    职责：
      使用 ``hashlib.sha256`` 对 ``key`` 的全部字段做确定性编码并初始化
      ``np.random.default_rng``，严禁使用受 ``PYTHONHASHSEED`` 影响的内置 ``hash()``。

    输入要求：
      - ``key.master_seed >= 0``、``key.sample_idx >= 0``、``key.attempt_idx >= 0``。
      - ``key.scene_id``、``key.tier``、``key.split``、``key.substream`` 均非空。

    边界情况与失败方式：
      - 相同 ``SubstreamKey`` 必然产生完全一致的随机字节流；任意单个字段变化均产生
        独立子流。
      - 负数索引或空字符串字段抛出 ``ValueError``。
    """
    raise NotImplementedError


def draw_plan(
    recipe: Recipe,
    *,
    master_seed: int,
    tier: str,
    split: str,
    sample_idx: int,
    num_goals: int,
) -> SamplePlan:
    """Draw and lock all Sample-level discrete and structural variables.

    职责：
      根据 ``recipe`` 与样本定位信息一次性抽取并锁死 Sample 级变量：
        1. 从 ``extra_obstacles.count_range`` 均匀闭区间抽取障碍数量 ``k``，再按模板
           ``weight`` 独立抽取 ``k`` 个障碍的模板类型与尺寸。
        2. 为 ``recipe.arm_tasks`` 中每条臂生成长度为 ``num_goals`` 的 ``region_id`` 序列：
           - ``pool_random``：按权重独立抽取；当 ``avoid_consecutive_same=True`` 时，
             相邻两站绝不重复（首站全池均匀，后续各站从除上一站外的等权池均匀抽取）。
           - ``alternating``：每臂独立 50/50 抽取起始相位 ``phase in {0, 1}``（0 从
             ``pool_a`` 起、1 从 ``pool_b`` 起），之后严格按 ``pool_a <-> pool_b`` 交替，
             每站按各自池内权重抽取。
        3. 仅使用 ``attempt_idx=0`` 的 ``"obstacles_plan"`` 与 ``"sequence"`` 子流，
           确保与后续世界/目标/IK 重试流严格隔离。

    输入要求：
      - ``recipe`` 为已通过校验的 ``Recipe`` 实例。
      - ``master_seed >= 0``、``sample_idx >= 0``、``num_goals >= 1``。
      - ``tier`` 与 ``split`` 为非空字符串。

    边界情况与失败方式：
      - ``extra_obstacles.count_range == (0, 0)`` 时 ``plan.obstacles == ()``。
      - ``num_goals == 1`` 且 ``avoid_consecutive_same=True`` 时正常抽取 1 站。
      - 非法参数（``num_goals < 1``、``sample_idx < 0``、``master_seed < 0`` 或空
        ``tier`` / ``split``）抛出 ``ValueError``。
    """
    raise NotImplementedError


def sample_region_pose(region: RegionSpec, rng: np.random.Generator) -> mw.Pose:
    """Sample one local 6D target pose inside ``region`` relative to ``region.parent``.

    职责：
      - 位置：在 ``[box_min_m, box_max_m]`` 各轴独立均匀采样；允许某轴
        ``box_min_m[i] == box_max_m[i]``（零厚平面/线段区域，该轴直接取定值）。
      - 姿态：从 ``region.nominal_rpy_deg`` 对应的基准姿态出发，固定在**工具自身
        ``+Z`` 轴坐标系**下叠加：
        1. 绕工具 ``+Z`` 轴均匀偏航 ``yaw ~ U(yaw_deg_range)``；
        2. 球冠均匀倾角 ``tilt = arccos(U(cos(tilt_max), 1))`` 与均匀方位角
           ``azimuth ~ U(0, 2*pi)``，确保朝下与朝侧面夹爪行为一致且无极点扎堆。
      - 返回单位四元数规范化的 ``mw.Pose``。

    输入要求：
      - ``region`` 为合法 ``RegionSpec``；``rng`` 为 ``np.random.Generator``。

    边界情况与失败方式：
      - ``tilt_max_deg == 0.0`` 时倾角严格为 0（仅施加偏航）。
      - ``yaw_deg_range[0] == yaw_deg_range[1]`` 时偏航取定值。
      - 返回的 ``Pose.quat_xyzw`` 范数满足 ``multiarm_world.QUATERNION_NORM_TOLERANCE``。
    """
    raise NotImplementedError
