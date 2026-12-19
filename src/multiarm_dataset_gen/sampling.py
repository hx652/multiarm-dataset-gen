"""Deterministic sha256 substream RNG, SamplePlan, and geometric/pose proposals.

职责：
  提供确定性子流派生（禁用 Python 内置 ``hash()``）、Sample 级锁死变量抽取
  （``draw_plan``）以及区域内 6D 局部目标位姿提议（``sample_region_pose``）。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

import multiarm_world as mw
import numpy as np

from .config import (
    AlternatingTaskSpec,
    BoxObstacleTemplate,
    PoolRandomTaskSpec,
    Recipe,
    RegionSpec,
    RgbaColor,
    WeightedRegionRef,
    _validate_identifier,
)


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


def _normalize_weights(weights: list[float]) -> np.ndarray:
    arr = np.asarray(weights, dtype=np.float64)
    scaled = arr / float(np.max(arr))
    return scaled / float(np.sum(scaled))


def _pick_weighted_region(
    pool: list[WeightedRegionRef],
    rng: np.random.Generator,
) -> str:
    if len(pool) == 1:
        return pool[0].region_id
    probs = _normalize_weights([ref.weight for ref in pool])
    idx = int(rng.choice(len(pool), p=probs))
    return pool[idx].region_id


def _quat_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if norm == 0.0 or not math.isfinite(norm):
        raise ValueError(f"Cannot normalize invalid quaternion: {q!r}")
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


def _quat_from_axis_angle(
    axis: tuple[float, float, float],
    angle_rad: float,
) -> tuple[float, float, float, float]:
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return (axis[0] * s, axis[1] * s, axis[2] * s, c)


def _quat_from_rpy(
    roll_rad: float, pitch_rad: float, yaw_rad: float
) -> tuple[float, float, float, float]:
    """Extrinsic XYZ / intrinsic ZYX roll-pitch-yaw to (x, y, z, w) quaternion."""
    qx = _quat_from_axis_angle((1.0, 0.0, 0.0), roll_rad)
    qy = _quat_from_axis_angle((0.0, 1.0, 0.0), pitch_rad)
    qz = _quat_from_axis_angle((0.0, 0.0, 1.0), yaw_rad)
    return _quat_normalize(_quat_mul(_quat_mul(qz, qy), qx))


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
    # Input validation
    if key.master_seed < 0:
        raise ValueError(f"master_seed must be >= 0, got {key.master_seed!r}")
    if key.sample_idx < 0:
        raise ValueError(f"sample_idx must be >= 0, got {key.sample_idx!r}")
    if key.attempt_idx < 0:
        raise ValueError(f"attempt_idx must be >= 0, got {key.attempt_idx!r}")
    for field_name, field_value in (
        ("scene_id", key.scene_id),
        ("tier", key.tier),
        ("split", key.split),
        ("substream", key.substream),
    ):
        if not field_value:
            raise ValueError(f"{field_name} must be non-empty")

    payload = json.dumps(
        [
            key.master_seed,
            key.scene_id,
            key.tier,
            key.split,
            key.sample_idx,
            key.attempt_idx,
            key.substream,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest, "big")
    return np.random.Generator(np.random.PCG64(seed))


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
    # Input validation
    if master_seed < 0:
        raise ValueError(f"master_seed must be >= 0, got {master_seed!r}")
    if sample_idx < 0:
        raise ValueError(f"sample_idx must be >= 0, got {sample_idx!r}")
    if num_goals < 1:
        raise ValueError(f"num_goals must be >= 1, got {num_goals!r}")
    if not tier:
        raise ValueError("tier must be non-empty")
    if not split:
        raise ValueError("split must be non-empty")

    _validate_identifier(recipe.scene_id, "scene_id")
    _validate_identifier(tier, "tier")
    _validate_identifier(split, "split")

    sample_id = f"{recipe.scene_id}__{tier}__{split}__{sample_idx:04d}"

    # 1. Sample-level locked obstacles (count, template, dimensions)
    obs_rng = make_rng(
        SubstreamKey(
            master_seed=master_seed,
            scene_id=recipe.scene_id,
            tier=tier,
            split=split,
            sample_idx=sample_idx,
            attempt_idx=0,
            substream="obstacles_plan",
        )
    )
    k_min, k_max = recipe.extra_obstacles.count_range
    obstacles_list: list[PlannedObstacle] = []
    if k_max > 0:
        templates = recipe.extra_obstacles.templates
        probs = _normalize_weights([tmpl.weight for tmpl in templates])
        k = int(obs_rng.integers(k_min, k_max + 1))
        for obs_idx in range(k):
            tmpl_idx = int(obs_rng.choice(len(templates), p=probs))
            tmpl = templates[tmpl_idx]
            if isinstance(tmpl, BoxObstacleTemplate):
                dims: tuple[float, ...] = (
                    float(obs_rng.uniform(*tmpl.size_x_range_m)),
                    float(obs_rng.uniform(*tmpl.size_y_range_m)),
                    float(obs_rng.uniform(*tmpl.size_z_range_m)),
                )
            else:
                dims = (
                    float(obs_rng.uniform(*tmpl.radius_range_m)),
                    float(obs_rng.uniform(*tmpl.length_range_m)),
                )
            obstacles_list.append(
                PlannedObstacle(
                    obstacle_id=f"obs_{obs_idx}",
                    template_name=tmpl.name,
                    shape=tmpl.shape,
                    dimensions_m=dims,
                    rgba=tmpl.rgba,
                )
            )

    # 2. Sample-level locked arm region sequences and alternating start phases
    seq_rng = make_rng(
        SubstreamKey(
            master_seed=master_seed,
            scene_id=recipe.scene_id,
            tier=tier,
            split=split,
            sample_idx=sample_idx,
            attempt_idx=0,
            substream="sequence",
        )
    )
    arm_region_sequences: dict[str, tuple[str, ...]] = {}
    alternating_start_phases: dict[str, int] = {}
    for arm_id in sorted(recipe.arm_tasks.keys()):
        task = recipe.arm_tasks[arm_id]
        seq: list[str] = []
        if isinstance(task, PoolRandomTaskSpec):
            if task.avoid_consecutive_same:
                pool = task.pool
                prev_idx = int(seq_rng.integers(0, len(pool)))
                seq.append(pool[prev_idx].region_id)
                for _ in range(1, num_goals):
                    offset = int(seq_rng.integers(0, len(pool) - 1))
                    next_idx = offset if offset < prev_idx else offset + 1
                    seq.append(pool[next_idx].region_id)
                    prev_idx = next_idx
            else:
                for _ in range(num_goals):
                    seq.append(_pick_weighted_region(task.pool, seq_rng))
        elif isinstance(task, AlternatingTaskSpec):
            phase = int(seq_rng.integers(0, 2))
            alternating_start_phases[arm_id] = phase
            for step in range(num_goals):
                pool = task.pool_a if (phase + step) % 2 == 0 else task.pool_b
                seq.append(_pick_weighted_region(pool, seq_rng))
        arm_region_sequences[arm_id] = tuple(seq)

    return SamplePlan(
        sample_id=sample_id,
        scene_id=recipe.scene_id,
        tier=tier,
        split=split,
        sample_idx=sample_idx,
        obstacles=tuple(obstacles_list),
        arm_region_sequences=arm_region_sequences,
        alternating_start_phases=alternating_start_phases,
    )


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
        复合公式：``q_final = normalize(q_nom * q_tilt * q_yaw)``。
      - 返回单位四元数规范化的 ``mw.Pose``。

    输入要求：
      - ``region`` 为合法 ``RegionSpec``；``rng`` 为 ``np.random.Generator``。

    边界情况与失败方式：
      - ``tilt_max_deg == 0.0`` 时倾角严格为 0（仅施加偏航）。
      - ``yaw_deg_range[0] == yaw_deg_range[1]`` 时偏航取定值。
      - 返回的 ``Pose.quat_xyzw`` 范数满足 ``multiarm_world.QUATERNION_NORM_TOLERANCE``。
    """
    xyz = [
        lo if lo == hi else float(rng.uniform(lo, hi))
        for lo, hi in zip(region.box_min_m, region.box_max_m, strict=True)
    ]

    roll_rad, pitch_rad, yaw_nom_rad = (math.radians(v) for v in region.nominal_rpy_deg)
    q_nom = _quat_from_rpy(roll_rad, pitch_rad, yaw_nom_rad)

    yaw_lo, yaw_hi = region.yaw_deg_range
    yaw_deg = yaw_lo if yaw_lo == yaw_hi else float(rng.uniform(yaw_lo, yaw_hi))
    q_yaw = _quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(yaw_deg))

    if region.tilt_max_deg == 0.0:
        q_tilt: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    else:
        cos_max = math.cos(math.radians(region.tilt_max_deg))
        cos_tilt = max(-1.0, min(1.0, float(rng.uniform(cos_max, 1.0))))
        tilt_rad = math.acos(cos_tilt)
        azimuth_rad = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt_axis = (-math.sin(azimuth_rad), math.cos(azimuth_rad), 0.0)
        q_tilt = _quat_from_axis_angle(tilt_axis, tilt_rad)

    q_final = _quat_normalize(_quat_mul(_quat_mul(q_nom, q_tilt), q_yaw))
    return mw.Pose(xyz=xyz, quat_xyzw=q_final)
