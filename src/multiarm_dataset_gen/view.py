"""Read-only Viser 3D inspector (recipe, diagnostic point-cloud, and sample views).

职责：
  提供纯只读 3D 观察器（基于 Viser），不包含任何编辑/写盘/后台任务状态机。
  支持三类视图：
    - ``RECIPE``：渲染底图场景、标称 ``initial_q`` 姿态、采样 ``regions`` 边界框与
      标称夹爪朝向坐标系，以及 ``extra_obstacles`` 刷怪区；
    - ``DIAGNOSTIC``：加载诊断 ``DiagnosticBundle`` JSON 渲染成功/失败点云，支持
      ``REGION_AGGREGATED``（按 region 局部坐标映射回标称底图聚合看分布）与
      ``SAMPLE_ATTEMPT``（按 ``(sample_id, attempt_idx)`` 还原真实碰撞现场）；
    - ``SAMPLE``：支持单份 ``problem.yaml``、``manifest.yaml`` 或含 ``manifest.yaml``
      的数据集目录，提供样本切换、``visual`` / ``collision`` 几何切换、逐站目标坐标系
      与现场 IK 姿态展示。

  本模块将无头数据准备（``prepare_recipe_view`` / ``prepare_diagnostic_view`` /
  ``prepare_sample_view`` / ``build_attempt_snapshot`` / ``load_sample_snapshot`` /
  ``solve_goal_ik``）与阻塞式 ``viser.ViserServer`` 启动彻底分离，便于无头单测与冒烟验证。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import multiarm_world as mw
import numpy as np

from .config import Recipe, RegionSpec, load_recipe
from .manifest import load_manifest_entries
from .output import load_diagnostic_trace
from .sampling import _quat_from_rpy
from .trace import (
    DiagnosticBundle,
    GoalOutcomeBucket,
    GoalTrial,
    PlacedObstacleRecord,
    SampleTrace,
    WorldTrial,
)

_EMPTY_POINTS = np.empty((0, 3), dtype=np.float32)
_EMPTY_POINTS.setflags(write=False)

_FAILED_BUCKET_ORDER: tuple[GoalOutcomeBucket, ...] = (
    GoalOutcomeBucket.IK_NO_SOLUTION,
    GoalOutcomeBucket.STATIC_ENV_COLLISION,
    GoalOutcomeBucket.SELF_COLLISION,
    GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION,
)

_BOX_EDGE_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


class ViewMode(StrEnum):
    """Inspection mode supported by the read-only Viser viewer."""

    RECIPE = "recipe"
    DIAGNOSTIC = "diagnostic"
    SAMPLE = "sample"


class DiagnosticLayer(StrEnum):
    """Sub-view layer when ``ViewMode.DIAGNOSTIC`` is active."""

    REGION_AGGREGATED = "region_aggregated"
    SAMPLE_ATTEMPT = "sample_attempt"


@dataclass(frozen=True, slots=True)
class ViewConfig:
    """Configuration for launching the read-only Viser 3D inspector."""

    mode: ViewMode
    target: Path
    host: str = "127.0.0.1"
    port: int = 8080
    diagnostic_layer: DiagnosticLayer = DiagnosticLayer.REGION_AGGREGATED


# ---------------------------------------------------------------------------
# Headless view-data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegionBoxView:
    """World-mapped geometry for a recipe sampling region."""

    region_id: str
    parent: str
    parent_pose: mw.Pose
    center_world_pose: mw.Pose
    box_size_m: tuple[float, float, float]
    edges_world: np.ndarray  # shape (12, 2, 3), float32
    nominal_tcp_pose_world: mw.Pose


@dataclass(frozen=True, slots=True)
class ObstacleZoneView:
    """World-mapped placement zone for ``extra_obstacles.placement``."""

    parent: str
    parent_pose: mw.Pose
    surface_center_pose: mw.Pose
    size_xy_m: tuple[float, float]
    edges_world: np.ndarray  # shape (12, 2, 3), float32


@dataclass(frozen=True, slots=True)
class RecipeViewData:
    """Headless scene data prepared for ``ViewMode.RECIPE``."""

    recipe_path: Path
    recipe: Recipe
    world: mw.WorldModel
    nominal_q_all: np.ndarray
    nominal_q_by_arm: dict[str, np.ndarray]
    regions: tuple[RegionBoxView, ...]
    obstacle_zone: ObstacleZoneView | None


@dataclass(frozen=True, slots=True)
class RegionCloudView:
    """Aggregated local-frame-mapped point cloud for one ``(scene_id, arm_id, region_id)``.

    职责：
      以 ``points_by_bucket`` 作为单一数据源保存 5 类 ``GoalOutcomeBucket`` 点云。
      ``passed_points_world`` 与 ``failed_points_world`` 为只读派生属性，便于兼容既有无头调用方。
    """

    scene_id: str
    arm_id: str
    region_id: str
    points_by_bucket: dict[GoalOutcomeBucket, np.ndarray]  # each shape (N, 3), float32
    bucket_counts: dict[str, int]
    top_colliding_objects: tuple[tuple[str, int], ...]

    @property
    def passed_points_world(self) -> np.ndarray:
        """Return world-frame points belonging to ``GoalOutcomeBucket.PASSED``."""
        return self.points_by_bucket.get(GoalOutcomeBucket.PASSED, _EMPTY_POINTS)

    @property
    def failed_points_world(self) -> np.ndarray:
        """Return concatenated world-frame points for all non-passed buckets."""
        return _concat_failed_buckets(self.points_by_bucket)


@dataclass(frozen=True, slots=True)
class DiagnosticViewData:
    """Headless bundle and aggregated clouds prepared for ``ViewMode.DIAGNOSTIC``."""

    trace_path: Path
    bundle: DiagnosticBundle
    samples_by_id: dict[str, SampleTrace]
    scene_models_by_scene: dict[str, mw.SceneModel]
    nominal_worlds: dict[str, mw.WorldModel]
    nominal_q_by_scene: dict[str, np.ndarray]
    recipes_by_scene: dict[str, Recipe]
    region_clouds: tuple[RegionCloudView, ...]


@dataclass(frozen=True, slots=True)
class AttemptSnapshot:
    """Restored physical world snapshot for one ``(sample_id, attempt_idx)``.

    职责：
      以 ``points_by_bucket`` 作为单一数据源保存该次尝试下 5 类 ``GoalOutcomeBucket`` 点云。
      ``passed_points_world`` 与 ``failed_points_world`` 为只读派生属性。
    """

    sample_id: str
    scene_id: str
    attempt_idx: int
    trial: WorldTrial
    world: mw.WorldModel
    q_all: np.ndarray
    points_by_bucket: dict[GoalOutcomeBucket, np.ndarray]  # each shape (N, 3), float32
    bucket_counts: dict[str, int]

    @property
    def passed_points_world(self) -> np.ndarray:
        """Return world-frame points belonging to ``GoalOutcomeBucket.PASSED``."""
        return self.points_by_bucket.get(GoalOutcomeBucket.PASSED, _EMPTY_POINTS)

    @property
    def failed_points_world(self) -> np.ndarray:
        """Return concatenated world-frame points for all non-passed buckets."""
        return _concat_failed_buckets(self.points_by_bucket)


@dataclass(frozen=True, slots=True)
class SampleEntryRef:
    """Reference to one problem file inside a dataset or single-problem view."""

    sample_id: str
    problem_path: Path
    scene_id: str = ""
    tier: str = ""
    split: str = ""


@dataclass(frozen=True, slots=True)
class SampleViewData:
    """Headless catalog prepared for ``ViewMode.SAMPLE``."""

    target_path: Path
    entries: tuple[SampleEntryRef, ...]


@dataclass(frozen=True, slots=True)
class SampleSnapshot:
    """Loaded ``Problem``, ``WorldModel``, and resolved goal poses for one sample."""

    entry: SampleEntryRef
    problem: mw.Problem
    world: mw.WorldModel
    initial_q_all: np.ndarray
    goal_poses_world: dict[str, tuple[mw.Pose, ...]]


# ---------------------------------------------------------------------------
# Pure geometry / pose / validation helpers
# ---------------------------------------------------------------------------


def _xyzw_to_wxyz(
    quat_xyzw: np.ndarray | tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2]))


def _pose_to_viser(
    pose: mw.Pose,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    pos = (float(pose.xyz[0]), float(pose.xyz[1]), float(pose.xyz[2]))
    return pos, _xyzw_to_wxyz(pose.quat_xyzw)


def _resolve_parent_pose(world: mw.WorldModel, parent_id: str) -> mw.Pose:
    if parent_id == "world":
        return mw.Pose()
    try:
        return world.object_pose(parent_id)
    except KeyError as exc:
        raise ValueError(
            f"Unknown parent object {parent_id!r} in scene {world.scene_id!r}"
        ) from exc


def _resolve_nominal_q(
    world: mw.WorldModel,
    recipe: Recipe,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    q_all = np.zeros(world.total_dof, dtype=np.float64)
    per_arm: dict[str, np.ndarray] = {}
    for arm_id in world.arm_ids:
        arm = world.arm(arm_id)
        by_arm = recipe.initial_q.by_arm.get(arm_id)
        by_robot = recipe.initial_q.by_robot.get(arm.robot_id)
        if by_arm is not None:
            nominal = by_arm.nominal_rad
        elif by_robot is not None and by_robot.nominal_rad is not None:
            nominal = by_robot.nominal_rad
        else:
            raise ValueError(
                f"No nominal initial_q specified for arm {arm_id!r} "
                f"(robot_id={arm.robot_id!r}) in scene {world.scene_id!r}"
            )
        if len(nominal) != arm.dof:
            raise ValueError(
                f"Nominal initial_q length ({len(nominal)}) does not match DOF "
                f"({arm.dof}) for arm {arm_id!r}"
            )
        q_arm = np.asarray(nominal, dtype=np.float64)
        q_all[arm.q_slice] = q_arm
        per_arm[arm_id] = q_arm
    return q_all, per_arm


def _make_box_edges_world(
    box_min: tuple[float, float, float],
    box_max: tuple[float, float, float],
    parent_pose: mw.Pose,
) -> np.ndarray:
    xs = (box_min[0], box_max[0])
    ys = (box_min[1], box_max[1])
    zs = (box_min[2], box_max[2])
    corners_world = [
        parent_pose.transform_point((x, y, z))
        for x in xs
        for y in ys
        for z in zs
    ]
    segments = np.empty((len(_BOX_EDGE_PAIRS), 2, 3), dtype=np.float32)
    for idx, (a, b) in enumerate(_BOX_EDGE_PAIRS):
        segments[idx, 0] = corners_world[a]
        segments[idx, 1] = corners_world[b]
    return segments


def _region_to_view(
    world: mw.WorldModel,
    region_id: str,
    spec: RegionSpec,
) -> RegionBoxView:
    parent_pose = _resolve_parent_pose(world, spec.parent)
    center_local = (
        0.5 * (spec.box_min_m[0] + spec.box_max_m[0]),
        0.5 * (spec.box_min_m[1] + spec.box_max_m[1]),
        0.5 * (spec.box_min_m[2] + spec.box_max_m[2]),
    )
    size = (
        spec.box_max_m[0] - spec.box_min_m[0],
        spec.box_max_m[1] - spec.box_min_m[1],
        spec.box_max_m[2] - spec.box_min_m[2],
    )
    nominal_quat = _quat_from_rpy(
        math.radians(spec.nominal_rpy_deg[0]),
        math.radians(spec.nominal_rpy_deg[1]),
        math.radians(spec.nominal_rpy_deg[2]),
    )
    center_world_pose = parent_pose @ mw.Pose(center_local)
    nominal_tcp_pose_world = parent_pose @ mw.Pose(center_local, nominal_quat)
    edges_world = _make_box_edges_world(spec.box_min_m, spec.box_max_m, parent_pose)
    return RegionBoxView(
        region_id=region_id,
        parent=spec.parent,
        parent_pose=parent_pose,
        center_world_pose=center_world_pose,
        box_size_m=size,
        edges_world=edges_world,
        nominal_tcp_pose_world=nominal_tcp_pose_world,
    )


def _placed_obstacle_to_object_spec(record: PlacedObstacleRecord) -> mw.ObjectSpec:
    if record.shape == "box":
        geom: mw.ShapeGeometry = mw.Box(size=record.dimensions_m)
    else:
        radius, length = record.dimensions_m
        geom = mw.Cylinder(radius=radius, length=length)
    pose = mw.Pose(record.pose.xyz_m, record.pose.quat_xyzw)
    return mw.ObjectSpec(
        id=record.obstacle_id,
        pose=pose,
        shapes=[mw.ShapeSpec(geometry=geom, rgba=record.rgba)],
    )


def _rgba_to_rgb_opacity(
    rgba: tuple[float, float, float, float] | None,
    default_rgb: tuple[int, int, int],
) -> tuple[tuple[int, int, int], float | None]:
    if rgba is None:
        return default_rgb, None
    rgb = (
        int(max(0, min(255, round(rgba[0] * 255.0)))),
        int(max(0, min(255, round(rgba[1] * 255.0)))),
        int(max(0, min(255, round(rgba[2] * 255.0)))),
    )
    opacity = float(max(0.0, min(1.0, rgba[3])))
    return rgb, opacity if opacity < 0.999 else None


def _concat_failed_buckets(points_by_bucket: dict[GoalOutcomeBucket, np.ndarray]) -> np.ndarray:
    chunks = [
        arr
        for bucket in _FAILED_BUCKET_ORDER
        if (arr := points_by_bucket.get(bucket)) is not None and len(arr) > 0
    ]
    if not chunks:
        return _EMPTY_POINTS
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks, axis=0)


def _trials_to_bucket_points(
    trials: list[GoalTrial],
    points_world: list[np.ndarray],
) -> tuple[dict[GoalOutcomeBucket, np.ndarray], dict[str, int]]:
    grouped: dict[GoalOutcomeBucket, list[np.ndarray]] = {}
    counts = Counter(trial.bucket.value for trial in trials)
    for trial, pt in zip(trials, points_world, strict=True):
        grouped.setdefault(trial.bucket, []).append(pt)

    points_by_bucket: dict[GoalOutcomeBucket, np.ndarray] = {}
    for bucket in GoalOutcomeBucket:
        pts = grouped.get(bucket)
        if pts:
            points_by_bucket[bucket] = np.asarray(pts, dtype=np.float32)
        else:
            points_by_bucket[bucket] = _EMPTY_POINTS
    return points_by_bucket, dict(sorted(counts.items()))


# ---------------------------------------------------------------------------
# Public headless data-preparation functions
# ---------------------------------------------------------------------------


def prepare_recipe_view(target: Path) -> RecipeViewData:
    """Validate and prepare headless scene data for ``ViewMode.RECIPE``.

    职责：
      加载并校验 ``recipe.yaml`` 与其底图场景（启用 ``load_visual=True``），解析标称
      ``initial_q``、全部采样 ``regions`` 世界系包围盒与标称夹爪朝向，以及可选的
      ``extra_obstacles`` 放置区。

    边界情况与失败方式：
      - ``target`` 不存在抛出 ``FileNotFoundError``。
      - 配方无效、``parent`` 不存在或 ``initial_q`` 维度不匹配抛出 ``ValueError``。
    """
    resolved = Path(target).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Recipe file not found: {resolved}")
    recipe = load_recipe(resolved)
    scene_model = mw.SceneModel.load_file(recipe.scene, mw.LoadOptions(load_visual=True))
    world = scene_model.instantiate()
    nominal_q_all, nominal_q_by_arm = _resolve_nominal_q(world, recipe)

    regions = tuple(
        _region_to_view(world, region_id, spec)
        for region_id, spec in sorted(recipe.regions.items())
    )

    obstacle_zone: ObstacleZoneView | None = None
    placement = recipe.extra_obstacles.placement
    if placement is not None:
        parent_pose = _resolve_parent_pose(world, placement.parent)
        z = placement.surface_z_m
        box_min = (placement.x_range_m[0], placement.y_range_m[0], z)
        box_max = (placement.x_range_m[1], placement.y_range_m[1], z + 0.002)
        center = (
            0.5 * (placement.x_range_m[0] + placement.x_range_m[1]),
            0.5 * (placement.y_range_m[0] + placement.y_range_m[1]),
            z + 0.001,
        )
        size_xy = (
            placement.x_range_m[1] - placement.x_range_m[0],
            placement.y_range_m[1] - placement.y_range_m[0],
        )
        obstacle_zone = ObstacleZoneView(
            parent=placement.parent,
            parent_pose=parent_pose,
            surface_center_pose=parent_pose @ mw.Pose(center),
            size_xy_m=size_xy,
            edges_world=_make_box_edges_world(box_min, box_max, parent_pose),
        )

    return RecipeViewData(
        recipe_path=resolved,
        recipe=recipe,
        world=world,
        nominal_q_all=nominal_q_all,
        nominal_q_by_arm=nominal_q_by_arm,
        regions=regions,
        obstacle_zone=obstacle_zone,
    )


def prepare_diagnostic_view(target: Path) -> DiagnosticViewData:
    """Validate and prepare headless data for ``ViewMode.DIAGNOSTIC``.

    职责：
      加载 ``DiagnosticBundle`` JSON，严格校验并缓存所有关联场景的 ``SceneModel``、
      标称 ``WorldModel`` 与配方，将所有 ``GoalTrial`` 按 ``region`` 局部坐标映射到
      标称底图构建按 5 类 ``GoalOutcomeBucket`` 分桶的聚合点云与拒绝统计摘要。
      绝不静默回退到 ``gt.world_xyz_m``。

    边界情况与失败方式：
      - ``target`` 不存在，或 ``bundle.traces`` / ``bundle.scene_paths`` 引用的场景文件缺失时
        抛出 ``FileNotFoundError``。
      - JSON 非法、缺少必需字段、重复 ``sample_id`` 或 ``attempt_idx``、缺少对应 ``Recipe``、
        缺失 ``region`` / ``parent`` 映射或标称 ``initial_q`` 非法时抛出 ``ValueError``。
    """
    resolved = Path(target).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Diagnostic trace file not found: {resolved}")
    bundle = load_diagnostic_trace(resolved)

    scene_models_by_scene: dict[str, mw.SceneModel] = {}
    nominal_worlds: dict[str, mw.WorldModel] = {}
    nominal_q_by_scene: dict[str, np.ndarray] = {}
    recipes_by_scene: dict[str, Recipe] = {}

    for scene_id, raw_recipe in sorted(bundle.recipes.items()):
        recipes_by_scene[scene_id] = Recipe.model_validate(raw_recipe)

    # Validate that every scene referenced by traces has both a scene path and a recipe.
    referenced_scene_ids = sorted({trace.scene_id for trace in bundle.traces})
    for scene_id in referenced_scene_ids:
        if scene_id not in bundle.scene_paths:
            raise FileNotFoundError(
                f"No scene path recorded in diagnostic bundle for scene {scene_id!r}"
            )
        if scene_id not in recipes_by_scene:
            raise ValueError(
                f"Missing recipe in diagnostic bundle for scene {scene_id!r}"
            )

    all_scene_ids = sorted(set(bundle.scene_paths.keys()) | set(referenced_scene_ids))
    for scene_id in all_scene_ids:
        scene_path = Path(bundle.scene_paths[scene_id])
        if not scene_path.is_file():
            raise FileNotFoundError(
                f"Scene file not found for scene {scene_id!r}: {scene_path}"
            )
        recipe = recipes_by_scene.get(scene_id)
        if recipe is None:
            raise ValueError(
                f"Missing recipe in diagnostic bundle for scene {scene_id!r}"
            )
        scene_model = mw.SceneModel.load_file(scene_path, mw.LoadOptions(load_visual=True))
        world = scene_model.instantiate()
        q_all, _ = _resolve_nominal_q(world, recipe)
        scene_models_by_scene[scene_id] = scene_model
        nominal_worlds[scene_id] = world
        nominal_q_by_scene[scene_id] = q_all

    # Validate unique sample_id across traces and unique attempt_idx within each trace.
    samples_by_id: dict[str, SampleTrace] = {}
    for trace in bundle.traces:
        if trace.sample_id in samples_by_id:
            raise ValueError(
                f"Duplicate sample_id {trace.sample_id!r} in diagnostic trace"
            )
        seen_attempts: set[int] = set()
        for wt in trace.world_trials:
            if wt.attempt_idx in seen_attempts:
                raise ValueError(
                    f"Duplicate attempt_idx {wt.attempt_idx} for sample {trace.sample_id!r}"
                )
            seen_attempts.add(wt.attempt_idx)
        samples_by_id[trace.sample_id] = trace

    grouped_trials: dict[tuple[str, str, str], list[GoalTrial]] = {}
    grouped_points: dict[tuple[str, str, str], list[np.ndarray]] = {}
    grouped_obj_hits: dict[tuple[str, str, str], Counter[str]] = {}

    for trace in bundle.traces:
        world = nominal_worlds[trace.scene_id]
        recipe = recipes_by_scene[trace.scene_id]
        for wt in trace.world_trials:
            for gt in wt.goal_trials:
                if gt.region_id not in recipe.regions:
                    raise ValueError(
                        f"Unknown region_id {gt.region_id!r} for scene {trace.scene_id!r} "
                        f"in sample {trace.sample_id!r}"
                    )
                parent_id = recipe.regions[gt.region_id].parent
                parent_pose = _resolve_parent_pose(world, parent_id)
                pt_world = parent_pose.transform_point(gt.local_xyz_m)
                key = (trace.scene_id, gt.arm_id, gt.region_id)
                grouped_trials.setdefault(key, []).append(gt)
                grouped_points.setdefault(key, []).append(pt_world)
                if (
                    gt.bucket == GoalOutcomeBucket.STATIC_ENV_COLLISION
                    and gt.colliding_object_id is not None
                ):
                    grouped_obj_hits.setdefault(key, Counter())[gt.colliding_object_id] += 1

    region_clouds: list[RegionCloudView] = []
    for key in sorted(grouped_trials):
        scene_id, arm_id, region_id = key
        points_by_bucket, bucket_counts = _trials_to_bucket_points(
            grouped_trials[key], grouped_points[key]
        )
        obj_counter = grouped_obj_hits.get(key, Counter())
        top_objs = tuple(
            sorted(obj_counter.items(), key=lambda item: (-item[1], item[0]))[:5]
        )
        region_clouds.append(
            RegionCloudView(
                scene_id=scene_id,
                arm_id=arm_id,
                region_id=region_id,
                points_by_bucket=points_by_bucket,
                bucket_counts=bucket_counts,
                top_colliding_objects=top_objs,
            )
        )

    return DiagnosticViewData(
        trace_path=resolved,
        bundle=bundle,
        samples_by_id=samples_by_id,
        scene_models_by_scene=scene_models_by_scene,
        nominal_worlds=nominal_worlds,
        nominal_q_by_scene=nominal_q_by_scene,
        recipes_by_scene=recipes_by_scene,
        region_clouds=tuple(region_clouds),
    )


def build_attempt_snapshot(
    data: DiagnosticViewData,
    sample_id: str,
    attempt_idx: int,
) -> AttemptSnapshot:
    """Reconstruct the exact world snapshot for ``(sample_id, attempt_idx)``.

    职责：
      优先复用 ``data.scene_models_by_scene`` 中已缓存的 ``SceneModel``，按
      ``WorldTrial`` 记录的 ``pose_overrides_objects``、``extra_obstacles`` 与
      ``initial_q`` 还原该次尝试的真实世界与碰撞现场，供 ``SAMPLE_ATTEMPT`` 图层渲染。

    边界情况与失败方式：
      - 未知 ``sample_id`` 或 ``attempt_idx`` 抛出 ``KeyError`` / ``ValueError``。
      - 当 ``trial.initial_q`` 存在时，未知 ``arm_id``、DOF 长度不匹配或包含非有限值均抛出
        ``ValueError``；仅在 ``trial.initial_q`` 为 ``None`` 时回退到标称关节角。
      - 缓存缺失且对应场景文件不存在时抛出 ``FileNotFoundError``。
    """
    trace = data.samples_by_id.get(sample_id)
    if trace is None:
        raise KeyError(f"Unknown sample_id: {sample_id!r}")
    trial: WorldTrial | None = None
    for wt in trace.world_trials:
        if wt.attempt_idx == attempt_idx:
            trial = wt
            break
    if trial is None:
        raise ValueError(f"Attempt {attempt_idx} not found for sample {sample_id!r}")

    scene_model = data.scene_models_by_scene.get(trace.scene_id)
    if scene_model is None:
        scene_path_str = data.bundle.scene_paths.get(trace.scene_id)
        if scene_path_str is None:
            raise FileNotFoundError(
                f"No scene path recorded in diagnostic bundle for scene {trace.scene_id!r}"
            )
        scene_path = Path(scene_path_str)
        if not scene_path.is_file():
            raise FileNotFoundError(f"Scene file not found: {scene_path}")
        scene_model = mw.SceneModel.load_file(scene_path, mw.LoadOptions(load_visual=True))

    overrides = mw.PoseOverrides(
        objects={
            obj_id: mw.Pose(rec.xyz_m, rec.quat_xyzw)
            for obj_id, rec in (trial.pose_overrides_objects or {}).items()
        }
    )
    extra_specs = [
        _placed_obstacle_to_object_spec(obs) for obs in (trial.extra_obstacles or ())
    ]
    world = scene_model.instantiate(pose_overrides=overrides, extra_obstacles=extra_specs)

    q_all = data.nominal_q_by_scene.get(
        trace.scene_id, np.zeros(world.total_dof, dtype=np.float64)
    ).copy()
    if trial.initial_q is not None:
        for arm_id, q_vals in trial.initial_q.items():
            if arm_id not in world.arm_ids:
                raise ValueError(
                    f"Unknown arm_id {arm_id!r} in initial_q for sample {sample_id!r} "
                    f"attempt {attempt_idx}"
                )
            arm = world.arm(arm_id)
            q_arr = np.asarray(q_vals, dtype=np.float64)
            if q_arr.ndim != 1 or q_arr.shape[0] != arm.dof:
                raise ValueError(
                    f"initial_q length mismatch for arm {arm_id!r} in sample {sample_id!r} "
                    f"attempt {attempt_idx}: expected {arm.dof}, got {len(q_vals)}"
                )
            if not np.all(np.isfinite(q_arr)):
                raise ValueError(
                    f"Non-finite initial_q values for arm {arm_id!r} in sample {sample_id!r} "
                    f"attempt {attempt_idx}"
                )
            q_all[arm.q_slice] = q_arr

    goal_trials = list(trial.goal_trials)
    points_world = [np.asarray(gt.world_xyz_m, dtype=np.float64) for gt in goal_trials]
    points_by_bucket, bucket_counts = _trials_to_bucket_points(goal_trials, points_world)

    return AttemptSnapshot(
        sample_id=sample_id,
        scene_id=trace.scene_id,
        attempt_idx=attempt_idx,
        trial=trial,
        world=world,
        q_all=q_all,
        points_by_bucket=points_by_bucket,
        bucket_counts=bucket_counts,
    )


def prepare_sample_view(target: Path) -> SampleViewData:
    """Validate and index sample problem(s) for ``ViewMode.SAMPLE``.

    职责：
      支持三种输入形态：
        1. 数据集目录（含 ``manifest.yaml``）；
        2. ``manifest.yaml`` 文件；
        3. 单份 ``problem.yaml`` 文件。

    边界情况与失败方式：
      - 路径不存在抛出 ``FileNotFoundError``。
      - 清单格式非法、缺少 ``entries`` 或目标目录缺少 ``manifest.yaml`` 抛出 ``ValueError``。
    """
    resolved = Path(target).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Sample target not found: {resolved}")

    if resolved.is_dir():
        manifest_path = resolved / "manifest.yaml"
        if not manifest_path.is_file():
            raise ValueError(
                f"Dataset directory {resolved} does not contain manifest.yaml"
            )
        return _load_sample_view_from_manifest(manifest_path)

    if resolved.name == "manifest.yaml":
        return _load_sample_view_from_manifest(resolved)

    # Validate single problem file eagerly before launching server.
    problem = mw.load_problem(resolved)
    entry = SampleEntryRef(
        sample_id=problem.sample_id,
        problem_path=resolved,
        scene_id=Path(problem.scene).parent.name,
    )
    return SampleViewData(target_path=resolved, entries=(entry,))


def _load_sample_view_from_manifest(manifest_path: Path) -> SampleViewData:
    manifest_entries = load_manifest_entries(manifest_path)
    entries: list[SampleEntryRef] = []
    for item in manifest_entries:
        prob_path = item.problem_path.resolve()
        if not prob_path.is_file():
            raise FileNotFoundError(
                f"Problem file referenced by manifest not found: {prob_path}"
            )
        entries.append(
            SampleEntryRef(
                sample_id=item.sample_id,
                problem_path=prob_path,
                scene_id=item.scene_id,
                tier=item.tier,
                split=item.split,
            )
        )
    return SampleViewData(target_path=manifest_path, entries=tuple(entries))


def load_sample_snapshot(entry: SampleEntryRef) -> SampleSnapshot:
    """Load one ``Problem``, instantiate its ``WorldModel``, and resolve all goal poses.

    边界情况与失败方式：
      - 当 ``problem.sample_id`` 与索引项 ``entry.sample_id`` 不一致时抛出 ``ValueError``。
    """
    problem = mw.load_problem(entry.problem_path)
    if problem.sample_id != entry.sample_id:
        raise ValueError(
            f"Sample ID mismatch for {entry.problem_path}: "
            f"manifest expected {entry.sample_id!r}, problem has {problem.sample_id!r}"
        )
    world = mw.WorldModel.from_problem(problem, mw.LoadOptions(load_visual=True))
    initial_q_all = np.zeros(world.total_dof, dtype=np.float64)
    goal_poses_world: dict[str, tuple[mw.Pose, ...]] = {}
    for task in problem.arms:
        arm = world.arm(task.id)
        initial_q_all[arm.q_slice] = np.asarray(task.initial_q, dtype=np.float64)
        goal_poses_world[task.id] = tuple(
            world.resolve_goal_pose(goal) for goal in task.goals
        )
    return SampleSnapshot(
        entry=entry,
        problem=problem,
        world=world,
        initial_q_all=initial_q_all,
        goal_poses_world=goal_poses_world,
    )


def solve_goal_ik(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    arm_id: str,
    target_pose: mw.Pose,
    reference_q: np.ndarray,
    *,
    dls_seeds: int = 12,
    max_iterations: int = 200,
) -> tuple[np.ndarray | None, str]:
    """Solve IK for one arm goal using ``ik_analytic`` (if supported) or ``ik_dls_batch``.

    返回 ``(q_solution, status_summary)``：优先选择限位内且静态无碰、距 ``reference_q``
    最近的解；若仅存在碰撞解则返回碰撞解并标注 ``colliding``；若无解则返回 ``None``。
    """
    arm = world.arm(arm_id)
    candidates: list[np.ndarray] = []

    if arm.supports_analytic_ik:
        branches = query.ik_analytic(arm_id, target_pose, reference_q)
        for row in branches:
            if world.within_position_limits(arm_id, row):
                candidates.append(np.asarray(row, dtype=np.float64))
    else:
        rng = np.random.default_rng(0)
        seeds = [reference_q.copy()]
        lows = np.empty(arm.dof, dtype=np.float64)
        highs = np.empty(arm.dof, dtype=np.float64)
        for j, jinfo in enumerate(arm.effective_active_joints):
            if jinfo.position_limits is not None:
                lows[j], highs[j] = jinfo.position_limits
            else:
                lows[j], highs[j] = -math.pi, math.pi
        for _ in range(max(0, dls_seeds - 1)):
            seeds.append(rng.uniform(lows, highs))
        seeds_arr = np.asarray(seeds, dtype=np.float64)
        opts = mw.DlsIkOptions(max_iterations=max_iterations, enforce_joint_limits=True)
        res = query.ik_dls_batch(arm_id, target_pose, seeds_arr, opts)
        for i in range(len(seeds)):
            if bool(res.converged[i]) and world.within_position_limits(arm_id, res.q[i]):
                candidates.append(np.asarray(res.q[i], dtype=np.float64))

    if not candidates:
        return None, "No feasible IK solution"

    free: list[np.ndarray] = []
    colliding: list[np.ndarray] = []
    for q in candidates:
        if query.check_single_arm_collision(arm_id, q):
            colliding.append(q)
        else:
            free.append(q)

    def _dist(q: np.ndarray) -> float:
        return float(np.linalg.norm(q - reference_q))

    if free:
        best = min(free, key=_dist)
        return (
            best,
            f"IK solved · {len(free)}/{len(candidates)} candidates passed single-arm static "
            "checks (inter-arm collisions not checked)",
        )
    best = min(colliding, key=_dist)
    return (
        best,
        f"IK solved · 0/{len(candidates)} candidates passed single-arm static checks "
        "— colliding pose shown (inter-arm collisions not checked)",
    )


# ---------------------------------------------------------------------------
# Public blocking entrypoint
# ---------------------------------------------------------------------------


def serve_view(config: ViewConfig) -> None:
    """Start the blocking read-only Viser 3D inspector server for ``config``.

    职责与行为约定：
      - 严格只读：绝不修改 ``config.target`` 或其同目录下的任何配方/数据/trace 文件。
      - 根据 ``config.mode`` 加载对应输入并在 ``http://{config.host}:{config.port}``
        启动 Viser 服务，直到收到 ``KeyboardInterrupt`` 优雅退出。
      - ``ViewMode.DIAGNOSTIC`` 下默认以 ``config.diagnostic_layer`` 打开，并允许在
        UI 内切换 ``REGION_AGGREGATED`` 与 ``SAMPLE_ATTEMPT`` 两层视图。

    输入要求：
      - ``config.target`` 存在且与 ``config.mode`` 匹配（``recipe.yaml`` / 诊断
        ``DiagnosticBundle`` JSON / 成品 ``problem.yaml`` 或含 ``manifest.yaml`` 的数据集目录）。
      - ``1 <= config.port <= 65535``。

    边界情况与失败方式：
      - ``config.target`` 不存在时抛出 ``FileNotFoundError``。
      - 目标文件内容与 ``config.mode`` 不兼容或端口非法时抛出 ``ValueError``。
    """
    # Input validation before starting the blocking Viser server
    if not (1 <= config.port <= 65535):
        raise ValueError(f"port must be in [1, 65535], got {config.port!r}")
    if not config.target.exists():
        raise FileNotFoundError(f"View target not found: {config.target}")

    recipe_data: RecipeViewData | None = None
    diagnostic_data: DiagnosticViewData | None = None
    sample_data: SampleViewData | None = None

    if config.mode == ViewMode.RECIPE:
        recipe_data = prepare_recipe_view(config.target)
    elif config.mode == ViewMode.DIAGNOSTIC:
        diagnostic_data = prepare_diagnostic_view(config.target)
    elif config.mode == ViewMode.SAMPLE:
        sample_data = prepare_sample_view(config.target)
    else:
        raise ValueError(f"Unsupported ViewMode: {config.mode!r}")

    from ._view_viser import run_viser_server

    run_viser_server(
        config,
        recipe_data=recipe_data,
        diagnostic_data=diagnostic_data,
        sample_data=sample_data,
    )
