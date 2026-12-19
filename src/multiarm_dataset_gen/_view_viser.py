"""Internal Viser presentation layer and per-client session builders for ``view.py``.

职责：
  将所有 Viser 依赖、网格资源缓存、场景图渲染辅助函数与逐客户端隔离的会话挂载逻辑
  （``mount_recipe_session`` / ``mount_diagnostic_session`` / ``mount_sample_session``）
  集中在本内部模块中，使 ``view.py`` 保持纯无头数据准备与延迟导入边界。

行为约定：
  - 每个浏览器客户端通过 ``@server.on_client_connect`` 独立挂载，拥有专属状态对象、
    ``threading.Lock``、``client.gui``、``client.scene`` 与 ``client.camera``，
    并在 ``@server.on_client_disconnect`` 中从服务端会话表移除。
  - 所有 UI 回调采用单向数据流：先计算/加载候选快照，成功后再提交状态并更新 UI；
    失败时保留上一次有效状态、将控件同步回有效值并在专用错误区展示错误信息。
  - 所有程序化控件同步依赖 Viser 1.1.1 的 ``event.client is None`` 语义进行前置过滤，
    真实浏览器事件统一经 ``self._lock`` 串行化处理，避免丢事件、重入回调与锁死。
"""

from __future__ import annotations

import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import trimesh
from trimesh.visual import ColorVisuals, TextureVisuals

from .trace import GoalOutcomeBucket
from .view import (
    AttemptSnapshot,
    DiagnosticLayer,
    DiagnosticViewData,
    ObstacleZoneView,
    RecipeViewData,
    RegionBoxView,
    SampleSnapshot,
    SampleViewData,
    ViewConfig,
    _pose_to_viser,
    _region_to_view,
    _rgba_to_rgb_opacity,
    build_attempt_snapshot,
    load_sample_snapshot,
    solve_goal_ik,
)

# Color palette (RGB uint8)
_REGION_RGB = (52, 152, 219)
_OBSTACLE_ZONE_RGB = (243, 156, 18)
_DEFAULT_OBJ_RGB = (160, 170, 180)
_DEFAULT_ARM_RGB = (115, 135, 160)

_DEFAULT_POINT_SIZE = 0.02

_BUCKET_STYLE: tuple[tuple[GoalOutcomeBucket, str, tuple[int, int, int]], ...] = (
    (GoalOutcomeBucket.PASSED, "green", (46, 204, 113)),
    (GoalOutcomeBucket.IK_NO_SOLUTION, "blue", (52, 152, 219)),
    (GoalOutcomeBucket.STATIC_ENV_COLLISION, "red", (231, 76, 60)),
    (GoalOutcomeBucket.SELF_COLLISION, "orange", (243, 156, 18)),
    (GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION, "purple", (155, 89, 182)),
)


# ---------------------------------------------------------------------------
# Mesh asset cache & deduplicated geometry warnings
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CachedRawMesh:
    vertices: np.ndarray  # read-only (V, 3) float64
    faces: np.ndarray  # read-only (F, 3) int64
    mesh: trimesh.Trimesh


class MeshAssetCache:
    """Thread-safe read-only raw mesh cache keyed by ``(resolved_path, scale_tuple)``.

    职责：
      跨客户端共享只读原始网格数据，避免切换姿态/尝试/样本时反复读盘与解析。
      返回给调用方的 ``vertices`` / ``faces`` 或 ``Trimesh`` 均为独立副本，
      防止不同实例着色时相互污染。对于缺失或无法解析的网格文件，每个路径仅发出
      一次 ``warnings.warn``，并记录供 UI 显示的不完整几何警告列表。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._meshes: dict[tuple[Path, tuple[float, float, float]], _CachedRawMesh] = {}
        self._capsules: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        self._warned_missing: set[Path] = set()
        self._missing_notes: dict[Path, str] = {}

    def record_missing(self, mesh_path: Path, reason: str) -> None:
        """Record a missing or unreadable mesh once and emit a deduplicated warning."""
        resolved = mesh_path.resolve(strict=False)
        with self._lock:
            if resolved in self._warned_missing:
                return
            self._warned_missing.add(resolved)
            note = f"{mesh_path.name}: {reason}"
            self._missing_notes[resolved] = note
        warnings.warn(
            f"Skipping mesh {mesh_path} ({reason}); geometry will be incomplete.",
            stacklevel=2,
        )

    def warning_for(self, mesh_path: Path) -> str | None:
        """Return the cached missing/unreadable note for ``mesh_path``, if any."""
        resolved = mesh_path.resolve(strict=False)
        with self._lock:
            return self._missing_notes.get(resolved)

    def warning_messages(self) -> tuple[str, ...]:
        """Return deduplicated human-readable messages for missing/skipped meshes."""
        with self._lock:
            return tuple(self._missing_notes.values())

    def get_capsule_vf(self, radius: float, length: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(vertices, faces)`` copies for a cached capsule mesh."""
        key = (round(float(radius), 6), round(float(length), 6))
        with self._lock:
            cached = self._capsules.get(key)
        if cached is None:
            mesh = trimesh.creation.capsule(height=length, radius=radius, count=(12, 16))
            verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32).copy()
            verts.setflags(write=False)
            faces.setflags(write=False)
            with self._lock:
                self._capsules.setdefault(key, (verts, faces))
                cached = self._capsules[key]
        return cached[0].copy(), cached[1].copy()

    def load_raw_mesh(
        self,
        mesh_path: Path,
        scale: np.ndarray,
    ) -> _CachedRawMesh | None:
        """Load and cache a raw mesh keyed by ``(resolved_path, scale_tuple)``."""
        if not mesh_path.is_file():
            self.record_missing(mesh_path, "file not found")
            return None

        resolved = mesh_path.resolve()
        scale_vec = np.asarray(scale, dtype=np.float64)
        scale_key = (float(scale_vec[0]), float(scale_vec[1]), float(scale_vec[2]))
        cache_key = (resolved, scale_key)
        with self._lock:
            cached = self._meshes.get(cache_key)
            already_failed = resolved in self._missing_notes
        if cached is not None:
            return cached
        if already_failed:
            return None

        try:
            loaded = trimesh.load(str(resolved), force="mesh")
        except ImportError as exc:
            self.record_missing(
                mesh_path,
                f"missing optional loader ({exc}); install e.g. pycollada for .dae",
            )
            return None
        except (OSError, ValueError) as exc:
            self.record_missing(mesh_path, str(exc))
            return None

        if isinstance(loaded, trimesh.Scene):
            geom_obj = loaded.to_geometry()
            if not isinstance(geom_obj, trimesh.Trimesh):
                self.record_missing(mesh_path, "scene did not yield a Trimesh")
                return None
            mesh = geom_obj
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded.copy()
        else:
            self.record_missing(mesh_path, f"unsupported mesh object {type(loaded).__name__}")
            return None

        if not np.allclose(scale_vec, 1.0):
            mesh.apply_scale(scale_vec)

        verts = np.asarray(mesh.vertices, dtype=np.float32).copy()
        faces = np.asarray(mesh.faces, dtype=np.int32).copy()
        verts.setflags(write=False)
        faces.setflags(write=False)
        entry = _CachedRawMesh(vertices=verts, faces=faces, mesh=mesh)
        with self._lock:
            self._meshes.setdefault(cache_key, entry)
            return self._meshes[cache_key]

    def get_simple_mesh_copy(
        self,
        mesh_path: Path,
        scale: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return writable ``(vertices, faces)`` copies suitable for ``add_mesh_simple``."""
        raw = self.load_raw_mesh(mesh_path, scale)
        if raw is None:
            return None
        return raw.vertices.copy(), raw.faces.copy()

    def get_colored_trimesh_copy(
        self,
        mesh_path: Path,
        scale: np.ndarray,
        rgba: tuple[float, float, float, float] | None,
    ) -> trimesh.Trimesh | None:
        """Return an isolated ``trimesh.Trimesh`` copy with optional uniform RGBA applied."""
        raw = self.load_raw_mesh(mesh_path, scale)
        if raw is None:
            return None
        mesh = raw.mesh.copy()
        if rgba is not None and not isinstance(mesh.visual, TextureVisuals):
            color_u8 = np.array(
                [int(max(0, min(255, round(c * 255.0)))) for c in rgba],
                dtype=np.uint8,
            )
            mesh.visual = ColorVisuals(
                mesh=mesh,
                face_colors=np.tile(color_u8, (len(mesh.faces), 1)),
            )
        return mesh


# ---------------------------------------------------------------------------
# Focused formatting & camera helpers
# ---------------------------------------------------------------------------


def _format_sample_label(index: int, sample_id: str, *, max_id_len: int = 22) -> str:
    """Format a dropdown label with index prefix and readable tail for long IDs."""
    if len(sample_id) <= max_id_len:
        return f"[{index:04d}] {sample_id}"
    return f"[{index:04d}] ...{sample_id[-12:]}"


def _format_bucket_markdown(
    counts: dict[str, int],
    top_objs: tuple[tuple[str, int], ...] = (),
) -> str:
    """Format 5-bucket color legend and proposal counts as Markdown."""
    total = sum(counts.values())
    if total == 0:
        return "_No goal proposals recorded._"
    lines = [f"**Proposals:** {total}", "", "---", "", "**Buckets (legend):**"]
    for bucket, color_name, _rgb in _BUCKET_STYLE:
        cnt = counts.get(bucket.value, 0)
        lines.append(f"- `{bucket.value}` ({color_name}): {cnt}")
    known_keys = {b.value for b, _, _ in _BUCKET_STYLE}
    for name, cnt in sorted(counts.items()):
        if name not in known_keys:
            lines.append(f"- `{name}`: {cnt}")
    if top_objs:
        lines.extend(["", "---", "", "**Top colliding objects:**"])
        for obj_id, cnt in top_objs:
            lines.append(f"- `{obj_id}`: {cnt}")
    return "\n".join(lines)


def _format_warning_banner(warnings_list: tuple[str, ...], geom_mode: str) -> str:
    """Format per-render missing-mesh warning banner for UI display."""
    if not warnings_list:
        return ""
    mode_hint = (
        " Collision geometry may be incomplete."
        if geom_mode == "collision"
        else " Visual geometry may be incomplete (check collision mode too)."
    )
    items = "\n".join(f"- `{msg}`" for msg in warnings_list[:6])
    extra = (
        f"\n- _...and {len(warnings_list) - 6} more_"
        if len(warnings_list) > 6
        else ""
    )
    return f"**Geometry warnings:**{mode_hint}\n\n{items}{extra}"


def _compute_recipe_camera(
    data: RecipeViewData,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute a sensible initial camera ``(position, look_at)`` from scene/region bounds."""
    points: list[np.ndarray] = []
    for reg in data.regions:
        points.append(np.asarray(reg.edges_world, dtype=np.float64).reshape(-1, 3))
    if data.obstacle_zone is not None:
        points.append(
            np.asarray(data.obstacle_zone.edges_world, dtype=np.float64).reshape(-1, 3)
        )
    if not points:
        try:
            poses = data.world.create_query().collision_poses(data.nominal_q_all)
            if poses:
                points.append(np.asarray([p.xyz for p in poses], dtype=np.float64))
        except Exception:
            pass

    if not points:
        return (1.8, -1.8, 1.5), (0.0, 0.0, 0.6)

    all_pts = np.concatenate(points, axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    center = 0.5 * (lo + hi)
    span = float(np.linalg.norm(hi - lo))
    dist = max(1.4, min(4.5, span * 1.45))
    pos = (
        float(center[0] + dist * 0.75),
        float(center[1] - dist * 0.75),
        float(center[2] + dist * 0.55),
    )
    look_at = (float(center[0]), float(center[1]), float(center[2]))
    return pos, look_at


def _apply_camera(
    client: Any,
    position: tuple[float, float, float],
    look_at: tuple[float, float, float],
) -> None:
    client.camera.position = position
    client.camera.look_at = look_at


def _guarded_event(event: Any) -> bool:
    """Return True if a GUI event is programmatic (``event.client is None``)."""
    return getattr(event, "client", None) is None


# ---------------------------------------------------------------------------
# Focused Viser scene-graph rendering helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PreparedGeometryItem:
    kind: str  # "box" | "sphere" | "cylinder" | "mesh_simple" | "mesh_trimesh"
    node_name: str
    position: tuple[float, float, float]
    wxyz: tuple[float, float, float, float]
    rgb: tuple[int, int, int] = _DEFAULT_OBJ_RGB
    opacity: float | None = None
    dimensions: tuple[float, float, float] | None = None
    radius: float | None = None
    height: float | None = None
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    mesh: trimesh.Trimesh | None = None


def _prepare_world_render(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    q_all: np.ndarray,
    geom_mode: str,
    asset_cache: MeshAssetCache,
    root_name: str = "/world",
) -> tuple[list[_PreparedGeometryItem], tuple[str, ...]]:
    """Resolve geometry descriptors, poses, and meshes before mutating the scene graph."""
    is_collision = geom_mode == "collision"
    if is_collision:
        descriptors = world.collision_geometries()
        poses = query.collision_poses(q_all)
    else:
        descriptors = world.visual_geometries()
        poses = query.visual_poses(q_all)

    items: list[_PreparedGeometryItem] = []
    render_warnings: dict[Path, str] = {}

    for idx, (desc, pose) in enumerate(zip(descriptors, poses, strict=True)):
        pos, wxyz = _pose_to_viser(pose)
        node_name = f"{root_name}/{idx}_{desc.name}"
        geom = desc.geometry
        default_rgb = (
            _DEFAULT_ARM_RGB
            if desc.owner_kind == mw.GeometryOwnerKind.ARM_LINK
            else _DEFAULT_OBJ_RGB
        )
        rgb, opacity = _rgba_to_rgb_opacity(desc.rgba, default_rgb)
        if is_collision and opacity is None:
            opacity = 0.55

        if isinstance(geom, mw.Box):
            dims = (float(geom.size[0]), float(geom.size[1]), float(geom.size[2]))
            items.append(
                _PreparedGeometryItem(
                    kind="box",
                    node_name=node_name,
                    position=pos,
                    wxyz=wxyz,
                    rgb=rgb,
                    opacity=opacity,
                    dimensions=dims,
                )
            )
        elif isinstance(geom, mw.Sphere):
            items.append(
                _PreparedGeometryItem(
                    kind="sphere",
                    node_name=node_name,
                    position=pos,
                    wxyz=wxyz,
                    rgb=rgb,
                    opacity=opacity,
                    radius=float(geom.radius),
                )
            )
        elif isinstance(geom, mw.Cylinder):
            items.append(
                _PreparedGeometryItem(
                    kind="cylinder",
                    node_name=node_name,
                    position=pos,
                    wxyz=wxyz,
                    rgb=rgb,
                    opacity=opacity,
                    radius=float(geom.radius),
                    height=float(geom.length),
                )
            )
        elif isinstance(geom, mw.Capsule):
            verts, faces = asset_cache.get_capsule_vf(float(geom.radius), float(geom.length))
            items.append(
                _PreparedGeometryItem(
                    kind="mesh_simple",
                    node_name=node_name,
                    position=pos,
                    wxyz=wxyz,
                    rgb=rgb,
                    opacity=opacity,
                    vertices=verts,
                    faces=faces,
                )
            )
        elif isinstance(geom, mw.Mesh):
            mesh_path = Path(geom.file)
            raw = asset_cache.load_raw_mesh(mesh_path, geom.scale)
            if raw is None:
                note = asset_cache.warning_for(mesh_path)
                if note is not None:
                    render_warnings[mesh_path.resolve(strict=False)] = note
                continue
            if is_collision or (
                desc.rgba is not None
                and opacity is not None
                and not isinstance(raw.mesh.visual, TextureVisuals)
            ):
                items.append(
                    _PreparedGeometryItem(
                        kind="mesh_simple",
                        node_name=node_name,
                        position=pos,
                        wxyz=wxyz,
                        rgb=rgb,
                        opacity=opacity,
                        vertices=raw.vertices.copy(),
                        faces=raw.faces.copy(),
                    )
                )
            else:
                mesh = asset_cache.get_colored_trimesh_copy(
                    mesh_path, geom.scale, desc.rgba
                )
                if mesh is not None:
                    items.append(
                        _PreparedGeometryItem(
                            kind="mesh_trimesh",
                            node_name=node_name,
                            position=pos,
                            wxyz=wxyz,
                            mesh=mesh,
                        )
                    )

    return items, tuple(render_warnings.values())


def _apply_prepared_world(
    client: Any,
    items: list[_PreparedGeometryItem],
    root_name: str = "/world",
) -> None:
    """Replace ``root_name`` in the scene graph with already-prepared geometry items."""
    client.scene.remove_by_name(root_name)
    for item in items:
        if item.kind == "box":
            assert item.dimensions is not None
            client.scene.add_box(
                item.node_name,
                color=item.rgb,
                dimensions=item.dimensions,
                opacity=item.opacity,
                position=item.position,
                wxyz=item.wxyz,
            )
        elif item.kind == "sphere":
            assert item.radius is not None
            client.scene.add_icosphere(
                item.node_name,
                radius=item.radius,
                color=item.rgb,
                opacity=item.opacity,
                position=item.position,
                wxyz=item.wxyz,
            )
        elif item.kind == "cylinder":
            assert item.radius is not None and item.height is not None
            client.scene.add_cylinder(
                item.node_name,
                radius=item.radius,
                height=item.height,
                color=item.rgb,
                opacity=item.opacity,
                position=item.position,
                wxyz=item.wxyz,
            )
        elif item.kind == "mesh_simple":
            assert item.vertices is not None and item.faces is not None
            client.scene.add_mesh_simple(
                item.node_name,
                vertices=item.vertices,
                faces=item.faces,
                color=item.rgb,
                opacity=item.opacity,
                position=item.position,
                wxyz=item.wxyz,
            )
        elif item.kind == "mesh_trimesh":
            assert item.mesh is not None
            client.scene.add_mesh_trimesh(
                item.node_name,
                mesh=item.mesh,
                position=item.position,
                wxyz=item.wxyz,
            )


def _render_world(
    client: Any,
    world: mw.WorldModel,
    query: mw.WorldQuery,
    q_all: np.ndarray,
    geom_mode: str,
    asset_cache: MeshAssetCache,
    root_name: str = "/world",
) -> tuple[str, ...]:
    """Prepare and rebuild ``root_name`` (``/world``); return per-render warning notes."""
    items, warning_notes = _prepare_world_render(
        world, query, q_all, geom_mode, asset_cache, root_name=root_name
    )
    _apply_prepared_world(client, items, root_name=root_name)
    return warning_notes


def _render_regions(
    client: Any,
    regions: tuple[RegionBoxView, ...],
    obstacle_zone: ObstacleZoneView | None,
    *,
    show_labels: bool = True,
    root_name: str = "/overlays",
) -> None:
    """Rebuild only ``root_name`` (``/overlays``) without touching ``/world``."""
    client.scene.remove_by_name(root_name)
    for reg in regions:
        base = f"{root_name}/regions/{reg.region_id}"
        pos, wxyz = _pose_to_viser(reg.center_world_pose)
        sx, sy, sz = reg.box_size_m
        if sx > 0.0 and sy > 0.0 and sz > 0.0:
            client.scene.add_box(
                f"{base}/volume",
                color=_REGION_RGB,
                dimensions=(sx, sy, sz),
                opacity=0.18,
                position=pos,
                wxyz=wxyz,
            )
        client.scene.add_line_segments(
            f"{base}/edges",
            points=reg.edges_world,
            colors=_REGION_RGB,
            thickness=0.004,
        )
        tcp_pos, tcp_wxyz = _pose_to_viser(reg.nominal_tcp_pose_world)
        client.scene.add_frame(
            f"{base}/nominal_tcp",
            axes_length=0.08,
            axes_radius=0.004,
            position=tcp_pos,
            wxyz=tcp_wxyz,
        )
        if show_labels:
            client.scene.add_label(f"{base}/label", text=reg.region_id, position=pos)

    if obstacle_zone is not None:
        base = f"{root_name}/extra_obstacles_zone"
        pos, wxyz = _pose_to_viser(obstacle_zone.surface_center_pose)
        client.scene.add_box(
            f"{base}/plate",
            color=_OBSTACLE_ZONE_RGB,
            dimensions=(obstacle_zone.size_xy_m[0], obstacle_zone.size_xy_m[1], 0.002),
            opacity=0.22,
            position=pos,
            wxyz=wxyz,
        )
        client.scene.add_line_segments(
            f"{base}/edges",
            points=obstacle_zone.edges_world,
            colors=_OBSTACLE_ZONE_RGB,
            thickness=0.004,
        )
        if show_labels:
            client.scene.add_label(f"{base}/label", text="extra_obstacles", position=pos)


def _render_point_clouds(
    client: Any,
    points_by_bucket: dict[GoalOutcomeBucket, np.ndarray],
    *,
    show_passed: bool = True,
    show_failed: bool = True,
    root_name: str = "/points",
    point_size: float = _DEFAULT_POINT_SIZE,
) -> dict[GoalOutcomeBucket, Any]:
    """Render 5 distinct bucket point clouds and return handles keyed by bucket."""
    client.scene.remove_by_name(root_name)
    handles: dict[GoalOutcomeBucket, Any] = {}
    for bucket, _color_name, rgb in _BUCKET_STYLE:
        pts = points_by_bucket.get(bucket)
        if pts is None or len(pts) == 0:
            continue
        is_passed = bucket == GoalOutcomeBucket.PASSED
        visible = show_passed if is_passed else show_failed
        handles[bucket] = client.scene.add_point_cloud(
            f"{root_name}/{bucket.value}",
            points=pts,
            colors=rgb,
            point_size=point_size,
            point_shape="circle",
            visible=visible,
        )
    return handles


def _render_goal_frames(
    client: Any,
    snap: SampleSnapshot,
    *,
    selected_arm_id: str | None = None,
    selected_goal_idx: int | None = None,
    root_name: str = "/goals",
) -> None:
    """Render all goal frames; highlight and label ONLY the currently selected goal."""
    client.scene.remove_by_name(root_name)
    for arm_id, poses in snap.goal_poses_world.items():
        for goal_idx, pose in enumerate(poses):
            pos, wxyz = _pose_to_viser(pose)
            node = f"{root_name}/{arm_id}/{goal_idx}"
            is_selected = (
                selected_arm_id == arm_id
                and selected_goal_idx is not None
                and selected_goal_idx == goal_idx
            )
            client.scene.add_frame(
                node,
                axes_length=0.11 if is_selected else 0.065,
                axes_radius=0.007 if is_selected else 0.003,
                position=pos,
                wxyz=wxyz,
            )
            if is_selected:
                client.scene.add_label(
                    f"{node}_label",
                    text=f"{arm_id}:{goal_idx}",
                    position=pos,
                )


# ---------------------------------------------------------------------------
# Per-client typed session state & controllers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _RecipeSessionState:
    geom_mode: str = "visual"
    show_regions: bool = True
    show_labels: bool = True
    region_filter: str = "All"


class RecipeClientSession:
    """Per-client state and controller for ``ViewMode.RECIPE``."""

    def __init__(
        self,
        client: Any,
        data: RecipeViewData,
        asset_cache: MeshAssetCache,
    ) -> None:
        self._client = client
        self._data = data
        self._asset_cache = asset_cache
        self._query = data.world.create_query()
        self._lock = threading.Lock()
        self.state = _RecipeSessionState()
        self._default_cam_pos, self._default_cam_look_at = _compute_recipe_camera(data)

        client.scene.add_grid("/grid", width=4.0, height=4.0, cell_size=0.25)
        _apply_camera(client, self._default_cam_pos, self._default_cam_look_at)

        region_opts = ["All", *(r.region_id for r in data.regions)]
        with client.gui.add_folder("Recipe View (Read-Only)"):
            client.gui.add_markdown(
                f"**Scene:** `{data.recipe.scene_id}`  \n"
                f"**Regions:** {len(data.regions)}  \n"
                f"**Extra obstacles:** {data.recipe.extra_obstacles.count_range}"
            )
            self._geom_dd = client.gui.add_dropdown(
                "Geometry",
                options=("visual", "collision"),
                initial_value="visual",
            )
            self._show_regions_cb = client.gui.add_checkbox(
                "Show regions & obstacle zone",
                initial_value=True,
            )
            self._show_labels_cb = client.gui.add_checkbox(
                "Show labels",
                initial_value=True,
            )
            self._region_filter_dd = client.gui.add_dropdown(
                "Region filter",
                options=region_opts,
                initial_value="All",
            )
            self._reset_cam_btn = client.gui.add_button("Reset Camera")
            self._warning_md = client.gui.add_markdown("")
            self._error_md = client.gui.add_markdown("")

        self._geom_dd.on_update(self._on_geom_change)
        self._show_regions_cb.on_update(self._on_overlay_change)
        self._show_labels_cb.on_update(self._on_overlay_change)
        self._region_filter_dd.on_update(self._on_overlay_change)
        self._reset_cam_btn.on_click(self._on_reset_camera)

        with self._lock:
            self._render_world_unlocked()
            self._render_overlays_unlocked()

    def _sync_widgets_to_state(self) -> None:
        self._geom_dd.value = self.state.geom_mode
        self._show_regions_cb.value = self.state.show_regions
        self._show_labels_cb.value = self.state.show_labels
        self._region_filter_dd.value = self.state.region_filter

    def _render_world_unlocked(self) -> None:
        items, warning_notes = _prepare_world_render(
            self._data.world,
            self._query,
            self._data.nominal_q_all,
            self.state.geom_mode,
            self._asset_cache,
        )
        with self._client.atomic():
            _apply_prepared_world(self._client, items)
        self._warning_md.content = _format_warning_banner(
            warning_notes, self.state.geom_mode
        )

    def _render_overlays_unlocked(self) -> None:
        with self._client.atomic():
            if not self.state.show_regions:
                self._client.scene.remove_by_name("/overlays")
                return
            if self.state.region_filter == "All":
                regions = self._data.regions
                obstacle_zone = self._data.obstacle_zone
            else:
                regions = tuple(
                    r for r in self._data.regions if r.region_id == self.state.region_filter
                )
                obstacle_zone = None
            _render_regions(
                self._client,
                regions,
                obstacle_zone,
                show_labels=self.state.show_labels,
            )

    def _on_geom_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            target_mode = str(self._geom_dd.value)
            scene_touched = False
            try:
                items, warning_notes = _prepare_world_render(
                    self._data.world,
                    self._query,
                    self._data.nominal_q_all,
                    target_mode,
                    self._asset_cache,
                )
                scene_touched = True
                with self._client.atomic():
                    _apply_prepared_world(self._client, items)
                self.state.geom_mode = target_mode
                self._warning_md.content = _format_warning_banner(
                    warning_notes, self.state.geom_mode
                )
                self._error_md.content = ""
            except Exception as exc:
                if scene_touched:
                    try:
                        self._render_world_unlocked()
                    except Exception:
                        pass
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"

    def _on_overlay_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            try:
                self.state.show_regions = bool(self._show_regions_cb.value)
                self.state.show_labels = bool(self._show_labels_cb.value)
                self.state.region_filter = str(self._region_filter_dd.value)
                self._render_overlays_unlocked()
                self._error_md.content = ""
            except Exception as exc:
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"

    def _on_reset_camera(self, event: Any) -> None:
        if _guarded_event(event):
            return
        try:
            _apply_camera(
                self._client, self._default_cam_pos, self._default_cam_look_at
            )
            self._error_md.content = ""
        except Exception as exc:
            self._error_md.content = f"**Error:** {exc}"


@dataclass(slots=True)
class _DiagnosticSessionState:
    layer: str
    geom_mode: str = "visual"
    cloud_index: int = 0
    sample_index: int = 0
    attempt_idx: int | None = None
    show_passed: bool = True
    show_failed: bool = True
    point_handles: dict[GoalOutcomeBucket, Any] = field(default_factory=dict)


class DiagnosticClientSession:
    """Per-client state and controller for ``ViewMode.DIAGNOSTIC``."""

    def __init__(
        self,
        client: Any,
        data: DiagnosticViewData,
        initial_layer: DiagnosticLayer,
        asset_cache: MeshAssetCache,
    ) -> None:
        self._client = client
        self._data = data
        self._asset_cache = asset_cache
        self._lock = threading.Lock()

        self._sample_ids = list(data.samples_by_id.keys())
        self._sample_labels = [
            _format_sample_label(i, sid) for i, sid in enumerate(self._sample_ids)
        ]
        self._sample_label_to_idx = {
            label: i for i, label in enumerate(self._sample_labels)
        }
        self._cloud_labels = [
            f"{c.scene_id} | {c.arm_id} | {c.region_id}" for c in data.region_clouds
        ]
        self._cloud_label_to_idx = {
            label: i for i, label in enumerate(self._cloud_labels)
        }

        self.state = _DiagnosticSessionState(layer=initial_layer.value)
        if self._sample_ids:
            first_trace = data.samples_by_id[self._sample_ids[0]]
            if first_trace.world_trials:
                self.state.attempt_idx = first_trace.world_trials[0].attempt_idx

        client.scene.add_grid("/grid", width=4.0, height=4.0, cell_size=0.25)

        with client.gui.add_folder("Diagnostic View (Read-Only)"):
            self._layer_dd = client.gui.add_dropdown(
                "Layer",
                options=(
                    DiagnosticLayer.REGION_AGGREGATED.value,
                    DiagnosticLayer.SAMPLE_ATTEMPT.value,
                ),
                initial_value=initial_layer.value,
            )
            self._geom_dd = client.gui.add_dropdown(
                "Geometry",
                options=("visual", "collision"),
                initial_value="visual",
            )
            self._cloud_dd = client.gui.add_dropdown(
                "Region",
                options=self._cloud_labels if self._cloud_labels else ["(none)"],
                initial_value=self._cloud_labels[0] if self._cloud_labels else "(none)",
            )
            self._sample_dd = client.gui.add_dropdown(
                "Sample",
                options=self._sample_labels if self._sample_labels else ["(none)"],
                initial_value=self._sample_labels[0] if self._sample_labels else "(none)",
            )
            self._attempt_dd = client.gui.add_dropdown(
                "Attempt",
                options=["(none)"],
                initial_value="(none)",
            )
            self._show_passed_cb = client.gui.add_checkbox(
                "Show passed",
                initial_value=True,
            )
            self._show_failed_cb = client.gui.add_checkbox(
                "Show failed",
                initial_value=True,
            )
            self._status_md = client.gui.add_markdown("")
            self._summary_md = client.gui.add_markdown("")
            self._warning_md = client.gui.add_markdown("")
            self._error_md = client.gui.add_markdown("")

        self._layer_dd.on_update(self._on_view_change)
        self._geom_dd.on_update(self._on_view_change)
        self._cloud_dd.on_update(self._on_view_change)
        self._sample_dd.on_update(self._on_sample_change)
        self._attempt_dd.on_update(self._on_view_change)
        self._show_passed_cb.on_update(self._on_point_visibility_change)
        self._show_failed_cb.on_update(self._on_point_visibility_change)

        with self._lock:
            self._sync_widgets_to_state()
            self._render_state_unlocked(
                self.state.layer,
                self.state.geom_mode,
                self.state.cloud_index,
                self.state.sample_index,
                self.state.attempt_idx,
            )

    def _attempt_options_for_sample(self, sample_idx: int) -> list[str]:
        if not self._sample_ids or not (0 <= sample_idx < len(self._sample_ids)):
            return ["(none)"]
        trace = self._data.samples_by_id[self._sample_ids[sample_idx]]
        opts = [str(wt.attempt_idx) for wt in trace.world_trials]
        return opts if opts else ["(none)"]

    def _sync_widgets_to_state(self) -> None:
        is_agg = self.state.layer == DiagnosticLayer.REGION_AGGREGATED.value
        self._layer_dd.value = self.state.layer
        self._geom_dd.value = self.state.geom_mode
        self._cloud_dd.visible = is_agg
        self._sample_dd.visible = not is_agg
        self._attempt_dd.visible = not is_agg
        if self._cloud_labels:
            self._cloud_dd.value = self._cloud_labels[self.state.cloud_index]
        if self._sample_labels:
            self._sample_dd.value = self._sample_labels[self.state.sample_index]
        attempt_opts = self._attempt_options_for_sample(self.state.sample_index)
        self._attempt_dd.options = attempt_opts
        if self.state.attempt_idx is not None and str(self.state.attempt_idx) in attempt_opts:
            self._attempt_dd.value = str(self.state.attempt_idx)
        else:
            self._attempt_dd.value = attempt_opts[0]
        self._show_passed_cb.value = self.state.show_passed
        self._show_failed_cb.value = self.state.show_failed

    def _render_state_unlocked(
        self,
        layer: str,
        geom_mode: str,
        cloud_index: int,
        sample_index: int,
        attempt_idx: int | None,
    ) -> None:
        is_agg = layer == DiagnosticLayer.REGION_AGGREGATED.value
        if is_agg:
            if not self._data.region_clouds:
                with self._client.atomic():
                    self._client.scene.remove_by_name("/world")
                    self._client.scene.remove_by_name("/points")
                    self._client.scene.remove_by_name("/overlays")
                self.state.point_handles = {}
                self._summary_md.content = "_No goal trials found in trace._"
                self._warning_md.content = ""
                self._status_md.content = ""
                return

            cloud = self._data.region_clouds[cloud_index]
            world = self._data.nominal_worlds.get(cloud.scene_id)
            recipe = self._data.recipes_by_scene.get(cloud.scene_id)
            prepared_items: list[_PreparedGeometryItem] | None = None
            warning_notes: tuple[str, ...] = ()
            reg_views: tuple[RegionBoxView, ...] = ()
            if world is not None:
                q_all = self._data.nominal_q_by_scene[cloud.scene_id]
                prepared_items, warning_notes = _prepare_world_render(
                    world,
                    world.create_query(),
                    q_all,
                    geom_mode,
                    self._asset_cache,
                )
                if recipe is not None and cloud.region_id in recipe.regions:
                    reg_views = (
                        _region_to_view(
                            world, cloud.region_id, recipe.regions[cloud.region_id]
                        ),
                    )
            with self._client.atomic():
                if prepared_items is not None:
                    _apply_prepared_world(self._client, prepared_items)
                    if reg_views:
                        _render_regions(self._client, reg_views, None)
                    else:
                        self._client.scene.remove_by_name("/overlays")
                else:
                    self._client.scene.remove_by_name("/world")
                    self._client.scene.remove_by_name("/overlays")

                self.state.point_handles = _render_point_clouds(
                    self._client,
                    cloud.points_by_bucket,
                    show_passed=self.state.show_passed,
                    show_failed=self.state.show_failed,
                )

            self._summary_md.content = (
                f"**Aggregated:**  \n"
                f"`{cloud.scene_id}` / `{cloud.arm_id}` / `{cloud.region_id}`\n\n"
                "---\n\n"
                + _format_bucket_markdown(cloud.bucket_counts, cloud.top_colliding_objects)
            )
            self._warning_md.content = _format_warning_banner(warning_notes, geom_mode)
            self._status_md.content = ""
            return

        if not self._sample_ids or attempt_idx is None:
            with self._client.atomic():
                self._client.scene.remove_by_name("/world")
                self._client.scene.remove_by_name("/points")
                self._client.scene.remove_by_name("/overlays")
            self.state.point_handles = {}
            self._summary_md.content = "_No sample attempts found in trace._"
            self._warning_md.content = ""
            self._status_md.content = ""
            return

        # Build candidate snapshot and geometry before committing state or touching the scene graph.
        self._status_md.content = "_Loading attempt snapshot..._"
        sample_id = self._sample_ids[sample_index]
        snap: AttemptSnapshot = build_attempt_snapshot(self._data, sample_id, attempt_idx)
        prepared_items, warning_notes = _prepare_world_render(
            snap.world,
            snap.world.create_query(),
            snap.q_all,
            geom_mode,
            self._asset_cache,
        )
        recipe = self._data.recipes_by_scene.get(snap.scene_id)
        reg_views: tuple[RegionBoxView, ...] = ()
        if recipe is not None:
            sample_trace = self._data.samples_by_id[snap.sample_id]
            active_region_ids = sorted(
                {
                    gt.region_id
                    for gt in snap.trial.goal_trials
                    if gt.region_id in recipe.regions
                }
                or {
                    rid
                    for seq in sample_trace.arm_region_sequences.values()
                    for rid in seq
                    if rid in recipe.regions
                }
            )
            if active_region_ids:
                reg_views = tuple(
                    _region_to_view(snap.world, rid, recipe.regions[rid])
                    for rid in active_region_ids
                )

        with self._client.atomic():
            _apply_prepared_world(self._client, prepared_items)
            if reg_views:
                _render_regions(self._client, reg_views, None)
            else:
                self._client.scene.remove_by_name("/overlays")

            self.state.point_handles = _render_point_clouds(
                self._client,
                snap.points_by_bucket,
                show_passed=self.state.show_passed,
                show_failed=self.state.show_failed,
            )

        status_text = (
            "SUCCEEDED"
            if snap.trial.succeeded
            else f"REJECTED (`{snap.trial.rejection_reason}`)"
        )
        self._summary_md.content = (
            f"**Sample:**  \n"
            f"`{snap.sample_id}`  \n"
            f"**Attempt:** `{snap.attempt_idx}`  \n"
            f"**Status:** {status_text}\n\n"
            "---\n\n"
            + _format_bucket_markdown(snap.bucket_counts)
        )
        self._warning_md.content = _format_warning_banner(warning_notes, geom_mode)
        self._status_md.content = ""

    def _commit_candidate(
        self,
        layer: str,
        geom_mode: str,
        cloud_index: int,
        sample_index: int,
        attempt_idx: int | None,
    ) -> None:
        try:
            self._render_state_unlocked(layer, geom_mode, cloud_index, sample_index, attempt_idx)
            self.state.layer = layer
            self.state.geom_mode = geom_mode
            self.state.cloud_index = cloud_index
            self.state.sample_index = sample_index
            self.state.attempt_idx = attempt_idx
            self._sync_widgets_to_state()
            self._error_md.content = ""
        except Exception as exc:
            try:
                self._render_state_unlocked(
                    self.state.layer,
                    self.state.geom_mode,
                    self.state.cloud_index,
                    self.state.sample_index,
                    self.state.attempt_idx,
                )
            except Exception:
                pass
            self._status_md.content = ""
            self._sync_widgets_to_state()
            self._error_md.content = f"**Error:** {exc}"

    def _on_sample_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            target_sample_idx = self._sample_label_to_idx.get(
                str(self._sample_dd.value), self.state.sample_index
            )
            attempt_opts = self._attempt_options_for_sample(target_sample_idx)
            target_attempt = (
                int(attempt_opts[0]) if attempt_opts and attempt_opts[0] != "(none)" else None
            )
            self._commit_candidate(
                str(self._layer_dd.value),
                str(self._geom_dd.value),
                self._cloud_label_to_idx.get(
                    str(self._cloud_dd.value), self.state.cloud_index
                ),
                target_sample_idx,
                target_attempt,
            )

    def _on_view_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            target_layer = str(self._layer_dd.value)
            target_geom = str(self._geom_dd.value)
            target_cloud_idx = self._cloud_label_to_idx.get(
                str(self._cloud_dd.value), self.state.cloud_index
            )
            target_sample_idx = self._sample_label_to_idx.get(
                str(self._sample_dd.value), self.state.sample_index
            )
            raw_attempt = str(self._attempt_dd.value)
            target_attempt = (
                int(raw_attempt) if raw_attempt != "(none)" else self.state.attempt_idx
            )
            self._commit_candidate(
                target_layer,
                target_geom,
                target_cloud_idx,
                target_sample_idx,
                target_attempt,
            )

    def _on_point_visibility_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            try:
                show_passed = bool(self._show_passed_cb.value)
                show_failed = bool(self._show_failed_cb.value)
                self.state.show_passed = show_passed
                self.state.show_failed = show_failed
                for bucket, handle in self.state.point_handles.items():
                    handle.visible = (
                        show_passed if bucket == GoalOutcomeBucket.PASSED else show_failed
                    )
                self._error_md.content = ""
            except Exception as exc:
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"


@dataclass(slots=True)
class _SampleSessionState:
    index: int = 0
    geom_mode: str = "visual"
    arm_id: str = "(none)"
    goal_selection: str = "initial_q"
    snapshot: SampleSnapshot | None = None
    query: mw.WorldQuery | None = None
    q_all: np.ndarray | None = None


class SampleClientSession:
    """Per-client state and controller for ``ViewMode.SAMPLE``."""

    def __init__(
        self,
        client: Any,
        data: SampleViewData,
        asset_cache: MeshAssetCache,
    ) -> None:
        self._client = client
        self._data = data
        self._asset_cache = asset_cache
        self._lock = threading.Lock()
        self.state = _SampleSessionState()

        self._sample_labels = [
            _format_sample_label(i, entry.sample_id) for i, entry in enumerate(data.entries)
        ]
        self._label_to_index = {
            label: i for i, label in enumerate(self._sample_labels)
        }

        client.scene.add_grid("/grid", width=4.0, height=4.0, cell_size=0.25)

        with client.gui.add_folder("Sample View (Read-Only)"):
            self._sample_dd = client.gui.add_dropdown(
                "Sample",
                options=self._sample_labels,
                initial_value=self._sample_labels[0],
            )
            self._prev_btn = client.gui.add_button("Previous Sample")
            self._next_btn = client.gui.add_button("Next Sample")
            self._geom_dd = client.gui.add_dropdown(
                "Geometry",
                options=("visual", "collision"),
                initial_value="visual",
            )
            client.gui.add_markdown(
                "_Selecting a goal index automatically solves single-arm IK "
                "(inter-arm collisions not checked)._"
            )
            self._arm_dd = client.gui.add_dropdown(
                "Arm (IK Preview)",
                options=["(none)"],
                initial_value="(none)",
            )
            self._goal_dd = client.gui.add_dropdown(
                "Goal Index",
                options=["initial_q"],
                initial_value="initial_q",
            )
            self._ik_status_md = client.gui.add_markdown("")
            self._sample_info_md = client.gui.add_markdown("")
            self._warning_md = client.gui.add_markdown("")
            self._error_md = client.gui.add_markdown("")

        self._sample_dd.on_update(self._on_sample_dropdown)
        self._prev_btn.on_click(lambda e: self._on_step(e, -1))
        self._next_btn.on_click(lambda e: self._on_step(e, 1))
        self._geom_dd.on_update(self._on_geom_change)
        self._arm_dd.on_update(self._on_arm_change)
        self._goal_dd.on_update(self._on_goal_change)

        with self._lock:
            try:
                self._load_index_unlocked(0)
            except Exception as exc:
                self._sync_widgets_to_state()
                self._ik_status_md.content = (
                    "_Initial sample failed to load. Select another sample._"
                )
                self._error_md.content = f"**Error:** {exc}"

    def _goal_options_for(self, snap: SampleSnapshot, arm_id: str) -> list[str]:
        num_goals = len(snap.goal_poses_world.get(arm_id, ()))
        return ["initial_q", *[str(i) for i in range(num_goals)]]

    def _selected_goal_idx(self, goal_selection: str) -> int | None:
        if goal_selection == "initial_q":
            return None
        return int(goal_selection)

    def _sync_widgets_to_state(self) -> None:
        self._sample_dd.value = self._sample_labels[self.state.index]
        self._prev_btn.disabled = self.state.index <= 0
        self._next_btn.disabled = self.state.index >= len(self._data.entries) - 1
        self._geom_dd.value = self.state.geom_mode
        if self.state.snapshot is not None:
            arm_ids = list(self.state.snapshot.world.arm_ids)
            self._arm_dd.options = arm_ids
            self._arm_dd.value = self.state.arm_id
            goal_opts = self._goal_options_for(self.state.snapshot, self.state.arm_id)
            self._goal_dd.options = goal_opts
            self._goal_dd.value = (
                self.state.goal_selection
                if self.state.goal_selection in goal_opts
                else "initial_q"
            )

    def _restore_previous_scene_unlocked(self) -> None:
        """Best-effort re-render of the last committed snapshot after a mid-render failure."""
        snap = self.state.snapshot
        query = self.state.query
        q_all = self.state.q_all
        if snap is None or query is None or q_all is None:
            return
        goal_idx = self._selected_goal_idx(self.state.goal_selection)
        items, warning_notes = _prepare_world_render(
            snap.world,
            query,
            q_all,
            self.state.geom_mode,
            self._asset_cache,
        )
        with self._client.atomic():
            _render_goal_frames(
                self._client,
                snap,
                selected_arm_id=self.state.arm_id,
                selected_goal_idx=goal_idx,
            )
            _apply_prepared_world(self._client, items)
        self._warning_md.content = _format_warning_banner(
            warning_notes, self.state.geom_mode
        )

    def _load_index_unlocked(self, target_idx: int) -> None:
        idx = max(0, min(len(self._data.entries) - 1, target_idx))
        self._ik_status_md.content = "_Loading sample..._"
        # Load candidate snapshot and prepare geometry before mutating scene or state.
        snap = load_sample_snapshot(self._data.entries[idx])
        query = snap.world.create_query()
        q_all = snap.initial_q_all.copy()
        arm_ids = list(snap.world.arm_ids)
        arm_id = arm_ids[0] if arm_ids else "(none)"
        items, warning_notes = _prepare_world_render(
            snap.world,
            query,
            q_all,
            self.state.geom_mode,
            self._asset_cache,
        )

        try:
            with self._client.atomic():
                _render_goal_frames(
                    self._client,
                    snap,
                    selected_arm_id=arm_id,
                    selected_goal_idx=None,
                )
                _apply_prepared_world(self._client, items)
        except Exception:
            try:
                self._restore_previous_scene_unlocked()
            except Exception:
                pass
            raise

        self.state.index = idx
        self.state.snapshot = snap
        self.state.query = query
        self.state.q_all = q_all
        self.state.arm_id = arm_id
        self.state.goal_selection = "initial_q"
        self._sync_widgets_to_state()

        self._sample_info_md.content = (
            f"**Sample ({idx + 1}/{len(self._data.entries)}):**  \n"
            f"`{snap.entry.sample_id}`  \n"
            f"**Scene:** `{snap.world.scene_id}`  \n"
            f"**Arms:** {len(arm_ids)}  \n"
            f"**Extra obstacles:** {len(snap.problem.extra_obstacles)}"
        )
        self._ik_status_md.content = "_Showing `initial_q`._"
        self._warning_md.content = _format_warning_banner(
            warning_notes, self.state.geom_mode
        )
        self._error_md.content = ""

    def _apply_ik_selection_unlocked(self, arm_id: str, goal_selection: str) -> None:
        snap = self.state.snapshot
        query = self.state.query
        if snap is None or query is None:
            return
        q_all = snap.initial_q_all.copy()
        goal_idx = self._selected_goal_idx(goal_selection)
        if goal_idx is None:
            status_md = "_Showing `initial_q`._"
        else:
            self._ik_status_md.content = f"_Solving IK for `{arm_id}` goal {goal_idx}..._"
            target_pose = snap.goal_poses_world[arm_id][goal_idx]
            arm = snap.world.arm(arm_id)
            ref_q = snap.initial_q_all[arm.q_slice]
            q_sol, status = solve_goal_ik(snap.world, query, arm_id, target_pose, ref_q)
            if q_sol is not None:
                q_all[arm.q_slice] = q_sol
            status_md = f"**{arm_id} goal {goal_idx}:** {status}"

        items, warning_notes = _prepare_world_render(
            snap.world,
            query,
            q_all,
            self.state.geom_mode,
            self._asset_cache,
        )
        try:
            with self._client.atomic():
                _render_goal_frames(
                    self._client,
                    snap,
                    selected_arm_id=arm_id,
                    selected_goal_idx=goal_idx,
                )
                _apply_prepared_world(self._client, items)
        except Exception:
            try:
                self._restore_previous_scene_unlocked()
            except Exception:
                pass
            raise

        self.state.arm_id = arm_id
        self.state.goal_selection = goal_selection
        self.state.q_all = q_all
        self._sync_widgets_to_state()
        self._ik_status_md.content = status_md
        self._warning_md.content = _format_warning_banner(
            warning_notes, self.state.geom_mode
        )
        self._error_md.content = ""

    def _on_sample_dropdown(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            target_idx = self._label_to_index.get(str(self._sample_dd.value), self.state.index)
            if target_idx == self.state.index and self.state.snapshot is not None:
                return
            try:
                self._load_index_unlocked(target_idx)
            except Exception as exc:
                self._sync_widgets_to_state()
                self._ik_status_md.content = (
                    "_Showing previous valid sample._"
                    if self.state.snapshot is not None
                    else "_No valid sample loaded._"
                )
                self._error_md.content = f"**Error:** {exc}"

    def _on_step(self, event: Any, delta: int) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            target_idx = max(0, min(len(self._data.entries) - 1, self.state.index + delta))
            if target_idx == self.state.index and self.state.snapshot is not None:
                return
            try:
                self._load_index_unlocked(target_idx)
            except Exception as exc:
                self._sync_widgets_to_state()
                self._ik_status_md.content = (
                    "_Showing previous valid sample._"
                    if self.state.snapshot is not None
                    else "_No valid sample loaded._"
                )
                self._error_md.content = f"**Error:** {exc}"

    def _on_geom_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            snap = self.state.snapshot
            query = self.state.query
            q_all = self.state.q_all
            if snap is None or query is None or q_all is None:
                return
            target_mode = str(self._geom_dd.value)
            scene_touched = False
            try:
                items, warning_notes = _prepare_world_render(
                    snap.world,
                    query,
                    q_all,
                    target_mode,
                    self._asset_cache,
                )
                scene_touched = True
                with self._client.atomic():
                    _apply_prepared_world(self._client, items)
                self.state.geom_mode = target_mode
                self._warning_md.content = _format_warning_banner(
                    warning_notes, self.state.geom_mode
                )
                self._error_md.content = ""
            except Exception as exc:
                if scene_touched:
                    try:
                        self._restore_previous_scene_unlocked()
                    except Exception:
                        pass
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"

    def _on_arm_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            try:
                target_arm = str(self._arm_dd.value)
                self._apply_ik_selection_unlocked(target_arm, "initial_q")
            except Exception as exc:
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"

    def _on_goal_change(self, event: Any) -> None:
        if _guarded_event(event):
            return
        with self._lock:
            try:
                target_goal = str(self._goal_dd.value)
                self._apply_ik_selection_unlocked(self.state.arm_id, target_goal)
            except Exception as exc:
                self._sync_widgets_to_state()
                self._error_md.content = f"**Error:** {exc}"


# ---------------------------------------------------------------------------
# Public per-client session mounters & blocking server runner
# ---------------------------------------------------------------------------


def mount_recipe_session(
    client: Any,
    data: RecipeViewData,
    asset_cache: MeshAssetCache | None = None,
) -> RecipeClientSession:
    """Mount an isolated read-only recipe inspector session onto ``client``."""
    cache = asset_cache if asset_cache is not None else MeshAssetCache()
    return RecipeClientSession(client, data, cache)


def mount_diagnostic_session(
    client: Any,
    data: DiagnosticViewData,
    initial_layer: DiagnosticLayer = DiagnosticLayer.REGION_AGGREGATED,
    asset_cache: MeshAssetCache | None = None,
) -> DiagnosticClientSession:
    """Mount an isolated read-only diagnostic inspector session onto ``client``."""
    cache = asset_cache if asset_cache is not None else MeshAssetCache()
    return DiagnosticClientSession(client, data, initial_layer, cache)


def mount_sample_session(
    client: Any,
    data: SampleViewData,
    asset_cache: MeshAssetCache | None = None,
) -> SampleClientSession:
    """Mount an isolated read-only sample inspector session onto ``client``."""
    cache = asset_cache if asset_cache is not None else MeshAssetCache()
    return SampleClientSession(client, data, cache)


def run_viser_server(
    config: ViewConfig,
    *,
    recipe_data: RecipeViewData | None = None,
    diagnostic_data: DiagnosticViewData | None = None,
    sample_data: SampleViewData | None = None,
) -> None:
    """Start a blocking Viser server mounting isolated sessions per browser client."""
    import viser

    asset_cache = MeshAssetCache()
    sessions: dict[int, Any] = {}
    pending_clients: set[int] = set()
    disconnected_clients: set[int] = set()
    sessions_lock = threading.Lock()
    server = viser.ViserServer(host=config.host, port=config.port)

    @server.on_client_disconnect
    def _on_disconnect(client: Any) -> None:
        cid = client.client_id
        with sessions_lock:
            sessions.pop(cid, None)
            if cid in pending_clients:
                pending_clients.discard(cid)
                disconnected_clients.add(cid)

    @server.on_client_connect
    def _on_connect(client: Any) -> None:
        cid = client.client_id
        with sessions_lock:
            disconnected_clients.discard(cid)
            pending_clients.add(cid)
        session: Any
        try:
            if recipe_data is not None:
                session = mount_recipe_session(client, recipe_data, asset_cache)
            elif diagnostic_data is not None:
                session = mount_diagnostic_session(
                    client, diagnostic_data, config.diagnostic_layer, asset_cache
                )
            elif sample_data is not None:
                session = mount_sample_session(client, sample_data, asset_cache)
            else:
                with sessions_lock:
                    pending_clients.discard(cid)
                    disconnected_clients.discard(cid)
                return
        except Exception:
            with sessions_lock:
                pending_clients.discard(cid)
                disconnected_clients.discard(cid)
            raise
        with sessions_lock:
            if cid in disconnected_clients:
                disconnected_clients.discard(cid)
                return
            pending_clients.discard(cid)
            sessions[cid] = session

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        with sessions_lock:
            sessions.clear()
            pending_clients.clear()
            disconnected_clients.clear()
        server.stop()
