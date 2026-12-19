"""Atomic writers for problems, manifest, audit report, provenance snapshots, and diagnostic traces.

职责：
  统一管理所有落盘行为，确保：
    1. 发卷开始前统一检查 ``output_dir`` 与 ``overwrite``，拒绝误覆写已有非空目录；
    2. 单题正式 ``Problem`` 先写入临时文件并通过 ``multiarm_world.load_problem`` 回环校验，
       校验通过后才原子替换到正式路径（失败时清理临时文件）；
    3. 全部题目成功后，再写出 ``provenance/`` 原始输入归档（保留输入原文与构建元数据；
       若原输入使用相对路径引用外部底图或资产，不保证归档副本可直接重放）并最后发布
       ``manifest.yaml`` 与 ``report.yaml``，不留半成品数据集。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import multiarm_world as mw
import yaml

from .config import Recipe
from .score import AuditReport
from .trace import (
    DiagnosticBundle,
    GoalOutcomeBucket,
    GoalTrial,
    ObstacleRecord,
    PlacedObstacleRecord,
    PoseRecord,
    SampleOutcome,
    SampleTrace,
    WorldRejectionReason,
    WorldTrial,
)


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """One flat index entry in `manifest.yaml` pointing to a generated `Problem`."""

    sample_id: str
    scene_id: str
    tier: str
    split: str
    sample_idx: int
    obstacle_count: int
    problem: str


@dataclass(frozen=True, slots=True)
class Manifest:
    """Top-level dataset index written to `<output_dir>/manifest.yaml`."""

    manifest_version: str
    suite_name: str
    robot_track: str
    master_seed: int
    generator_version: str
    entries: tuple[ManifestEntry, ...]


@dataclass(frozen=True, slots=True)
class ProvenanceMetadata:
    """Build and runtime provenance recorded under `<output_dir>/provenance/metadata.yaml`."""

    generator_version: str
    multiarm_world_schema_version: str
    created_at_utc: str
    git_commit: str | None = None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _to_plain_data(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain_data(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _to_plain_data(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_data(item) for item in obj]
    return obj


def _require_mapping(data: Any, context: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{context} must be a JSON object, got {type(data).__name__}")
    return data


def _require_key(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"Missing required field {key!r} in {context}")
    return mapping[key]


def _require_str(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context} must be a string, got {type(value).__name__}")
    return value


def _require_optional_str(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, context)


def _validate_provenance_scene_id(scene_id: str) -> None:
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise ValueError(
            f"Invalid scene_id for provenance archive: {scene_id!r} (must be non-empty)"
        )
    if (
        "/" in scene_id
        or "\\" in scene_id
        or "\x00" in scene_id
        or scene_id in (".", "..")
        or Path(scene_id).is_absolute()
        or len(Path(scene_id).parts) != 1
    ):
        raise ValueError(
            f"Invalid scene_id for provenance archive: {scene_id!r} "
            "(must be a single safe filename component)"
        )


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{context} must be a boolean, got {type(value).__name__}")
    return value


def _require_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer, got {type(value).__name__}")
    return value


def _require_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return fval


def _parse_positive_dims(value: Any, shape: str, context: str) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    expected_len = 3 if shape == "box" else 2
    if len(value) != expected_len:
        raise ValueError(f"{context} must have length {expected_len} for shape {shape!r}")
    dims: list[float] = []
    for idx, elem in enumerate(value):
        fval = _require_float(elem, f"{context}[{idx}]")
        if fval <= 0.0:
            raise ValueError(f"{context}[{idx}] must be > 0, got {fval!r}")
        dims.append(fval)
    return tuple(dims)


def _parse_vec3(value: Any, context: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{context} must be a 3-element list")
    return (
        _require_float(value[0], f"{context}[0]"),
        _require_float(value[1], f"{context}[1]"),
        _require_float(value[2], f"{context}[2]"),
    )


def _parse_quat4(value: Any, context: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{context} must be a 4-element list")
    return (
        _require_float(value[0], f"{context}[0]"),
        _require_float(value[1], f"{context}[1]"),
        _require_float(value[2], f"{context}[2]"),
        _require_float(value[3], f"{context}[3]"),
    )


def _parse_rgba(value: Any, context: str) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{context} must be null or a 4-element list")
    return (
        _require_float(value[0], f"{context}[0]"),
        _require_float(value[1], f"{context}[1]"),
        _require_float(value[2], f"{context}[2]"),
        _require_float(value[3], f"{context}[3]"),
    )


def _parse_pose_record(data: Any, context: str) -> PoseRecord:
    m = _require_mapping(data, context)
    return PoseRecord(
        xyz_m=_parse_vec3(_require_key(m, "xyz_m", context), f"{context}.xyz_m"),
        quat_xyzw=_parse_quat4(_require_key(m, "quat_xyzw", context), f"{context}.quat_xyzw"),
    )


def _parse_goal_trial(data: Any, context: str) -> GoalTrial:
    m = _require_mapping(data, context)
    bucket_raw = _require_str(_require_key(m, "bucket", context), f"{context}.bucket")
    try:
        bucket = GoalOutcomeBucket(bucket_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid GoalOutcomeBucket {bucket_raw!r} in {context}") from exc
    return GoalTrial(
        attempt_idx=_require_int(_require_key(m, "attempt_idx", context), f"{context}.attempt_idx"),
        arm_id=_require_str(_require_key(m, "arm_id", context), f"{context}.arm_id"),
        goal_idx=_require_int(_require_key(m, "goal_idx", context), f"{context}.goal_idx"),
        retry_idx=_require_int(_require_key(m, "retry_idx", context), f"{context}.retry_idx"),
        region_id=_require_str(_require_key(m, "region_id", context), f"{context}.region_id"),
        local_xyz_m=_parse_vec3(_require_key(m, "local_xyz_m", context), f"{context}.local_xyz_m"),
        world_xyz_m=_parse_vec3(_require_key(m, "world_xyz_m", context), f"{context}.world_xyz_m"),
        world_quat_xyzw=_parse_quat4(
            _require_key(m, "world_quat_xyzw", context), f"{context}.world_quat_xyzw"
        ),
        bucket=bucket,
        colliding_object_id=_require_optional_str(
            m.get("colliding_object_id"), f"{context}.colliding_object_id"
        ),
        colliding_neighbor_arm_id=_require_optional_str(
            m.get("colliding_neighbor_arm_id"), f"{context}.colliding_neighbor_arm_id"
        ),
        ik_solution_count=_require_int(
            m.get("ik_solution_count", 0), f"{context}.ik_solution_count"
        ),
        feasible_ik_count=_require_int(
            m.get("feasible_ik_count", 0), f"{context}.feasible_ik_count"
        ),
    )


def _parse_obstacle_record(data: Any, context: str) -> ObstacleRecord:
    m = _require_mapping(data, context)
    shape = _require_key(m, "shape", context)
    if shape not in ("box", "cylinder"):
        raise ValueError(f"Invalid obstacle shape {shape!r} in {context}")
    return ObstacleRecord(
        obstacle_id=_require_str(_require_key(m, "obstacle_id", context), f"{context}.obstacle_id"),
        template_name=_require_str(
            _require_key(m, "template_name", context), f"{context}.template_name"
        ),
        shape=shape,
        dimensions_m=_parse_positive_dims(
            _require_key(m, "dimensions_m", context), shape, f"{context}.dimensions_m"
        ),
        rgba=_parse_rgba(m.get("rgba"), f"{context}.rgba"),
    )


def _parse_placed_obstacle_record(data: Any, context: str) -> PlacedObstacleRecord:
    m = _require_mapping(data, context)
    shape = _require_key(m, "shape", context)
    if shape not in ("box", "cylinder"):
        raise ValueError(f"Invalid obstacle shape {shape!r} in {context}")
    return PlacedObstacleRecord(
        obstacle_id=_require_str(_require_key(m, "obstacle_id", context), f"{context}.obstacle_id"),
        shape=shape,
        dimensions_m=_parse_positive_dims(
            _require_key(m, "dimensions_m", context), shape, f"{context}.dimensions_m"
        ),
        pose=_parse_pose_record(_require_key(m, "pose", context), f"{context}.pose"),
        rgba=_parse_rgba(m.get("rgba"), f"{context}.rgba"),
    )


def _parse_world_trial(data: Any, context: str) -> WorldTrial:
    m = _require_mapping(data, context)
    reason_raw = m.get("rejection_reason")
    rejection_reason: WorldRejectionReason | None = None
    if reason_raw is not None:
        try:
            rejection_reason = WorldRejectionReason(reason_raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid WorldRejectionReason {reason_raw!r} in {context}"
            ) from exc

    overrides_raw = m.get("pose_overrides_objects")
    overrides: dict[str, PoseRecord] | None = None
    if overrides_raw is not None:
        ov_map = _require_mapping(overrides_raw, f"{context}.pose_overrides_objects")
        overrides = {
            str(k): _parse_pose_record(v, f"{context}.pose_overrides_objects[{k!r}]")
            for k, v in ov_map.items()
        }

    extra_raw = m.get("extra_obstacles")
    extra_obs: tuple[PlacedObstacleRecord, ...] | None = None
    if extra_raw is not None:
        if not isinstance(extra_raw, list):
            raise ValueError(f"{context}.extra_obstacles must be a list or null")
        extra_obs = tuple(
            _parse_placed_obstacle_record(item, f"{context}.extra_obstacles[{i}]")
            for i, item in enumerate(extra_raw)
        )

    init_q_raw = m.get("initial_q")
    init_q: dict[str, tuple[float, ...]] | None = None
    if init_q_raw is not None:
        iq_map = _require_mapping(init_q_raw, f"{context}.initial_q")
        init_q = {}
        for arm_id, q_list in iq_map.items():
            if not isinstance(q_list, list):
                raise ValueError(f"{context}.initial_q[{arm_id!r}] must be a list")
            init_q[_require_str(arm_id, f"{context}.initial_q key")] = tuple(
                _require_float(v, f"{context}.initial_q[{arm_id!r}][{idx}]")
                for idx, v in enumerate(q_list)
            )

    goal_trials_raw = m.get("goal_trials", [])
    if not isinstance(goal_trials_raw, list):
        raise ValueError(f"{context}.goal_trials must be a list")

    return WorldTrial(
        attempt_idx=_require_int(_require_key(m, "attempt_idx", context), f"{context}.attempt_idx"),
        succeeded=_require_bool(_require_key(m, "succeeded", context), f"{context}.succeeded"),
        rejection_reason=rejection_reason,
        obstacle_placement_retries=(
            None
            if m.get("obstacle_placement_retries") is None
            else _require_int(
                m["obstacle_placement_retries"], f"{context}.obstacle_placement_retries"
            )
        ),
        initial_q_retries=(
            None
            if m.get("initial_q_retries") is None
            else _require_int(m["initial_q_retries"], f"{context}.initial_q_retries")
        ),
        failed_arm_id=_require_optional_str(m.get("failed_arm_id"), f"{context}.failed_arm_id"),
        failed_goal_idx=(
            None
            if m.get("failed_goal_idx") is None
            else _require_int(m["failed_goal_idx"], f"{context}.failed_goal_idx")
        ),
        pose_overrides_objects=overrides,
        extra_obstacles=extra_obs,
        initial_q=init_q,
        goal_trials=tuple(
            _parse_goal_trial(item, f"{context}.goal_trials[{i}]")
            for i, item in enumerate(goal_trials_raw)
        ),
    )


def _parse_sample_trace(data: Any, context: str) -> SampleTrace:
    m = _require_mapping(data, context)
    outcome_raw = _require_str(_require_key(m, "outcome", context), f"{context}.outcome")
    try:
        outcome = SampleOutcome(outcome_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid SampleOutcome {outcome_raw!r} in {context}") from exc

    seqs_raw = _require_mapping(
        _require_key(m, "arm_region_sequences", context), f"{context}.arm_region_sequences"
    )
    arm_region_sequences: dict[str, tuple[str, ...]] = {}
    for arm_id, seq_list in seqs_raw.items():
        if not isinstance(seq_list, list):
            raise ValueError(f"{context}.arm_region_sequences[{arm_id!r}] must be a list")
        arm_region_sequences[_require_str(arm_id, f"{context}.arm_region_sequences key")] = tuple(
            _require_str(r, f"{context}.arm_region_sequences[{arm_id!r}][{idx}]")
            for idx, r in enumerate(seq_list)
        )

    wt_raw = _require_key(m, "world_trials", context)
    if not isinstance(wt_raw, list):
        raise ValueError(f"{context}.world_trials must be a list")

    obs_raw = m.get("obstacles", [])
    if not isinstance(obs_raw, list):
        raise ValueError(f"{context}.obstacles must be a list")

    phases_raw = _require_mapping(
        m.get("alternating_start_phases", {}), f"{context}.alternating_start_phases"
    )

    return SampleTrace(
        sample_id=_require_str(_require_key(m, "sample_id", context), f"{context}.sample_id"),
        scene_id=_require_str(_require_key(m, "scene_id", context), f"{context}.scene_id"),
        tier=_require_str(_require_key(m, "tier", context), f"{context}.tier"),
        split=_require_str(_require_key(m, "split", context), f"{context}.split"),
        sample_idx=_require_int(_require_key(m, "sample_idx", context), f"{context}.sample_idx"),
        obstacle_count=_require_int(
            _require_key(m, "obstacle_count", context), f"{context}.obstacle_count"
        ),
        arm_region_sequences=arm_region_sequences,
        outcome=outcome,
        accepted_attempt=(
            None
            if m.get("accepted_attempt") is None
            else _require_int(m["accepted_attempt"], f"{context}.accepted_attempt")
        ),
        world_trials=tuple(
            _parse_world_trial(item, f"{context}.world_trials[{i}]")
            for i, item in enumerate(wt_raw)
        ),
        obstacles=tuple(
            _parse_obstacle_record(item, f"{context}.obstacles[{i}]")
            for i, item in enumerate(obs_raw)
        ),
        alternating_start_phases={
            _require_str(k, f"{context}.alternating_start_phases key"): _require_int(
                v, f"{context}.alternating_start_phases[{k!r}]"
            )
            for k, v in phases_raw.items()
        },
    )


def write_problem_atomic(problem: mw.Problem, path: Path) -> None:
    """Atomically write a ``mw.Problem`` YAML file after round-trip verification.

    职责：
      先通过 ``mw.save_problem`` 写入同目录临时文件，对该临时文件调用
      ``mw.load_problem`` 完成官方加载器回环自检，自检通过后再经原子替换
      发布到 ``path``。

    输入要求：
      - ``path`` 为目标文件路径（父目录不存在时自动创建）。
      - ``problem.scene`` 为规范化绝对路径。

    边界情况与失败方式：
      - 写盘失败或回环自检抛出 ``mw.FormatError`` 时清理临时文件并向上抛出异常，
        不修改或遗留半成品 ``path``。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".yaml.tmp", delete=False) as fh:
            tmp_path = Path(fh.name)
        mw.save_problem(problem, tmp_path)
        mw.load_problem(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def write_dataset(
    output_dir: Path,
    *,
    manifest: Manifest,
    report: AuditReport,
    suite_source: Path,
    recipe_sources: Mapping[str, Path],
    provenance: ProvenanceMetadata,
    overwrite: bool = False,
    suite_text: str | None = None,
    recipe_texts: Mapping[str, str] | None = None,
) -> None:
    """Atomically publish provenance snapshots, `manifest.yaml`, and `report.yaml` to `output_dir`.

    职责与发布顺序：
      1. 调用方在发卷开始前应先校验 ``output_dir`` 与 ``overwrite``；本函数写入前
         再次检查（若 ``output_dir`` 非空且 ``overwrite=False`` 立即抛出
         ``FileExistsError``）。
      2. 在所有 ``Problem`` 已落盘并通过回环自检后调用本函数：先原子写出
         ``provenance/suite.yaml``、``provenance/recipes/<scene_id>.yaml``、
         ``provenance/metadata.yaml``（若传入冻结文本快照则直接使用，避免运行期间源文件变动），
         最后原子发布 ``report.yaml`` 与 ``manifest.yaml``。
         ``provenance/`` 的定位是**原始输入归档**（原样留存发卷时的输入文本与运行时元数据），
         若原输入中使用了指向外部场景/资产的相对路径，不保证归档副本可脱离原目录直接重放。

    输入要求：
      - ``suite_source`` 与 ``recipe_sources`` 中的源文件路径均须存在可读
        （除非已传入对应冻结文本）。
      - ``manifest.entries`` 中所有 ``sample_id`` 全局唯一。

    边界情况与失败方式：
      - 若 ``output_dir`` 已存在且非空，同时 ``overwrite=False``，抛出 ``FileExistsError``。
      - 若任一源配方文件不存在且未提供冻结文本，抛出 ``FileNotFoundError``。
      - 若存在重复 ``sample_id`` 或 ``recipe_sources``/``recipe_texts`` 的键不是合法的
        单一安全文件名组件，抛出 ``ValueError``。
    """
    output_dir = Path(output_dir)
    suite_source = Path(suite_source)
    recipes_dir = (output_dir / "provenance" / "recipes").resolve()

    # Input validation before touching output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir} already exists and is non-empty "
            "(pass overwrite=True to overwrite)"
        )
    if suite_text is None and not suite_source.is_file():
        raise FileNotFoundError(f"Suite source file not found: {suite_source}")
    if recipe_texts is not None:
        for scene_id in recipe_texts:
            _validate_provenance_scene_id(scene_id)
    for scene_id, src_path in recipe_sources.items():
        _validate_provenance_scene_id(scene_id)
        target_path = (recipes_dir / f"{scene_id}.yaml").resolve()
        if target_path.parent != recipes_dir:
            raise ValueError(
                f"Provenance recipe path for scene_id {scene_id!r} escapes {recipes_dir}"
            )
        has_frozen = recipe_texts is not None and scene_id in recipe_texts
        if not has_frozen and not Path(src_path).is_file():
            raise FileNotFoundError(
                f"Recipe source file for scene {scene_id!r} not found: {src_path}"
            )
    seen_ids: set[str] = set()
    for entry in manifest.entries:
        if entry.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id in manifest: {entry.sample_id!r}")
        seen_ids.add(entry.sample_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    prov_dir = output_dir / "provenance"
    frozen_suite = (
        suite_text if suite_text is not None else suite_source.read_text(encoding="utf-8")
    )
    _atomic_write_text(prov_dir / "suite.yaml", frozen_suite)
    for scene_id, src_path in sorted(recipe_sources.items()):
        frozen_recipe = (
            recipe_texts[scene_id]
            if recipe_texts is not None and scene_id in recipe_texts
            else Path(src_path).read_text(encoding="utf-8")
        )
        _atomic_write_text(prov_dir / "recipes" / f"{scene_id}.yaml", frozen_recipe)
    _atomic_write_text(
        prov_dir / "metadata.yaml",
        yaml.safe_dump(_to_plain_data(provenance), sort_keys=False, allow_unicode=True),
    )

    # Publish report.yaml and manifest.yaml last.
    _atomic_write_text(
        output_dir / "report.yaml",
        yaml.safe_dump(_to_plain_data(report), sort_keys=False, allow_unicode=True),
    )
    _atomic_write_text(
        output_dir / "manifest.yaml",
        yaml.safe_dump(_to_plain_data(manifest), sort_keys=False, allow_unicode=True),
    )


def write_diagnostic_trace(
    traces: Sequence[SampleTrace],
    path: Path,
    *,
    scene_paths: Mapping[str, Path | str] | None = None,
    recipes: Mapping[str, Recipe] | None = None,
) -> None:
    """Atomically serialize a ``DiagnosticBundle`` JSON file for offline debugging and ``view``.

    职责：
      供 ``dry-run --trace-out`` 与 ``run --save-trace`` 写出包含文件级 ``scene_paths``
      与 ``recipes`` 快照的诊断 JSON，使 ``view --mode diagnostic --layer sample_attempt``
      可完整还原任意 ``(sample_id, attempt_idx)`` 现场。

    输入要求：
      - ``path`` 为目标文件路径（父目录不存在时自动创建）。

    边界情况与失败方式：
      - ``traces`` 为空序列时写出合法空 ``traces`` 列表的 ``DiagnosticBundle`` JSON。
      - 写入失败时清理临时文件并抛出 ``OSError``。
    """
    payload = {
        "format_version": "1.0",
        "scene_paths": {str(k): str(v) for k, v in (scene_paths or {}).items()},
        "recipes": {str(k): r.model_dump(mode="json") for k, r in (recipes or {}).items()},
        "traces": [_to_plain_data(t) for t in traces],
    }
    _atomic_write_text(Path(path), json.dumps(payload, indent=2, ensure_ascii=False))


def load_diagnostic_trace(path: Path) -> DiagnosticBundle:
    """Load a diagnostic JSON file previously written by ``write_diagnostic_trace``.

    职责：
      反序列化诊断轨迹文件并还原为强类型 ``DiagnosticBundle``（含 ``scene_paths``、
      ``recipes`` 与强类型 ``traces``）。

    边界情况与失败方式：
      - 文件不存在时抛出 ``FileNotFoundError``。
      - JSON 语法损坏或缺少必需字段/枚举值非法时抛出 ``ValueError``。
    """
    resolved = Path(path)
    raw = resolved.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in diagnostic trace {resolved}: {exc}") from exc

    root = _require_mapping(data, str(resolved))
    format_version = _require_str(
        _require_key(root, "format_version", "DiagnosticBundle"), "DiagnosticBundle.format_version"
    )
    if format_version != "1.0":
        raise ValueError(
            f"Unsupported DiagnosticBundle format_version {format_version!r} (expected '1.0')"
        )
    scene_paths_raw = _require_mapping(
        _require_key(root, "scene_paths", "DiagnosticBundle"), "DiagnosticBundle.scene_paths"
    )
    recipes_raw = _require_mapping(
        _require_key(root, "recipes", "DiagnosticBundle"), "DiagnosticBundle.recipes"
    )
    traces_raw = _require_key(root, "traces", "DiagnosticBundle")
    if not isinstance(traces_raw, list):
        raise ValueError("DiagnosticBundle.traces must be a list")

    recipes: dict[str, dict[str, object]] = {}
    for k, v in recipes_raw.items():
        if not isinstance(v, dict):
            raise ValueError(f"DiagnosticBundle.recipes[{k!r}] must be an object")
        recipes[_require_str(k, "DiagnosticBundle.recipes key")] = dict(v)

    return DiagnosticBundle(
        format_version=format_version,
        scene_paths={
            _require_str(k, "DiagnosticBundle.scene_paths key"): _require_str(
                v, f"DiagnosticBundle.scene_paths[{k!r}]"
            )
            for k, v in scene_paths_raw.items()
        },
        recipes=recipes,
        traces=tuple(
            _parse_sample_trace(item, f"DiagnosticBundle.traces[{i}]")
            for i, item in enumerate(traces_raw)
        ),
    )
