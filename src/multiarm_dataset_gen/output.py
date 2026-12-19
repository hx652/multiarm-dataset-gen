"""Atomic writers for problems, manifest, audit report, provenance snapshots, and diagnostic traces.

职责：
  统一管理所有落盘行为，确保：
    1. 发卷开始前统一检查 ``output_dir`` 与 ``overwrite``，拒绝误覆写已有非空目录；
    2. 单题正式 ``Problem`` 先写入临时文件并通过 ``multiarm_world.load_problem`` 回环校验，
       校验通过后才原子替换到正式路径（失败时清理临时文件）；
    3. 全部题目成功后，再写出 ``provenance/`` 快照并最后发布 ``manifest.yaml`` 与
       ``report.yaml``，不留半成品数据集。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import multiarm_world as mw

from .config import Recipe
from .score import AuditReport
from .trace import DiagnosticBundle, SampleTrace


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
    raise NotImplementedError


def write_dataset(
    output_dir: Path,
    *,
    manifest: Manifest,
    report: AuditReport,
    suite_source: Path,
    recipe_sources: Mapping[str, Path],
    provenance: ProvenanceMetadata,
    overwrite: bool = False,
) -> None:
    """Atomically publish provenance snapshots, `manifest.yaml`, and `report.yaml` to `output_dir`.

    职责与发布顺序：
      1. 调用方在发卷开始前应先校验 ``output_dir`` 与 ``overwrite``；本函数写入前
         再次检查（若 ``output_dir`` 非空且 ``overwrite=False`` 立即抛出
         ``FileExistsError``）。
      2. 在所有 ``Problem`` 已落盘并通过回环自检后调用本函数：先原子写出
         ``provenance/suite.yaml``、``provenance/recipes/<scene_id>.yaml``、
         ``provenance/metadata.yaml``，最后原子发布 ``report.yaml`` 与 ``manifest.yaml``。

    输入要求：
      - ``suite_source`` 与 ``recipe_sources`` 中的源文件路径均须存在可读。

    边界情况与失败方式：
      - 若 ``output_dir`` 已存在且非空，同时 ``overwrite=False``，抛出 ``FileExistsError``。
      - 若任一源配方文件不存在，抛出 ``FileNotFoundError``。
    """
    raise NotImplementedError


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
    raise NotImplementedError


def load_diagnostic_trace(path: Path) -> DiagnosticBundle:
    """Load a diagnostic JSON file previously written by ``write_diagnostic_trace``.

    职责：
      反序列化诊断轨迹文件并还原为强类型 ``DiagnosticBundle``（含 ``scene_paths``、
      ``recipes`` 与强类型 ``traces``）。

    边界情况与失败方式：
      - 文件不存在时抛出 ``FileNotFoundError``。
      - JSON 语法损坏或缺少必需字段/枚举值非法时抛出 ``ValueError``。
    """
    raise NotImplementedError
