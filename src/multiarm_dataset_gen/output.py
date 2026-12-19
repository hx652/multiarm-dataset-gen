"""Atomic writers for problems, manifest, audit report, provenance snapshots, and diagnostic traces.

职责：
  统一管理所有落盘行为，确保：
    1. 所有文件采用同目录 ``.tmp`` + ``os.replace`` 原子写，不留半截脏文件；
    2. 正式 ``Problem`` 落盘后经 ``multiarm_world.load_problem`` 回环自检；
    3. ``write_dataset`` 默认拒绝覆盖已有非空输出目录，仅在显式 ``overwrite=True`` 时覆写。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import multiarm_world as mw

from .score import AuditReport
from .trace import SampleTrace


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
    """Atomically write a ``mw.Problem`` YAML file and verify via round-trip reload.

    职责：
      先通过 ``mw.save_problem`` 写入同目录临时文件，经 ``os.replace`` 原子替换到
      ``path``，再调用 ``mw.load_problem(path)`` 完成官方加载器回环自检。

    输入要求：
      - ``path`` 为目标文件路径（父目录不存在时自动创建）。
      - ``problem.scene`` 为规范化绝对路径。

    边界情况与失败方式：
      - 写盘失败或回环自检抛出 ``mw.FormatError`` 时清理临时文件并向上抛出异常，
        不遗留半成品文件。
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
    """Atomically write `manifest.yaml`, `report.yaml`, and provenance snapshots to `output_dir`.

    职责：
      将发卷清单、体检报告、版本元数据与运行时配方快照（``provenance/suite.yaml``、
      ``provenance/recipes/<scene_id>.yaml``、``provenance/metadata.yaml``）原子写入
      ``output_dir``。

    输入要求：
      - ``suite_source`` 与 ``recipe_sources`` 中的源文件路径均须存在可读。

    边界情况与失败方式：
      - 若 ``output_dir`` 已存在且非空，同时 ``overwrite=False``，抛出 ``FileExistsError``。
      - 若任一源配方文件不存在，抛出 ``FileNotFoundError``。
    """
    raise NotImplementedError


def write_diagnostic_trace(traces: Sequence[SampleTrace], path: Path) -> None:
    """Atomically serialize a sequence of ``SampleTrace`` objects to a diagnostic JSON file.

    职责：
      供 ``dry-run --trace-out`` 与 ``run --save-trace`` 写出诊断轨迹，供 ``view --mode diagnostic``
      与离线排障读取。

    输入要求：
      - ``path`` 为目标文件路径（父目录不存在时自动创建）。

    边界情况与失败方式：
      - ``traces`` 为空序列时写出合法空列表 JSON。
      - 写入失败时清理临时文件并抛出 ``OSError``。
    """
    raise NotImplementedError


def load_diagnostic_trace(path: Path) -> list[SampleTrace]:
    """Load a diagnostic JSON file previously written by ``write_diagnostic_trace``.

    职责：
      反序列化诊断轨迹文件并还原为强类型 ``list[SampleTrace]``（含枚举与元组字段）。

    边界情况与失败方式：
      - 文件不存在时抛出 ``FileNotFoundError``。
      - JSON 语法损坏或缺少必需字段/枚举值非法时抛出 ``ValueError``。
    """
    raise NotImplementedError
