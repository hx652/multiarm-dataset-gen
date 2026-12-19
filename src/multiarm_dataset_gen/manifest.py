"""Standalone strict loader for dataset `manifest.yaml` index entries.

职责：
  为消费者侧校验器（``verify.py``）与只读查看器（``view.py``）等提供统一的
  ``manifest.yaml`` 索引解析与安全边界检查，绝不导入 ``config.py``、``output.py``、
  ``generate.py``、``score.py`` 或 ``trace.py``，保持消费者侧独立性。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ManifestEntryRef:
    """Validated index entry parsed from a dataset `manifest.yaml`."""

    sample_id: str
    problem_rel_path: str
    problem_path: Path
    scene_id: str = ""
    tier: str = ""
    split: str = ""


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys and unhashable keys."""


def _construct_strict_mapping(
    loader: _StrictSafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ValueError(f"Unhashable YAML mapping key: {key!r}") from exc
        if duplicate:
            raise ValueError(f"Duplicate YAML mapping key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_strict_mapping,
)


def _read_optional_str(entry: dict[Any, Any], field_name: str, idx: int) -> str:
    value = entry.get(field_name, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(
            f"Manifest entry #{idx} field {field_name!r} must be a string if provided."
        )
    return value


def load_manifest_entries(manifest_path: Path) -> tuple[ManifestEntryRef, ...]:
    """Load and strictly validate entries from a dataset `manifest.yaml`.

    职责：
      解析 ``manifest.yaml``，校验 YAML 严格性、版本、条目结构、``sample_id`` 唯一性
      与 ``problem`` 相对路径防越界（含符号链接逃逸），返回按原顺序排列的
      ``ManifestEntryRef`` 元组。本函数不要求目标 ``problem`` 文件已经存在，
      以便 ``verify_dataset`` 等调用方逐条报告缺失文件。

    输入要求：
      - ``manifest_path`` 指向 UTF-8 编码的 ``manifest.yaml`` 文件；
        ``problem`` 路径相对 ``manifest_path.parent`` 解析。

    边界情况与失败方式：
      - ``manifest_path`` 不存在时抛出 ``FileNotFoundError``。
      - 读取失败、YAML 语法错误、重复/不可哈希键、``manifest_version != "1.0"``、
        空或非法 ``entries``、空或重复 ``sample_id``、绝对路径/``..`` 越界或
        符号链接逃逸时抛出 ``ValueError``。
    """
    path = Path(manifest_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"Failed to read manifest file '{path}': {exc}") from exc

    try:
        data = yaml.load(raw_text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in manifest '{path}': {exc}") from exc

    # Top-level structure and schema version validation.
    if not isinstance(data, dict):
        raise ValueError(f"Manifest '{path}' must be a YAML mapping.")

    version = data.get("manifest_version")
    if version != "1.0":
        raise ValueError(
            f"Unsupported manifest_version {version!r} in '{path}' (expected '1.0')."
        )

    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest '{path}' must contain a non-empty list 'entries'.")

    dataset_root = path.parent
    resolved_root = dataset_root.resolve()
    seen_sample_ids: set[str] = set()
    parsed: list[ManifestEntryRef] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} must be a mapping.")

        sample_id = entry.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Manifest entry #{idx} must have a non-empty string 'sample_id'.")
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in manifest '{path}'.")
        seen_sample_ids.add(sample_id)

        rel_problem = entry.get("problem")
        if not isinstance(rel_problem, str) or not rel_problem:
            raise ValueError(f"Manifest entry #{idx} must have a non-empty string 'problem'.")
        rel_path = Path(rel_problem)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(
                f"Manifest entry #{idx} problem path must be a relative path inside dataset "
                f"directory, got {rel_problem!r}."
            )
        resolved_problem = (resolved_root / rel_path).resolve()
        if not resolved_problem.is_relative_to(resolved_root):
            raise ValueError(
                f"Manifest entry #{idx} problem path escapes dataset directory: {rel_problem!r}."
            )

        parsed.append(
            ManifestEntryRef(
                sample_id=sample_id,
                problem_rel_path=rel_problem,
                problem_path=dataset_root / rel_path,
                scene_id=_read_optional_str(entry, "scene_id", idx),
                tier=_read_optional_str(entry, "tier", idx),
                split=_read_optional_str(entry, "split", idx),
            )
        )
    return tuple(parsed)
