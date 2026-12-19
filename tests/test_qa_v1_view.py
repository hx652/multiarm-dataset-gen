"""Black-box QA tests for the Viewer refactor (`view.py` and `_view_viser.py`).

Tests are written strictly against the public APIs, docstrings, and behavioral
requirements without reading the implementation bodies of `view.py` or
`_view_viser.py`.

Covers:
- P0-01~04: Re-entrancy / deadlock safety under Viser 1.1.1 synchronous
  `dropdown.value` / `dropdown.options` callbacks (`event.client is None`).
- P1-01: Per-client isolation across two concurrent fake clients.
- P1-04: Strict manifest validation and `problem.sample_id` identity check.
- P1-05: Diagnostic fail-fast on missing scene file, recipe, or region mapping.
- P2-05: Markdown blank-line spacing before `Top colliding objects`.
- P2-06 & P2-07: Distinct 5-bucket point clouds and visibility toggles without
  tearing down `/world`.
- P2-08: `solve_goal_ik` status wording reflects single-arm static check scope.
- P2-10, P3-01, P3-04: Atomic session state on load failure and prev/next
  button disabled states at boundaries.
- P3-09 & P3-10: Collision-mode `add_mesh_simple` with `opacity`, and
  deduplicated missing-mesh warnings surfaced in the UI.
"""

from __future__ import annotations

import json
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from multiarm_dataset_gen._view_viser import (
    MeshAssetCache,
    mount_diagnostic_session,
    mount_recipe_session,
    mount_sample_session,
)
from multiarm_dataset_gen.trace import GoalOutcomeBucket
from multiarm_dataset_gen.view import (
    DiagnosticLayer,
    DiagnosticViewData,
    SampleViewData,
    build_attempt_snapshot,
    load_sample_snapshot,
    prepare_diagnostic_view,
    prepare_recipe_view,
    prepare_sample_view,
    solve_goal_ik,
)
from test_view import (
    REAL_SCENE_PATH,
    _build_small_dataset,
    _reachable_recipe_dict,
    _write_recipe,
)

pytestmark = pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)


# ---------------------------------------------------------------------------
# Lightweight Viser 1.1.1-compatible fake ClientHandle
# ---------------------------------------------------------------------------


@dataclass
class _FakeGuiEvent:
    client: Any
    client_id: int | None
    target: Any


class _FakeGuiHandle:
    """Base handle exposing `visible` and `disabled` and callback registration."""

    def __init__(self, label: str, *, visible: bool = True, disabled: bool = False) -> None:
        self.label = label
        self.visible = visible
        self.disabled = disabled
        self._on_update: list[Callable[[_FakeGuiEvent], Any]] = []
        self._on_click: list[Callable[[_FakeGuiEvent], Any]] = []

    def on_update(self, func: Callable[[_FakeGuiEvent], Any]) -> Callable[[_FakeGuiEvent], Any]:
        self._on_update.append(func)
        return func

    def on_click(self, func: Callable[[_FakeGuiEvent], Any]) -> Callable[[_FakeGuiEvent], Any]:
        self._on_click.append(func)
        return func

    def remove(self) -> None:
        return None


class _FakeInputHandle(_FakeGuiHandle):
    """Mirrors Viser 1.1.1 `_GuiInputHandle.value` synchronous callback semantics."""

    def __init__(
        self,
        label: str,
        initial_value: Any,
        *,
        visible: bool = True,
        disabled: bool = False,
    ) -> None:
        super().__init__(label, visible=visible, disabled=disabled)
        self._value = initial_value

    @property
    def value(self) -> Any:
        return self._value

    @value.setter
    def value(self, new_val: Any) -> None:
        if new_val == self._value:
            return
        self._value = new_val
        event = _FakeGuiEvent(client=None, client_id=None, target=self)
        for cb in list(self._on_update):
            cb(event)

    def simulate_user_value(self, client: _FakeClientHandle, new_val: Any) -> None:
        """Simulate a browser update (`event.client is not None`)."""
        self._value = new_val
        event = _FakeGuiEvent(client=client, client_id=client.client_id, target=self)
        for cb in list(self._on_update):
            cb(event)


class _FakeDropdownHandle(_FakeInputHandle):
    """Mirrors Viser 1.1.1 dropdown `options` setter semantics."""

    def __init__(
        self,
        label: str,
        options: list[str] | tuple[str, ...],
        initial_value: str | None = None,
        *,
        visible: bool = True,
        disabled: bool = False,
    ) -> None:
        opts = tuple(options)
        if not opts:
            raise ValueError("Dropdown options must be non-empty.")
        init = opts[0] if initial_value is None else initial_value
        super().__init__(label, init, visible=visible, disabled=disabled)
        self._options: tuple[str, ...] = opts

    @property
    def options(self) -> tuple[str, ...]:
        return self._options

    @options.setter
    def options(self, new_options: list[str] | tuple[str, ...]) -> None:
        opts = tuple(new_options)
        if not opts:
            raise ValueError("Dropdown options must be non-empty.")
        self._options = opts
        if self._value not in opts:
            # In Viser 1.1.1, this triggers `self.value = opts[0]` synchronously
            # with `GuiEvent(client=None, client_id=None, target=self)`.
            self.value = opts[0]


class _FakeButtonHandle(_FakeGuiHandle):
    def simulate_click(self, client: _FakeClientHandle) -> None:
        event = _FakeGuiEvent(client=client, client_id=client.client_id, target=self)
        for cb in list(self._on_click):
            cb(event)


class _FakeMarkdownHandle(_FakeGuiHandle):
    def __init__(self, content: str, *, visible: bool = True) -> None:
        super().__init__("markdown", visible=visible)
        self.content = content


class _FakeFolderHandle(_FakeGuiHandle):
    def __enter__(self) -> _FakeFolderHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeGuiApi:
    def __init__(self) -> None:
        self.dropdowns: dict[str, _FakeDropdownHandle] = {}
        self.buttons: dict[str, _FakeButtonHandle] = {}
        self.button_groups: dict[str, _FakeInputHandle] = {}
        self.checkboxes: dict[str, _FakeInputHandle] = {}
        self.markdowns: list[_FakeMarkdownHandle] = []
        self.folders: list[_FakeFolderHandle] = []

    def add_folder(
        self,
        label: str,
        expand_by_default: bool = True,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeFolderHandle:
        _ = expand_by_default
        handle = _FakeFolderHandle(label, visible=visible)
        self.folders.append(handle)
        return handle

    def add_dropdown(
        self,
        label: str,
        options: list[str] | tuple[str, ...],
        initial_value: str | None = None,
        disabled: bool = False,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeDropdownHandle:
        handle = _FakeDropdownHandle(
            label,
            options,
            initial_value=initial_value,
            disabled=disabled,
            visible=visible,
        )
        self.dropdowns[label] = handle
        return handle

    def add_button(
        self,
        label: str,
        disabled: bool = False,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeButtonHandle:
        handle = _FakeButtonHandle(label, disabled=disabled, visible=visible)
        self.buttons[label] = handle
        return handle

    def add_button_group(
        self,
        label: str,
        options: list[str] | tuple[str, ...],
        initial_value: str | None = None,
        disabled: bool = False,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeInputHandle:
        opts = tuple(options)
        init = opts[0] if initial_value is None else initial_value
        handle = _FakeInputHandle(label, init, disabled=disabled, visible=visible)
        self.button_groups[label] = handle
        return handle

    def add_checkbox(
        self,
        label: str,
        initial_value: bool = False,
        disabled: bool = False,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeInputHandle:
        handle = _FakeInputHandle(label, initial_value, disabled=disabled, visible=visible)
        self.checkboxes[label] = handle
        return handle

    def add_markdown(
        self,
        content: str,
        visible: bool = True,
        **_kwargs: Any,
    ) -> _FakeMarkdownHandle:
        handle = _FakeMarkdownHandle(content, visible=visible)
        self.markdowns.append(handle)
        return handle


@dataclass
class _FakeSceneNode:
    name: str
    kind: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    visible: bool = True

    def remove(self) -> None:
        return None


class _FakeSceneApi:
    def __init__(self) -> None:
        self.nodes: dict[str, _FakeSceneNode] = {}
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.removed_names: list[str] = []

    def _add(self, kind: str, name: str, **kwargs: Any) -> _FakeSceneNode:
        visible = bool(kwargs.get("visible", True))
        node = _FakeSceneNode(name=name, kind=kind, kwargs=kwargs, visible=visible)
        self.nodes[name] = node
        self.calls.append((kind, name, kwargs))
        return node

    def add_grid(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("grid", name, **kwargs)

    def add_box(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("box", name, **kwargs)

    def add_icosphere(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("icosphere", name, **kwargs)

    def add_cylinder(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("cylinder", name, **kwargs)

    def add_mesh_trimesh(self, name: str, *args: Any, **kwargs: Any) -> _FakeSceneNode:
        data = dict(kwargs)
        if args:
            data["mesh"] = args[0]
        return self._add("mesh_trimesh", name, **data)

    def add_mesh_simple(self, name: str, *args: Any, **kwargs: Any) -> _FakeSceneNode:
        _ = args
        return self._add("mesh_simple", name, **kwargs)

    def add_line_segments(self, name: str, *args: Any, **kwargs: Any) -> _FakeSceneNode:
        _ = args
        return self._add("line_segments", name, **kwargs)

    def add_frame(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("frame", name, **kwargs)

    def add_label(self, name: str, **kwargs: Any) -> _FakeSceneNode:
        return self._add("label", name, **kwargs)

    def add_point_cloud(self, name: str, *args: Any, **kwargs: Any) -> _FakeSceneNode:
        _ = args
        return self._add("point_cloud", name, **kwargs)

    def remove_by_name(self, name: str) -> None:
        self.removed_names.append(name)
        prefix = name.rstrip("/") + "/"
        for key in list(self.nodes):
            if key == name or key.startswith(prefix):
                del self.nodes[key]

    def reset(self) -> None:
        self.nodes.clear()


@dataclass
class _FakeCameraHandle:
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    look_at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    fov: float = 0.8
    up_direction: tuple[float, float, float] = (0.0, 0.0, 1.0)


class _FakeClientHandle:
    def __init__(self, client_id: int = 1) -> None:
        self.client_id = client_id
        self.gui = _FakeGuiApi()
        self.scene = _FakeSceneApi()
        self.camera = _FakeCameraHandle()

    @contextmanager
    def atomic(self) -> Iterator[None]:
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_without_deadlock(fn: Callable[[], None], timeout: float = 5.0) -> None:
    """Run a UI action in a background thread and fail if it hangs/deadlocks."""
    error: list[BaseException] = []

    def _target() -> None:
        try:
            fn()
        except BaseException as exc:  # pragma: no cover - surfaced below
            error.append(exc)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        pytest.fail(f"UI interaction deadlocked (did not finish within {timeout:.1f}s).")
    if error:
        raise error[0]


def _find_dropdown(gui: _FakeGuiApi, keyword: str) -> _FakeDropdownHandle:
    kw = keyword.lower()
    for label, handle in gui.dropdowns.items():
        if kw in label.lower():
            return handle
    raise KeyError(f"No dropdown matching {keyword!r} in {list(gui.dropdowns)}")


def _find_button(gui: _FakeGuiApi, keyword: str) -> _FakeButtonHandle:
    kw = keyword.lower()
    for label, handle in gui.buttons.items():
        if kw in label.lower():
            return handle
    raise KeyError(f"No button matching {keyword!r} in {list(gui.buttons)}")


def _find_selector(gui: _FakeGuiApi, keyword: str) -> _FakeInputHandle:
    kw = keyword.lower()
    for label, handle in gui.button_groups.items():
        if kw in label.lower():
            return handle
    for label, handle in gui.dropdowns.items():
        if kw in label.lower():
            return handle
    raise KeyError(
        f"No selector matching {keyword!r} in "
        f"button_groups={list(gui.button_groups)}, dropdowns={list(gui.dropdowns)}"
    )


def _find_checkbox(gui: _FakeGuiApi, keyword: str) -> _FakeInputHandle:
    kw = keyword.lower()
    for label, handle in gui.checkboxes.items():
        if kw in label.lower():
            return handle
    raise KeyError(f"No checkbox matching {keyword!r} in {list(gui.checkboxes)}")


def _all_markdown_text(gui: _FakeGuiApi) -> str:
    return "\n\n".join(m.content for m in gui.markdowns)


def _write_synthetic_diagnostic_bundle(
    path: Path,
    *,
    scene_path: Path = REAL_SCENE_PATH,
    include_recipe: bool = True,
    region_id: str = "arm_a_zone",
    include_all_five_buckets: bool = True,
    multi_attempt: bool = False,
) -> Path:
    recipe = _reachable_recipe_dict(with_obstacles=False)
    nominal_q = [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0]

    def _goal_trial(
        attempt_idx: int,
        retry_idx: int,
        bucket: GoalOutcomeBucket,
        xyz: list[float],
        *,
        colliding_object_id: str | None = None,
        colliding_neighbor_arm_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "attempt_idx": attempt_idx,
            "arm_id": "arm_a",
            "goal_idx": 0,
            "retry_idx": retry_idx,
            "region_id": region_id,
            "local_xyz_m": xyz,
            "world_xyz_m": xyz,
            "world_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "bucket": bucket.value,
            "colliding_object_id": colliding_object_id,
            "colliding_neighbor_arm_id": colliding_neighbor_arm_id,
            "ik_solution_count": 0 if bucket == GoalOutcomeBucket.IK_NO_SOLUTION else 1,
            "feasible_ik_count": 1 if bucket == GoalOutcomeBucket.PASSED else 0,
        }

    goals_attempt_0: list[dict[str, Any]]
    if include_all_five_buckets:
        goals_attempt_0 = [
            _goal_trial(0, 0, GoalOutcomeBucket.PASSED, [-0.10, -0.20, 1.15]),
            _goal_trial(0, 1, GoalOutcomeBucket.IK_NO_SOLUTION, [-0.11, -0.21, 1.16]),
            _goal_trial(
                0,
                2,
                GoalOutcomeBucket.STATIC_ENV_COLLISION,
                [-0.12, -0.22, 1.17],
                colliding_object_id="table",
            ),
            _goal_trial(0, 3, GoalOutcomeBucket.SELF_COLLISION, [-0.13, -0.23, 1.18]),
            _goal_trial(
                0,
                4,
                GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION,
                [-0.14, -0.24, 1.19],
                colliding_neighbor_arm_id="arm_b",
            ),
        ]
    else:
        goals_attempt_0 = [_goal_trial(0, 0, GoalOutcomeBucket.PASSED, [-0.10, -0.20, 1.15])]

    def _make_trial(
        attempt_idx: int, succeeded: bool, goals: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return {
            "attempt_idx": attempt_idx,
            "succeeded": succeeded,
            "rejection_reason": None if succeeded else "goal_budget_exhausted",
            "obstacle_placement_retries": 0,
            "initial_q_retries": 0,
            "failed_arm_id": None if succeeded else "arm_a",
            "failed_goal_idx": None if succeeded else 0,
            "pose_overrides_objects": {},
            "extra_obstacles": [],
            "initial_q": {"arm_a": nominal_q, "arm_b": nominal_q},
            "goal_trials": goals,
        }

    traces: list[dict[str, Any]]
    if multi_attempt:
        traces = [
            {
                "sample_id": "sample_many_attempts",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 0,
                "arm_region_sequences": {"arm_a": [region_id], "arm_b": ["arm_b_zone"]},
                "outcome": "accepted",
                "accepted_attempt": 2,
                "world_trials": [
                    _make_trial(0, False, goals_attempt_0),
                    _make_trial(1, False, goals_attempt_0[:2]),
                    _make_trial(2, True, goals_attempt_0[:1]),
                ],
                "obstacles": [],
                "alternating_start_phases": {},
            },
            {
                "sample_id": "sample_one_attempt",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 1,
                "obstacle_count": 0,
                "arm_region_sequences": {"arm_a": [region_id], "arm_b": ["arm_b_zone"]},
                "outcome": "accepted",
                "accepted_attempt": 0,
                "world_trials": [_make_trial(0, True, goals_attempt_0[:1])],
                "obstacles": [],
                "alternating_start_phases": {},
            },
        ]
    else:
        traces = [
            {
                "sample_id": "sample_000",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 0,
                "arm_region_sequences": {"arm_a": [region_id], "arm_b": ["arm_b_zone"]},
                "outcome": "accepted",
                "accepted_attempt": 0,
                "world_trials": [_make_trial(0, True, goals_attempt_0)],
                "obstacles": [],
                "alternating_start_phases": {},
            }
        ]

    bundle = {
        "format_version": "1.0",
        "scene_paths": {"tabletop_divider_mesh": str(scene_path)},
        "recipes": {"tabletop_divider_mesh": recipe} if include_recipe else {},
        "traces": traces,
    }
    path.write_text(json.dumps(bundle), encoding="utf-8")
    return path


def _write_minimal_problem(path: Path, sample_id: str) -> Path:
    data = {
        "format_version": "1.0",
        "sample_id": sample_id,
        "scene": str(REAL_SCENE_PATH),
        "arms": [
            {
                "id": "arm_a",
                "initial_q": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                "goals": [
                    {
                        "pose": {
                            "xyz": [-0.14, -0.23, 1.18],
                            "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                        }
                    }
                ],
            },
            {
                "id": "arm_b",
                "initial_q": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                "goals": [
                    {
                        "pose": {
                            "xyz": [-0.14, 0.45, 1.18],
                            "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                        }
                    }
                ],
            },
        ],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. P0-01~04: Re-entrancy / no deadlock & no double-load
# ---------------------------------------------------------------------------


def test_p0_sample_next_prev_no_deadlock_or_double_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    data = prepare_sample_view(dataset_dir)
    assert len(data.entries) >= 2

    load_calls: list[str] = []
    real_loader = load_sample_snapshot

    def _counting_loader(entry: Any) -> Any:
        load_calls.append(entry.sample_id)
        return real_loader(entry)

    monkeypatch.setattr("multiarm_dataset_gen._view_viser.load_sample_snapshot", _counting_loader)

    client = _FakeClientHandle(client_id=1)
    mount_sample_session(client, data)
    load_calls.clear()

    next_btn = _find_button(client.gui, "next")
    prev_btn = _find_button(client.gui, "prev")
    sample_dd = _find_dropdown(client.gui, "sample")

    _run_without_deadlock(lambda: next_btn.simulate_click(client))
    assert sample_dd.value == sample_dd.options[1]
    assert len(load_calls) == 1, f"Expected single load on Next, got {load_calls}"

    load_calls.clear()
    _run_without_deadlock(lambda: prev_btn.simulate_click(client))
    assert sample_dd.value == sample_dd.options[0]
    assert len(load_calls) == 1, f"Expected single load on Previous, got {load_calls}"


def test_p0_sample_ik_then_switch_arm_and_sample_dropdown_no_deadlock(tmp_path: Path) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    data = prepare_sample_view(dataset_dir)
    client = _FakeClientHandle(client_id=1)
    mount_sample_session(client, data)

    sample_dd = _find_dropdown(client.gui, "sample")
    arm_dd = _find_dropdown(client.gui, "arm")
    goal_dd = _find_dropdown(client.gui, "goal")

    non_default_goal = next(opt for opt in goal_dd.options if opt != "initial_q")
    _run_without_deadlock(lambda: goal_dd.simulate_user_value(client, non_default_goal))

    other_arm = next(opt for opt in arm_dd.options if opt != arm_dd.value)
    _run_without_deadlock(lambda: arm_dd.simulate_user_value(client, other_arm))

    # Switch sample directly via dropdown while on non-default arm/goal
    _run_without_deadlock(lambda: sample_dd.simulate_user_value(client, sample_dd.options[1]))
    assert sample_dd.value == sample_dd.options[1]


def test_p0_diagnostic_attempt_switch_fewer_attempts_no_deadlock(tmp_path: Path) -> None:
    trace_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "trace_multi_attempt.json",
        multi_attempt=True,
    )
    data = prepare_diagnostic_view(trace_path)
    client = _FakeClientHandle(client_id=1)
    mount_diagnostic_session(client, data, initial_layer=DiagnosticLayer.SAMPLE_ATTEMPT)

    sample_dd = _find_dropdown(client.gui, "sample")
    attempt_dd = _find_dropdown(client.gui, "attempt")

    # Select sample with 3 attempts (0, 1, 2) and move to attempt 2
    many_opt = next(opt for opt in sample_dd.options if "sample_many_attempts" in opt)
    _run_without_deadlock(lambda: sample_dd.simulate_user_value(client, many_opt))
    assert len(attempt_dd.options) == 3
    _run_without_deadlock(lambda: attempt_dd.simulate_user_value(client, attempt_dd.options[-1]))

    # Switch to sample with only 1 attempt (0) — forces options shrink + sync callback
    one_opt = next(opt for opt in sample_dd.options if "sample_one_attempt" in opt)
    _run_without_deadlock(lambda: sample_dd.simulate_user_value(client, one_opt))
    assert len(attempt_dd.options) == 1


# ---------------------------------------------------------------------------
# 2. P1-01: Per-client isolation
# ---------------------------------------------------------------------------


def test_p1_per_client_isolation_sample_diagnostic_and_recipe(tmp_path: Path) -> None:
    recipe_path, dataset_dir, trace_path = _build_small_dataset(tmp_path)

    # Sample view isolation
    sample_data = prepare_sample_view(dataset_dir)
    client_a = _FakeClientHandle(client_id=1)
    client_b = _FakeClientHandle(client_id=2)
    mount_sample_session(client_a, sample_data)
    mount_sample_session(client_b, sample_data)

    sample_dd_a = _find_dropdown(client_a.gui, "sample")
    sample_dd_b = _find_dropdown(client_b.gui, "sample")
    geom_a = _find_selector(client_a.gui, "geom")
    geom_b = _find_selector(client_b.gui, "geom")

    initial_b_sample = sample_dd_b.value
    initial_b_geom = geom_b.value

    _run_without_deadlock(lambda: sample_dd_a.simulate_user_value(client_a, sample_dd_a.options[1]))
    _run_without_deadlock(lambda: geom_a.simulate_user_value(client_a, "collision"))

    assert sample_dd_b.value == initial_b_sample
    assert geom_b.value == initial_b_geom

    # Diagnostic view isolation
    diag_data = prepare_diagnostic_view(trace_path)
    diag_a = _FakeClientHandle(client_id=10)
    diag_b = _FakeClientHandle(client_id=20)
    mount_diagnostic_session(diag_a, diag_data, initial_layer=DiagnosticLayer.REGION_AGGREGATED)
    mount_diagnostic_session(diag_b, diag_data, initial_layer=DiagnosticLayer.REGION_AGGREGATED)

    layer_a = _find_selector(diag_a.gui, "layer")
    layer_b = _find_selector(diag_b.gui, "layer")
    b_layer_initial = layer_b.value
    _run_without_deadlock(
        lambda: layer_a.simulate_user_value(diag_a, DiagnosticLayer.SAMPLE_ATTEMPT.value)
    )
    assert layer_b.value == b_layer_initial

    # Recipe view isolation
    recipe_data = prepare_recipe_view(recipe_path)
    rec_a = _FakeClientHandle(client_id=30)
    rec_b = _FakeClientHandle(client_id=40)
    mount_recipe_session(rec_a, recipe_data)
    mount_recipe_session(rec_b, recipe_data)

    rec_geom_a = _find_selector(rec_a.gui, "geom")
    rec_geom_b = _find_selector(rec_b.gui, "geom")
    b_rec_geom_initial = rec_geom_b.value
    _run_without_deadlock(lambda: rec_geom_a.simulate_user_value(rec_a, "collision"))
    assert rec_geom_b.value == b_rec_geom_initial


# ---------------------------------------------------------------------------
# 3. P1-04: Strict manifest & identity check
# ---------------------------------------------------------------------------


def test_p1_04_prepare_sample_view_rejects_invalid_manifests(tmp_path: Path) -> None:
    def _case_dir(name: str, manifest_text: str) -> Path:
        case = tmp_path / name
        case.mkdir()
        _write_minimal_problem(case / "p0.yaml", "s0")
        manifest = case / "manifest.yaml"
        manifest.write_text(manifest_text, encoding="utf-8")
        return manifest

    # Duplicate YAML keys
    dup_key_manifest = _case_dir(
        "dup_key",
        'manifest_version: "1.0"\n'
        'manifest_version: "1.0"\n'
        "entries:\n"
        "  - sample_id: s0\n"
        "    problem: p0.yaml\n",
    )
    with pytest.raises(ValueError):
        prepare_sample_view(dup_key_manifest)

    # Wrong version
    wrong_ver_manifest = _case_dir(
        "wrong_ver",
        yaml.safe_dump(
            {"manifest_version": "2.0", "entries": [{"sample_id": "s0", "problem": "p0.yaml"}]},
            sort_keys=False,
        ),
    )
    with pytest.raises(ValueError):
        prepare_sample_view(wrong_ver_manifest)

    # Path escape via '..'
    escape_manifest = _case_dir(
        "escape",
        yaml.safe_dump(
            {"manifest_version": "1.0", "entries": [{"sample_id": "s0", "problem": "../p0.yaml"}]},
            sort_keys=False,
        ),
    )
    with pytest.raises(ValueError):
        prepare_sample_view(escape_manifest)

    # Duplicate sample_id
    dup_id_manifest = _case_dir(
        "dup_id",
        yaml.safe_dump(
            {
                "manifest_version": "1.0",
                "entries": [
                    {"sample_id": "s0", "problem": "p0.yaml"},
                    {"sample_id": "s0", "problem": "p0.yaml"},
                ],
            },
            sort_keys=False,
        ),
    )
    with pytest.raises(ValueError):
        prepare_sample_view(dup_id_manifest)


def test_p1_04_load_sample_snapshot_rejects_mismatched_sample_id(tmp_path: Path) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    real_data = prepare_sample_view(dataset_dir)
    real_problem = real_data.entries[0].problem_path

    case_dir = tmp_path / "mismatch"
    case_dir.mkdir()
    copied_problem = case_dir / "p0.yaml"
    copied_problem.write_text(real_problem.read_text(encoding="utf-8"), encoding="utf-8")

    manifest = case_dir / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "manifest_version": "1.0",
                "entries": [{"sample_id": "wrong_expected_id", "problem": "p0.yaml"}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    sample_data = prepare_sample_view(manifest)
    with pytest.raises(ValueError, match="sample_id|mismatch|wrong_expected_id"):
        load_sample_snapshot(sample_data.entries[0])


# ---------------------------------------------------------------------------
# 4. P1-05: Diagnostic fail-fast
# ---------------------------------------------------------------------------


def test_p1_05_prepare_diagnostic_view_fails_fast(tmp_path: Path) -> None:
    # Missing referenced base scene file
    missing_scene_trace = _write_synthetic_diagnostic_bundle(
        tmp_path / "missing_scene.json",
        scene_path=tmp_path / "does_not_exist_scene.yaml",
    )
    with pytest.raises(FileNotFoundError):
        prepare_diagnostic_view(missing_scene_trace)

    # Missing recipe entry
    missing_recipe_trace = _write_synthetic_diagnostic_bundle(
        tmp_path / "missing_recipe.json",
        include_recipe=False,
    )
    with pytest.raises(ValueError):
        prepare_diagnostic_view(missing_recipe_trace)

    # Unknown region mapping (must not silently fall back to gt.world_xyz_m)
    bad_region_trace = _write_synthetic_diagnostic_bundle(
        tmp_path / "bad_region.json",
        region_id="nonexistent_region",
    )
    with pytest.raises(ValueError):
        prepare_diagnostic_view(bad_region_trace)


# ---------------------------------------------------------------------------
# 5. P2-06 & P2-07: 5-bucket point clouds & visibility toggles
# ---------------------------------------------------------------------------


def test_p2_06_and_07_five_bucket_clouds_and_visibility_toggles(tmp_path: Path) -> None:
    trace_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "five_buckets.json",
        include_all_five_buckets=True,
    )
    diag = prepare_diagnostic_view(trace_path)
    assert isinstance(diag, DiagnosticViewData)
    assert len(diag.region_clouds) == 1

    cloud = diag.region_clouds[0]
    for bucket in GoalOutcomeBucket:
        assert bucket in cloud.points_by_bucket
        assert cloud.points_by_bucket[bucket].shape == (1, 3)

    assert len(cloud.passed_points_world) == 1
    assert len(cloud.failed_points_world) == 4

    snap = build_attempt_snapshot(diag, "sample_000", 0)
    for bucket in GoalOutcomeBucket:
        assert bucket in snap.points_by_bucket
        assert snap.points_by_bucket[bucket].shape == (1, 3)
    assert len(snap.passed_points_world) == 1
    assert len(snap.failed_points_world) == 4

    # Toggle visibility checkboxes without removing /world
    client = _FakeClientHandle(client_id=1)
    mount_diagnostic_session(client, diag, initial_layer=DiagnosticLayer.REGION_AGGREGATED)
    client.scene.removed_names.clear()

    show_passed = _find_checkbox(client.gui, "passed")
    show_failed = _find_checkbox(client.gui, "failed")

    _run_without_deadlock(lambda: show_passed.simulate_user_value(client, False))
    _run_without_deadlock(lambda: show_failed.simulate_user_value(client, False))
    assert "/world" not in client.scene.removed_names

    _run_without_deadlock(lambda: show_passed.simulate_user_value(client, True))
    _run_without_deadlock(lambda: show_failed.simulate_user_value(client, True))
    assert "/world" not in client.scene.removed_names


# ---------------------------------------------------------------------------
# 6. P2-08: IK status wording
# ---------------------------------------------------------------------------


def test_p2_08_solve_goal_ik_status_states_single_arm_static_scope(tmp_path: Path) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    sample_data = prepare_sample_view(dataset_dir)
    snap = load_sample_snapshot(sample_data.entries[0])
    query = snap.world.create_query()
    arm_a_task = next(a for a in snap.problem.arms if a.id == "arm_a")
    arm_a_ref_q = np.asarray(arm_a_task.initial_q, dtype=float)

    q_sol, status = solve_goal_ik(
        snap.world,
        query,
        "arm_a",
        snap.goal_poses_world["arm_a"][0],
        arm_a_ref_q,
    )
    assert q_sol is not None
    lower = status.lower()
    assert "single-arm" in lower or "single arm" in lower
    assert "static" in lower
    assert "inter-arm" in lower or "multi-arm" in lower


# ---------------------------------------------------------------------------
# 7. P2-10, P3-01, P3-04: Atomic state on failure + disabled prev/next
# ---------------------------------------------------------------------------


def test_p2_10_p3_01_p3_04_atomic_failure_and_boundary_buttons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    data = prepare_sample_view(dataset_dir)
    assert isinstance(data, SampleViewData)
    assert len(data.entries) == 2

    real_loader = load_sample_snapshot
    failing_id = data.entries[1].sample_id

    def _flaky_loader(entry: Any) -> Any:
        if entry.sample_id == failing_id:
            raise ValueError("synthetic load failure for sample B")
        return real_loader(entry)

    client = _FakeClientHandle(client_id=1)
    mount_sample_session(client, data)

    sample_dd = _find_dropdown(client.gui, "sample")
    prev_btn = _find_button(client.gui, "prev")
    next_btn = _find_button(client.gui, "next")

    # At index 0: Previous disabled, Next enabled
    assert prev_btn.disabled is True
    assert next_btn.disabled is False

    # Move to index 1 first to verify last-index button state
    _run_without_deadlock(lambda: next_btn.simulate_click(client))
    assert prev_btn.disabled is False
    assert next_btn.disabled is True

    # Move back to index 0, then inject failure on sample B
    _run_without_deadlock(lambda: prev_btn.simulate_click(client))
    first_opt = sample_dd.value
    monkeypatch.setattr("multiarm_dataset_gen._view_viser.load_sample_snapshot", _flaky_loader)

    _run_without_deadlock(lambda: next_btn.simulate_click(client))
    # Atomic rollback: stays on A and surfaces error in markdown
    assert sample_dd.value == first_opt
    assert prev_btn.disabled is True
    assert next_btn.disabled is False
    md = _all_markdown_text(client.gui).lower()
    assert "error" in md or "failed" in md or "synthetic load failure" in md


# ---------------------------------------------------------------------------
# 8. P2-05: Markdown spacing before `Top colliding objects`
# ---------------------------------------------------------------------------


def test_p2_05_diagnostic_markdown_blank_line_before_top_colliding_objects(tmp_path: Path) -> None:
    trace_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "diag_md.json",
        include_all_five_buckets=True,
    )
    diag = prepare_diagnostic_view(trace_path)
    client = _FakeClientHandle(client_id=1)
    mount_diagnostic_session(client, diag, initial_layer=DiagnosticLayer.REGION_AGGREGATED)

    md = _all_markdown_text(client.gui)
    lines = md.splitlines()
    matching = [i for i, line in enumerate(lines) if "top colliding objects" in line.lower()]
    assert matching, f"Expected 'Top colliding objects' heading in markdown:\n{md}"
    idx = matching[0]
    assert idx > 0 and lines[idx - 1].strip() == "", (
        f"Expected blank line before 'Top colliding objects', got line {idx - 1}: "
        f"{lines[idx - 1]!r}\nFull markdown:\n{md}"
    )


# ---------------------------------------------------------------------------
# 9. P3-09 & P3-10: Collision-mode add_mesh_simple opacity + missing mesh warn
# ---------------------------------------------------------------------------


def test_p3_09_collision_mode_uses_add_mesh_simple_with_opacity(tmp_path: Path) -> None:
    recipe_path = _write_recipe(tmp_path / "recipe.yaml", with_obstacles=True)
    recipe_data = prepare_recipe_view(recipe_path)
    client = _FakeClientHandle(client_id=1)
    mount_recipe_session(client, recipe_data)

    geom_group = _find_selector(client.gui, "geom")
    client.scene.calls.clear()
    _run_without_deadlock(lambda: geom_group.simulate_user_value(client, "collision"))

    simple_calls = [c for c in client.scene.calls if c[0] == "mesh_simple"]
    assert simple_calls, "Expected add_mesh_simple calls in collision mode."
    assert any(
        isinstance(kwargs.get("opacity"), float) and 0.0 < float(kwargs["opacity"]) < 1.0
        for _, _, kwargs in simple_calls
    ), "Expected at least one collision add_mesh_simple call with 0 < opacity < 1."


def _write_mesh_free_scene_copy(path: Path) -> Path:
    """Create a valid scene YAML with relative robot paths and no mesh shapes."""
    import os

    raw = yaml.safe_load(REAL_SCENE_PATH.read_text(encoding="utf-8"))
    for arm in raw["arms"]:
        abs_robot = (REAL_SCENE_PATH.parent / arm["robot"]).resolve()
        arm["robot"] = os.path.relpath(abs_robot, start=path.parent)
    raw["objects"] = [
        obj
        for obj in raw["objects"]
        if not any(s.get("type") == "mesh" for s in obj.get("shapes", []))
    ]
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_p3_10_missing_mesh_warns_once_and_does_not_leak_across_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trimesh

    real_load = trimesh.load

    def _fail_chamfered_mesh(file_obj: Any, *args: Any, **kwargs: Any) -> Any:
        if "chamfered_prism.stl" in str(file_obj):
            raise FileNotFoundError(f"simulated missing mesh: {file_obj}")
        return real_load(file_obj, *args, **kwargs)

    monkeypatch.setattr(trimesh, "load", _fail_chamfered_mesh)

    cache = MeshAssetCache()

    # (a) Render a scene that actually references chamfered_prism.stl (divider_b & divider_d).
    recipe_with_mesh_path = _write_recipe(tmp_path / "recipe_mesh.yaml", with_obstacles=False)
    recipe_with_mesh = prepare_recipe_view(recipe_with_mesh_path)
    client_missing = _FakeClientHandle(client_id=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mount_recipe_session(client_missing, recipe_with_mesh, asset_cache=cache)

    mesh_warnings = [w for w in caught if "chamfered_prism.stl" in str(w.message)]
    assert len(mesh_warnings) == 1, (
        f"Expected deduplicated single warning for chamfered_prism.stl, got {len(mesh_warnings)}"
    )
    assert "chamfered_prism.stl" in _all_markdown_text(client_missing.gui)

    # (b) A separate valid session sharing the same cache must NOT leak that warning.
    valid_scene_path = _write_mesh_free_scene_copy(tmp_path / "scene_no_mesh.yaml")
    valid_recipe_dict = _reachable_recipe_dict(with_obstacles=False)
    valid_recipe_dict["scene"] = str(valid_scene_path)
    valid_recipe_path = tmp_path / "recipe_valid.yaml"
    valid_recipe_path.write_text(
        yaml.safe_dump(valid_recipe_dict, sort_keys=False), encoding="utf-8"
    )
    valid_recipe = prepare_recipe_view(valid_recipe_path)

    client_valid = _FakeClientHandle(client_id=2)
    mount_recipe_session(client_valid, valid_recipe, asset_cache=cache)
    assert "chamfered_prism.stl" not in _all_markdown_text(client_valid.gui)


# ---------------------------------------------------------------------------
# 10. Astra review regressions — P1-04, P1-05, P1-06
# ---------------------------------------------------------------------------


def test_p1_04_sample_session_mounts_with_error_banner_when_sample_0_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, dataset_dir, _ = _build_small_dataset(tmp_path)
    data = prepare_sample_view(dataset_dir)
    assert len(data.entries) >= 2

    real_loader = load_sample_snapshot
    first_id = data.entries[0].sample_id

    def _fail_first(entry: Any) -> Any:
        if entry.sample_id == first_id:
            raise ValueError("synthetic failure loading sample 0")
        return real_loader(entry)

    monkeypatch.setattr("multiarm_dataset_gen._view_viser.load_sample_snapshot", _fail_first)

    client = _FakeClientHandle(client_id=1)
    # Must mount cleanly rather than crashing on sample 0
    mount_sample_session(client, data)

    md = _all_markdown_text(client.gui).lower()
    assert "error" in md or "failed" in md or "synthetic failure loading sample 0" in md

    sample_dd = _find_dropdown(client.gui, "sample")
    prev_btn = _find_button(client.gui, "prev")
    next_btn = _find_button(client.gui, "next")

    _run_without_deadlock(lambda: sample_dd.simulate_user_value(client, sample_dd.options[1]))
    assert sample_dd.value == sample_dd.options[1]
    assert prev_btn.disabled is False
    assert next_btn.disabled is (len(data.entries) == 2)
    assert any(name.startswith("/world") for name in client.scene.nodes)


def test_p1_05_build_attempt_snapshot_rejects_invalid_initial_q(tmp_path: Path) -> None:
    trace_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "diag_q.json",
        include_all_five_buckets=False,
    )
    diag = prepare_diagnostic_view(trace_path)
    base_trace = diag.bundle.traces[0]
    base_trial = base_trace.world_trials[0]
    nominal_q = (0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0)

    def _with_initial_q(new_initial_q: dict[str, tuple[float, ...]]) -> DiagnosticViewData:
        bad_trial = replace(base_trial, initial_q=new_initial_q)
        bad_trace = replace(base_trace, world_trials=(bad_trial,))
        bad_bundle = replace(diag.bundle, traces=(bad_trace,))
        return replace(diag, bundle=bad_bundle, samples_by_id={bad_trace.sample_id: bad_trace})

    # Unknown arm id
    with pytest.raises(ValueError):
        build_attempt_snapshot(
            _with_initial_q({"arm_a": nominal_q, "arm_b": nominal_q, "ghost_arm": nominal_q}),
            "sample_000",
            0,
        )

    # Wrong DOF
    with pytest.raises(ValueError):
        build_attempt_snapshot(
            _with_initial_q({"arm_a": (0.0, 0.0), "arm_b": nominal_q}),
            "sample_000",
            0,
        )

    # Non-finite value
    with pytest.raises(ValueError):
        build_attempt_snapshot(
            _with_initial_q({"arm_a": (float("nan"), *nominal_q[1:]), "arm_b": nominal_q}),
            "sample_000",
            0,
        )


def test_p1_06_prepare_diagnostic_view_rejects_duplicate_ids(tmp_path: Path) -> None:
    # Duplicate sample_id across traces
    dup_sample_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "dup_sample.json",
        multi_attempt=True,
    )
    dup_sample_data = json.loads(dup_sample_path.read_text(encoding="utf-8"))
    dup_sample_data["traces"][1]["sample_id"] = dup_sample_data["traces"][0]["sample_id"]
    dup_sample_path.write_text(json.dumps(dup_sample_data), encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_diagnostic_view(dup_sample_path)

    # Duplicate attempt_idx within one trace
    dup_attempt_path = _write_synthetic_diagnostic_bundle(
        tmp_path / "dup_attempt.json",
        multi_attempt=True,
    )
    dup_attempt_data = json.loads(dup_attempt_path.read_text(encoding="utf-8"))
    dup_attempt_data["traces"][0]["world_trials"][1]["attempt_idx"] = 0
    dup_attempt_path.write_text(json.dumps(dup_attempt_data), encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_diagnostic_view(dup_attempt_path)
