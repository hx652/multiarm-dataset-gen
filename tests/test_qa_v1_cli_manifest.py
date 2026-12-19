"""Scenario-driven QA regression tests for manifest, verify, config, and CLI boundaries."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import multiarm_world as mw
import pytest
import yaml

from multiarm_dataset_gen import cli
from multiarm_dataset_gen.config import (
    Recipe,
    SamplingBudgets,
    load_recipe,
    load_recipe_with_text,
    load_suite,
    load_suite_with_text,
)
from multiarm_dataset_gen.generate import generate_one
from multiarm_dataset_gen.manifest import ManifestEntryRef, load_manifest_entries
from multiarm_dataset_gen.output import (
    Manifest,
    ManifestEntry,
    ProvenanceMetadata,
    load_diagnostic_trace,
    write_dataset,
)
from multiarm_dataset_gen.sampling import draw_plan
from multiarm_dataset_gen.score import AuditReport, StepDistanceStats
from multiarm_dataset_gen.verify import VerifyStatus, verify_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_RECIPE = REPO_ROOT / "examples" / "recipe_minimal.yaml"
EXAMPLE_SUITE = REPO_ROOT / "examples" / "suite_minimal.yaml"
REAL_SCENE_PATH = Path(
    "/home/fainic/data/auto-research/datasets/v1_pilot/scenes/tabletop_divider_mesh/scene.yaml"
)


def _reachable_recipe_dict(scene_path: Path = REAL_SCENE_PATH) -> dict[str, Any]:
    return {
        "recipe_version": "1.0",
        "scene_id": "tabletop_divider_mesh",
        "scene": str(scene_path),
        "initial_q": {
            "by_robot": {
                "ur7e_2f85": {
                    "nominal_rad": [0.0, -1.5708, 1.2, -1.2, -1.5708, 0.0],
                    "jitter_rad": 0.03,
                }
            },
            "clearance": {
                "default_margin_m": 0.01,
                "self_margin_m": 0.0,
                "environment_margin_m": 0.01,
                "inter_arm_margin_m": 0.02,
            },
        },
        "regions": {
            "arm_a_zone": {
                "parent": "table",
                "box_min_m": [-0.22, -0.32, 1.12],
                "box_max_m": [-0.06, -0.14, 1.24],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-90.0, 90.0],
                "tilt_max_deg": 10.0,
            },
            "arm_b_zone": {
                "parent": "table",
                "box_min_m": [-0.22, 0.36, 1.12],
                "box_max_m": [-0.06, 0.54, 1.24],
                "nominal_rpy_deg": [180.0, 0.0, 0.0],
                "yaw_deg_range": [-90.0, 90.0],
                "tilt_max_deg": 10.0,
            },
        },
        "arm_tasks": {
            "arm_a": {
                "mode": "pool_random",
                "pool": [{"region_id": "arm_a_zone", "weight": 1.0}],
            },
            "arm_b": {
                "mode": "pool_random",
                "pool": [{"region_id": "arm_b_zone", "weight": 1.0}],
            },
        },
    }


def _unreachable_recipe_dict(scene_path: Path = REAL_SCENE_PATH) -> dict[str, Any]:
    data = copy.deepcopy(_reachable_recipe_dict(scene_path))
    data["regions"]["arm_a_zone"]["box_min_m"] = [5.0, 5.0, 5.0]
    data["regions"]["arm_a_zone"]["box_max_m"] = [5.1, 5.1, 5.1]
    data["regions"]["arm_b_zone"]["box_min_m"] = [5.0, -5.1, 5.0]
    data["regions"]["arm_b_zone"]["box_max_m"] = [5.1, -5.0, 5.1]
    return data


def _write_manifest(dataset_dir: Path, doc: dict[str, Any]) -> Path:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    path = dataset_dir / "manifest.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def _valid_manifest_doc(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manifest_version": "1.0",
        "suite_name": "qa_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 123,
        "generator_version": "0.1.0",
        "entries": entries,
    }


def _write_minimal_suite(
    tmp_path: Path, recipe_dict: dict[str, Any], *, count: int = 1
) -> tuple[Path, Path]:
    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe_dict), encoding="utf-8")
    suite_path = tmp_path / "suite.yaml"
    suite_data = {
        "suite_version": "1.0",
        "suite_name": "qa_suite",
        "robot_track": "ur7e_2f85",
        "master_seed": 20261219,
        "tiers": {"short": 2},
        "splits": {"dev": count},
        "budgets": {
            "max_world_attempts": 5,
            "max_initial_q_retries": 30,
            "max_obstacle_placement_retries": 20,
            "max_goal_retries": 25,
        },
        "recipes": [recipe_path.name],
    }
    suite_path.write_text(yaml.safe_dump(suite_data), encoding="utf-8")
    return suite_path, recipe_path


def _generate_valid_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    suite_path, recipe_path = _write_minimal_suite(tmp_path, _reachable_recipe_dict(), count=1)
    out_dir = tmp_path / "dataset"
    rc = cli.main(["run", str(suite_path), "-o", str(out_dir)])
    assert rc == 0
    return out_dir, suite_path, recipe_path


def _generate_valid_problem(sample_idx: int = 0) -> mw.Problem:
    scene_model = mw.SceneModel.load_file(REAL_SCENE_PATH)
    recipe = Recipe.model_validate(_reachable_recipe_dict())
    plan = draw_plan(
        recipe,
        master_seed=20261219,
        tier="short",
        split="dev",
        sample_idx=sample_idx,
        num_goals=2,
    )
    rules = mw.ProblemRules(
        position_tolerance_m=0.005,
        orientation_tolerance_rad=math.radians(5.0),
        must_stop=False,
        return_home=True,
        home_joint_tolerance_rad=math.radians(2.0),
    )
    budgets = SamplingBudgets(max_world_attempts=10, max_goal_retries=50)
    problem, _ = generate_one(
        scene_model,
        recipe,
        plan,
        scene_path=REAL_SCENE_PATH,
        rules=rules,
        budgets=budgets,
        master_seed=20261219,
    )
    assert problem is not None
    return problem


# ---------------------------------------------------------------------------
# 1. manifest.py (load_manifest_entries)
# ---------------------------------------------------------------------------


def test_load_manifest_entries_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_manifest_entries(tmp_path / "missing" / "manifest.yaml")


def test_load_manifest_entries_allows_missing_problem_file_on_disk(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    manifest_path = _write_manifest(
        ds,
        _valid_manifest_doc(
            [
                {
                    "sample_id": "sample_000",
                    "scene_id": "tabletop_divider_mesh",
                    "tier": "short",
                    "split": "dev",
                    "problem": "problems/short/dev/sample_000.yaml",
                }
            ]
        ),
    )
    entries = load_manifest_entries(manifest_path)
    assert len(entries) == 1
    entry = entries[0]
    assert isinstance(entry, ManifestEntryRef)
    assert entry.sample_id == "sample_000"
    assert entry.problem_rel_path == "problems/short/dev/sample_000.yaml"
    assert entry.problem_path == (ds / "problems/short/dev/sample_000.yaml").resolve()
    assert not entry.problem_path.exists()
    assert entry.scene_id == "tabletop_divider_mesh"
    assert entry.tier == "short"
    assert entry.split == "dev"


def test_load_manifest_entries_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    manifest_path = ds / "manifest.yaml"
    manifest_path.write_text(
        """manifest_version: "1.0"
manifest_version: "1.0"
entries:
  - sample_id: s1
    problem: problems/s1.yaml
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_manifest_entries(manifest_path)


@pytest.mark.parametrize(
    "bad_doc",
    [
        # missing manifest_version
        {"entries": [{"sample_id": "s1", "problem": "problems/s1.yaml"}]},
        # wrong manifest_version
        {
            "manifest_version": "2.0",
            "entries": [{"sample_id": "s1", "problem": "problems/s1.yaml"}],
        },
        # empty entries
        {"manifest_version": "1.0", "entries": []},
        # missing sample_id
        {"manifest_version": "1.0", "entries": [{"problem": "problems/s1.yaml"}]},
        # empty sample_id
        {
            "manifest_version": "1.0",
            "entries": [{"sample_id": "   ", "problem": "problems/s1.yaml"}],
        },
        # duplicate sample_id
        {
            "manifest_version": "1.0",
            "entries": [
                {"sample_id": "dup", "problem": "problems/a.yaml"},
                {"sample_id": "dup", "problem": "problems/b.yaml"},
            ],
        },
        # absolute problem path
        {"manifest_version": "1.0", "entries": [{"sample_id": "s1", "problem": "/etc/passwd"}]},
        # .. traversal escape
        {"manifest_version": "1.0", "entries": [{"sample_id": "s1", "problem": "../outside.yaml"}]},
    ],
)
def test_load_manifest_entries_rejects_invalid_manifest(
    tmp_path: Path, bad_doc: dict[str, Any]
) -> None:
    manifest_path = _write_manifest(tmp_path / "ds", bad_doc)
    with pytest.raises(ValueError):
        load_manifest_entries(manifest_path)


def test_load_manifest_entries_rejects_symlink_escape(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside.yaml"
    outside_file.write_text("dummy: true\n", encoding="utf-8")

    ds = tmp_path / "ds"
    problems_dir = ds / "problems"
    problems_dir.mkdir(parents=True)
    (problems_dir / "escape.yaml").symlink_to(outside_file)

    manifest_path = _write_manifest(
        ds,
        _valid_manifest_doc([{"sample_id": "s1", "problem": "problems/escape.yaml"}]),
    )
    with pytest.raises(ValueError):
        load_manifest_entries(manifest_path)


# ---------------------------------------------------------------------------
# 2. verify.py (verify_dataset identity mismatch not masked by failure)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_verify_dataset_reports_identity_mismatch_even_when_problem_fails_verification(
    tmp_path: Path,
) -> None:
    problem = _generate_valid_problem(sample_idx=0)
    ds = tmp_path / "ds"
    prob_dir = ds / "problems"
    prob_dir.mkdir(parents=True)

    # Problem file parses cleanly and matches its own filename stem...
    prob_path = prob_dir / f"{problem.sample_id}.yaml"
    mw.save_problem(problem, prob_path)

    # ...but fails physical verification (push an arm goal far out of reach)...
    raw = yaml.safe_load(prob_path.read_text(encoding="utf-8"))
    raw["arms"][0]["goals"][0]["local_pose"]["xyz"] = [5.0, 5.0, 5.0]
    prob_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    # ...AND manifest claims a different sample_id.
    manifest_id = "different_manifest_id"
    assert manifest_id != problem.sample_id
    _write_manifest(
        ds,
        _valid_manifest_doc(
            [
                {
                    "sample_id": manifest_id,
                    "scene_id": "tabletop_divider_mesh",
                    "tier": "short",
                    "split": "dev",
                    "problem": f"problems/{prob_path.name}",
                }
            ]
        ),
    )

    result = verify_dataset(ds, workers=1, deep=True)
    assert result.failed_problems == 1
    entry_res = result.results[0]
    assert entry_res.status == VerifyStatus.FAILED
    assert entry_res.sample_id == manifest_id
    combined_errors = "\n".join(entry_res.errors)
    assert manifest_id in combined_errors
    assert problem.sample_id in combined_errors


# ---------------------------------------------------------------------------
# 3. config.py (load_recipe_with_text / load_suite_with_text)
# ---------------------------------------------------------------------------


def test_load_recipe_and_suite_with_text_match_file_and_model() -> None:
    expected_recipe_text = EXAMPLE_RECIPE.read_text(encoding="utf-8")
    recipe, raw_recipe_text = load_recipe_with_text(EXAMPLE_RECIPE)
    assert raw_recipe_text == expected_recipe_text
    assert recipe == load_recipe(EXAMPLE_RECIPE)

    expected_suite_text = EXAMPLE_SUITE.read_text(encoding="utf-8")
    suite, raw_suite_text = load_suite_with_text(EXAMPLE_SUITE)
    assert raw_suite_text == expected_suite_text
    assert suite == load_suite(EXAMPLE_SUITE)


# ---------------------------------------------------------------------------
# 4. cli.py — P1-03 (--overwrite safety)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_overwrite_refuses_fake_manifest_dir(tmp_path: Path) -> None:
    suite_path, _ = _write_minimal_suite(tmp_path, _reachable_recipe_dict())
    fake_dir = tmp_path / "fake_ds"
    fake_dir.mkdir()
    (fake_dir / "manifest.yaml").write_text("not_a_real_manifest: true\n", encoding="utf-8")

    rc = cli.main(["run", str(suite_path), "-o", str(fake_dir), "--overwrite"])
    assert rc != 0
    assert (fake_dir / "manifest.yaml").read_text(encoding="utf-8") == "not_a_real_manifest: true\n"


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
@pytest.mark.parametrize("extra_kind", ["file", "dir"])
def test_cli_overwrite_refuses_dataset_with_unrecognized_top_level_entry(
    tmp_path: Path, extra_kind: str
) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)
    if extra_kind == "file":
        sentinel = out_dir / "notes.md"
        sentinel.write_text("keep me\n", encoding="utf-8")
    else:
        sentinel = out_dir / "extra_dir"
        sentinel.mkdir()
        (sentinel / "keep.txt").write_text("keep me\n", encoding="utf-8")

    rc = cli.main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc != 0
    assert sentinel.exists()


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
@pytest.mark.parametrize("target_name", ["manifest.yaml", "problems", "traces"])
def test_cli_overwrite_refuses_symlinked_dataset_entries(
    tmp_path: Path, target_name: str
) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)
    real_target = tmp_path / f"external_{target_name}"
    if target_name == "manifest.yaml":
        manifest_bytes = (out_dir / target_name).read_bytes()
        real_target.write_bytes(manifest_bytes)
        (out_dir / target_name).unlink()
        (out_dir / target_name).symlink_to(real_target)
    elif target_name == "problems":
        (out_dir / target_name).rename(real_target)
        (out_dir / target_name).symlink_to(real_target)
    else:
        real_target.mkdir()
        (out_dir / target_name).symlink_to(real_target)

    rc = cli.main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc != 0
    assert (out_dir / target_name).is_symlink()


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_overwrite_refuses_regular_file_named_traces(tmp_path: Path) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)
    traces_file = out_dir / "traces"
    traces_file.write_text("not a directory\n", encoding="utf-8")

    rc = cli.main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc != 0
    assert traces_file.is_file()


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_overwrite_allows_valid_dataset_with_and_without_traces_dir(tmp_path: Path) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)
    assert not (out_dir / "traces").exists()

    # Overwrite without traces/
    rc1 = cli.main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc1 == 0

    # Add valid traces/ dir and overwrite again
    (out_dir / "traces").mkdir()
    (out_dir / "traces" / "bundle.json").write_text("{}", encoding="utf-8")
    rc2 = cli.main(["run", str(suite_path), "-o", str(out_dir), "--overwrite"])
    assert rc2 == 0
    assert (out_dir / "manifest.yaml").is_file()


# ---------------------------------------------------------------------------
# 5. cli.py — P1-02 & P3-08 (--save-trace / --trace-out validation & atomicity)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_save_trace_and_trace_out_reject_invalid_targets(tmp_path: Path) -> None:
    suite_path, recipe_path = _write_minimal_suite(tmp_path, _reachable_recipe_dict())
    out_dir = tmp_path / "ds_out"

    existing_dir = tmp_path / "some_dir"
    existing_dir.mkdir()

    symlink_target = tmp_path / "link_trace.json"
    real_file = tmp_path / "real_trace.json"
    real_file.write_text("{}", encoding="utf-8")
    symlink_target.symlink_to(real_file)

    non_dir_parent = tmp_path / "file_as_parent"
    non_dir_parent.write_text("not a dir", encoding="utf-8")
    child_under_file = non_dir_parent / "trace.json"

    bad_targets = [
        "",
        "   ",
        str(existing_dir),
        str(out_dir / "traces"),
        str(symlink_target),
        str(child_under_file),
    ]
    for bad in bad_targets:
        rc_run = cli.main(["run", str(suite_path), "-o", str(out_dir), "--save-trace", bad])
        assert rc_run != 0, f"run --save-trace should reject {bad!r}"
        assert not out_dir.exists()

        if bad != str(out_dir / "traces"):
            rc_dry = cli.main(["dry-run", str(recipe_path), "-n", "1", "--trace-out", bad])
            assert rc_dry != 0, f"dry-run --trace-out should reject {bad!r}"


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_run_overwrite_preserves_existing_dataset_when_external_trace_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)
    original_manifest = (out_dir / "manifest.yaml").read_bytes()
    original_report = (out_dir / "report.yaml").read_bytes()

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("simulated trace write failure")

    monkeypatch.setattr(cli, "write_diagnostic_trace", _boom)

    trace_out = tmp_path / "external_trace.json"
    rc = cli.main(
        ["run", str(suite_path), "-o", str(out_dir), "--overwrite", "--save-trace", str(trace_out)]
    )
    assert rc != 0
    assert (out_dir / "manifest.yaml").read_bytes() == original_manifest
    assert (out_dir / "report.yaml").read_bytes() == original_report
    assert not trace_out.exists()


# ---------------------------------------------------------------------------
# 6. cli.py — P2-12 (dry-run --tier help & num_goals in summary)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_dry_run_tier_help_and_num_goals_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["dry-run", "--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    # --tier help should indicate it requires --suite rather than claiming standalone goal override
    tier_idx = help_text.rfind("--tier")
    assert tier_idx != -1
    tier_section = help_text[tier_idx : tier_idx + 220].lower()
    assert "suite" in tier_section

    recipe_path = tmp_path / "tabletop_divider_mesh.yaml"
    recipe_path.write_text(yaml.safe_dump(_reachable_recipe_dict()), encoding="utf-8")
    rc = cli.main(["dry-run", str(recipe_path), "-n", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "num_goals" in out


# ---------------------------------------------------------------------------
# 7. cli.py — P2-13 (dry-run exit code on full vs partial exhaustion)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_dry_run_returns_one_when_all_samples_exhausted_and_still_writes_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    suite_path, recipe_path = _write_minimal_suite(tmp_path, _unreachable_recipe_dict())
    trace_out = tmp_path / "exhausted_trace.json"

    rc = cli.main(
        [
            "dry-run",
            str(recipe_path),
            "-n",
            "1",
            "--suite",
            str(suite_path),
            "--trace-out",
            str(trace_out),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "accepted" in out.lower() or "exhausted" in out.lower()
    assert trace_out.is_file()
    bundle = load_diagnostic_trace(trace_out)
    assert len(bundle.traces) == 1


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_dry_run_returns_zero_on_partial_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe_path = tmp_path / "reachable.yaml"
    recipe_path.write_text(yaml.safe_dump(_reachable_recipe_dict()), encoding="utf-8")

    # Let the first sample succeed via the real generator and exhaust the second.
    real_generate_one = cli.generate_one
    calls = {"count": 0}

    def _one_pass_one_exhaust(*args: Any, **kwargs: Any) -> Any:
        problem, trace = real_generate_one(*args, **kwargs)
        calls["count"] += 1
        if calls["count"] == 2:
            return None, trace
        return problem, trace

    monkeypatch.setattr(cli, "generate_one", _one_pass_one_exhaust)
    rc = cli.main(["dry-run", str(recipe_path), "-n", "2"])
    assert rc == 0
    assert calls["count"] == 2


# ---------------------------------------------------------------------------
# 8. cli.py — P3-05 & P3-06 (verify CLI validation & manifest.yaml routing)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_cli_verify_rejects_zero_workers_with_exit_code_2_and_routes_manifest_yaml(
    tmp_path: Path,
) -> None:
    out_dir, _, _ = _generate_valid_dataset(tmp_path)
    manifest_path = out_dir / "manifest.yaml"
    manifest_doc = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    prob_path = out_dir / manifest_doc["entries"][0]["problem"]

    assert cli.main(["verify", str(prob_path), "-j", "0"]) == 2
    assert cli.main(["verify", str(out_dir), "-j", "0"]) == 2
    assert cli.main(["verify", str(manifest_path)]) == 0


# ---------------------------------------------------------------------------
# 9. Astra review regressions — P0-01, P0-02, P1-07
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not REAL_SCENE_PATH.is_file(),
    reason=f"Real pilot scene not available at {REAL_SCENE_PATH}",
)
def test_p0_01_cli_save_trace_rejects_nested_symlink_under_traces_dir(tmp_path: Path) -> None:
    out_dir, suite_path, _ = _generate_valid_dataset(tmp_path)

    external_dir = tmp_path / "external_research"
    external_dir.mkdir()
    sentinel = external_dir / "results.json"
    sentinel.write_text('{"keep": true}', encoding="utf-8")

    nested_link = out_dir / "traces" / "sub"
    nested_link.parent.mkdir(parents=True, exist_ok=True)
    nested_link.symlink_to(external_dir)

    rc = cli.main(
        [
            "run",
            str(suite_path),
            "-o",
            str(out_dir),
            "--overwrite",
            "--save-trace",
            str(nested_link / "results.json"),
        ]
    )
    assert rc != 0
    assert sentinel.read_text(encoding="utf-8") == '{"keep": true}'


@pytest.mark.parametrize("bad_scene_id", ["../escape", "/tmp/evil", "a/b"])
def test_p0_02_write_dataset_rejects_unsafe_scene_id(tmp_path: Path, bad_scene_id: str) -> None:
    suite_src = tmp_path / "suite.yaml"
    suite_src.write_text("suite_version: '1.0'\n", encoding="utf-8")
    recipe_src = tmp_path / "recipe.yaml"
    recipe_src.write_text("recipe_version: '1.0'\n", encoding="utf-8")

    out_dir = tmp_path / "out_ds"
    empty_step = StepDistanceStats(count=0, min_m=None, p10_m=None, p50_m=None, p90_m=None)
    report = AuditReport(
        total_samples=1,
        accepted_samples=1,
        exhausted_samples=0,
        world_acceptance=(),
        arm_region_stats=(),
        region_tvd=(),
        same_region_step_m=empty_step,
        cross_region_step_m=empty_step,
    )
    manifest = Manifest(
        manifest_version="1.0",
        suite_name="qa_suite",
        robot_track="ur7e_2f85",
        master_seed=1,
        generator_version="0.1.0",
        entries=(
            ManifestEntry(
                sample_id="s0",
                scene_id="safe_scene",
                tier="short",
                split="dev",
                sample_idx=0,
                obstacle_count=0,
                problem="problems/s0.yaml",
            ),
        ),
    )
    provenance = ProvenanceMetadata(
        generator_version="0.1.0",
        multiarm_world_schema_version="1.0",
        created_at_utc="2026-12-19T00:00:00Z",
    )

    with pytest.raises(ValueError):
        write_dataset(
            out_dir,
            manifest=manifest,
            report=report,
            suite_source=suite_src,
            recipe_sources={bad_scene_id: recipe_src},
            provenance=provenance,
        )

    assert not (tmp_path / "escape.yaml").exists()
    assert not Path("/tmp/evil.yaml").exists()


def _minimal_diagnostic_bundle_dict() -> dict[str, Any]:
    return {
        "format_version": "1.0",
        "scene_paths": {},
        "recipes": {},
        "traces": [
            {
                "sample_id": "sample_000",
                "scene_id": "tabletop_divider_mesh",
                "tier": "short",
                "split": "dev",
                "sample_idx": 0,
                "obstacle_count": 0,
                "arm_region_sequences": {"arm_a": ["arm_a_zone"]},
                "outcome": "accepted",
                "accepted_attempt": 0,
                "world_trials": [
                    {
                        "attempt_idx": 0,
                        "succeeded": True,
                        "rejection_reason": None,
                        "obstacle_placement_retries": 0,
                        "initial_q_retries": 0,
                        "failed_arm_id": None,
                        "failed_goal_idx": None,
                        "pose_overrides_objects": {},
                        "extra_obstacles": [],
                        "initial_q": {"arm_a": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                        "goal_trials": [
                            {
                                "attempt_idx": 0,
                                "arm_id": "arm_a",
                                "goal_idx": 0,
                                "retry_idx": 0,
                                "region_id": "arm_a_zone",
                                "local_xyz_m": [0.0, 0.0, 0.0],
                                "world_xyz_m": [0.0, 0.0, 0.0],
                                "world_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                                "bucket": "passed",
                                "colliding_object_id": None,
                                "colliding_neighbor_arm_id": None,
                                "ik_solution_count": 1,
                                "feasible_ik_count": 1,
                            }
                        ],
                    }
                ],
                "obstacles": [],
                "alternating_start_phases": {},
            }
        ],
    }


@pytest.mark.parametrize(
    ("target", "field", "bad_value"),
    [
        ("trace", "sample_idx", True),
        ("trace", "sample_idx", 1.5),
        ("trace", "sample_idx", None),
        ("trace", "sample_id", None),
        ("goal", "goal_idx", True),
        ("goal", "goal_idx", 1.9),
        ("goal", "goal_idx", None),
    ],
)
def test_p1_07_load_diagnostic_trace_rejects_invalid_scalar_types(
    tmp_path: Path, target: str, field: str, bad_value: Any
) -> None:
    bundle = _minimal_diagnostic_bundle_dict()
    if target == "trace":
        bundle["traces"][0][field] = bad_value
    else:
        bundle["traces"][0]["world_trials"][0]["goal_trials"][0][field] = bad_value

    path = tmp_path / "bad_trace.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")

    with pytest.raises(ValueError):
        load_diagnostic_trace(path)
