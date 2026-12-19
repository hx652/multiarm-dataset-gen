"""Independent consumer-side dataset verification using multiarm-world.

职责：
  仅依赖 ``multiarm-world`` 公开接口（绝不导入或读取 ``Recipe``、``generate.py`` 或
  ``report.yaml``），对单份 ``Problem`` 或整套数据集执行消费者侧独立验卷，核验 v1
  样本准入承诺（``per_goal_static_ik_feasible``）。
"""

from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import multiarm_world as mw
import numpy as np
import yaml
from numpy.typing import NDArray


class VerifyStatus(StrEnum):
    """Three-state consumer-side verification outcome.

    - ``PASSED``：所有确定性检查（及 ``deep=True`` 下的每站静态 IK 可达）均通过。
    - ``FAILED``：存在明确违规（文件/格式错误、穿透、初态碰撞、候选 IK 违规、
      ``deep=True`` 下解析 IK 无可行解等）。
    - ``INCONCLUSIVE``：确定性检查均通过，但 ``deep=True`` 下数值 IK 在有限
      ``dls_ik_seeds`` 预算内未找到可行解，不误判题目非法。
    """

    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ProblemVerificationResult:
    """Consumer-side verification outcome for a single ``Problem`` YAML file."""

    sample_id: str
    problem_path: Path
    status: VerifyStatus
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """Return ``True`` iff verification strictly passed (``status == PASSED``)."""
        return self.status == VerifyStatus.PASSED


@dataclass(frozen=True, slots=True)
class DatasetVerificationResult:
    """Aggregated verification outcome for all problems indexed by `manifest.yaml`."""

    dataset_dir: Path
    total_problems: int
    passed_problems: int
    failed_problems: int
    inconclusive_problems: int
    results: tuple[ProblemVerificationResult, ...]

    @property
    def valid(self) -> bool:
        """Return ``True`` iff every indexed problem strictly passed verification."""
        return self.failed_problems == 0 and self.inconclusive_problems == 0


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


def _validate_options(
    *,
    fixed_penetration_tolerance_m: float,
    dls_ik_seeds: int,
    ik_seed: int = 0,
    workers: int = 1,
) -> None:
    if (
        isinstance(fixed_penetration_tolerance_m, bool)
        or not isinstance(fixed_penetration_tolerance_m, (int, float))
        or not math.isfinite(fixed_penetration_tolerance_m)
        or fixed_penetration_tolerance_m < 0.0
    ):
        raise ValueError(
            "fixed_penetration_tolerance_m must be a finite number >= 0, "
            f"got {fixed_penetration_tolerance_m!r}."
        )
    if isinstance(dls_ik_seeds, bool) or not isinstance(dls_ik_seeds, int) or dls_ik_seeds < 1:
        raise ValueError(f"dls_ik_seeds must be an integer >= 1, got {dls_ik_seeds!r}.")
    if isinstance(ik_seed, bool) or not isinstance(ik_seed, int) or ik_seed < 0:
        raise ValueError(f"ik_seed must be an integer >= 0, got {ik_seed!r}.")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}.")


def _format_geometry_name(world: mw.WorldModel, geometry_index: int) -> str:
    desc = world.collision_geometry(geometry_index)
    return desc.name


def _make_ik_rng(ik_seed: int, sample_id: str, arm_id: str, goal_idx: int) -> np.random.Generator:
    payload = json.dumps(
        [ik_seed, sample_id, arm_id, goal_idx],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(seed))


def _sample_uniform_joint_seeds(
    arm_info: mw.ArmInfo,
    initial_q: NDArray[np.float64],
    count: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    joints = arm_info.effective_active_joints
    lows = np.empty(arm_info.dof, dtype=np.float64)
    highs = np.empty(arm_info.dof, dtype=np.float64)
    for j, joint in enumerate(joints):
        if joint.position_limits is not None:
            lo, hi = joint.position_limits
            lows[j] = lo
            highs[j] = hi
        elif joint.kind == mw.JointKind.PRISMATIC:
            lows[j] = float(initial_q[j]) - 0.5
            highs[j] = float(initial_q[j]) + 0.5
        else:
            lows[j] = float(initial_q[j]) - math.pi
            highs[j] = float(initial_q[j]) + math.pi
    return rng.uniform(lows, highs, size=(count, arm_info.dof)).astype(np.float64)


def _check_provided_ik_candidates(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    problem: mw.Problem,
    arm_info: mw.ArmInfo,
    goal_idx: int,
    goal: mw.Goal,
    target_pose: mw.Pose,
    errors: list[str],
) -> None:
    pos_tol = problem.rules.position_tolerance_m
    ori_tol = problem.rules.orientation_tolerance_rad

    for cand_idx, cand in enumerate(goal.ik_candidates):
        q_cand = np.asarray(cand, dtype=np.float64)
        prefix = f"arm '{arm_info.id}' goal {goal_idx} candidate {cand_idx}"

        if not world.within_position_limits(arm_info, q_cand):
            errors.append(f"{prefix}: violates joint position limits.")

        pose_err = mw.pose_error(query.fk(arm_info, q_cand), target_pose)
        if pose_err.position_error_m > pos_tol or pose_err.orientation_error_rad > ori_tol:
            errors.append(
                f"{prefix}: FK pose error exceeds tolerance "
                f"(pos={pose_err.position_error_m:.6g}m > {pos_tol:.6g}m or "
                f"ori={pose_err.orientation_error_rad:.6g}rad > {ori_tol:.6g}rad)."
            )

        if query.check_single_arm_collision(arm_info, q_cand):
            errors.append(f"{prefix}: collides with self, static environment, or neighbor base.")


def _check_deep_goal_reachability(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    problem: mw.Problem,
    arm_info: mw.ArmInfo,
    initial_q: NDArray[np.float64],
    goal_idx: int,
    target_pose: mw.Pose,
    *,
    dls_ik_seeds: int,
    ik_seed: int,
    errors: list[str],
    warnings: list[str],
) -> bool:
    """Return True if a numerical DLS check ended INCONCLUSIVE."""
    prefix = f"arm '{arm_info.id}' goal {goal_idx}"

    if arm_info.supports_analytic_ik:
        pos_tol = problem.rules.position_tolerance_m
        ori_tol = problem.rules.orientation_tolerance_rad
        branches = query.ik_analytic(arm_info, target_pose, reference_q=initial_q)
        valid_rows: list[NDArray[np.float64]] = []
        for i in range(branches.shape[0]):
            q_branch = branches[i]
            if not world.within_position_limits(arm_info, q_branch):
                continue
            err = mw.pose_error(query.fk(arm_info, q_branch), target_pose)
            if err.position_error_m <= pos_tol and err.orientation_error_rad <= ori_tol:
                valid_rows.append(q_branch)
        if not valid_rows:
            errors.append(
                f"{prefix}: analytic IK found no joint-limit- and tolerance-feasible solution."
            )
            return False
        q_valid = np.stack(valid_rows, axis=0)
        colliding = query.check_single_arm_batch(arm_info, q_valid)
        if bool(np.all(colliding)):
            errors.append(
                f"{prefix}: all {len(valid_rows)} joint-limit-feasible analytic IK solutions "
                "collide with self, static environment, or neighbor base."
            )
        return False

    rng = _make_ik_rng(ik_seed, problem.sample_id, arm_info.id, goal_idx)
    seeds = _sample_uniform_joint_seeds(arm_info, initial_q, dls_ik_seeds, rng)
    dls_options = mw.DlsIkOptions(
        max_iterations=200,
        position_tolerance_m=problem.rules.position_tolerance_m,
        orientation_tolerance_rad=problem.rules.orientation_tolerance_rad,
        enforce_joint_limits=True,
    )
    batch_res = query.ik_dls_batch(arm_info, target_pose, seeds, dls_options)
    valid_rows = [
        batch_res.q[i]
        for i in range(batch_res.q.shape[0])
        if bool(batch_res.converged[i]) and world.within_position_limits(arm_info, batch_res.q[i])
    ]
    if not valid_rows:
        warnings.append(
            f"{prefix}: numerical DLS IK found no converged joint-limit-feasible solution "
            f"within {dls_ik_seeds} seeds."
        )
        return True

    q_valid = np.stack(valid_rows, axis=0)
    colliding = query.check_single_arm_batch(arm_info, q_valid)
    if bool(np.all(colliding)):
        warnings.append(
            f"{prefix}: all {len(valid_rows)} converged DLS IK solutions within "
            f"{dls_ik_seeds} seeds collide with self, static environment, or neighbor base."
        )
        return True
    return False


def verify_problem(
    problem_path: Path,
    *,
    fixed_penetration_tolerance_m: float = 1e-4,
    clearance_policy: mw.ClearancePolicy | None = None,
    dls_ik_seeds: int = 16,
    ik_seed: int = 0,
    deep: bool = True,
) -> ProblemVerificationResult:
    """Independently verify a single ``Problem`` YAML file using ``multiarm-world``.

    职责与检查项（不读取任何 ``Recipe``、``generate.py`` 或 ``report.yaml``）：
      1. **格式与世界一致性**：调用 ``mw.load_problem(problem_path)``、
         ``mw.WorldModel.from_problem(problem)`` 与 ``mw.validate_problem(world, problem)``。
      2. **Stage A 静态防穿模**：调用
         ``query.first_fixed_penetration(tolerance_m=fixed_penetration_tolerance_m)``，
         确认底图物体、固定底座与 ``extra_obstacles`` 间无超过容差的穿透。
      3. **联合初态合法性**：校验全臂 ``initial_q`` 满足 ``world.within_position_limits``，
         并在 ``clearance_policy is None`` 时调用 ``query.first_world_proximity(q_all, 0.0)``，
         提供 ``clearance_policy`` 时调用 ``query.first_world_proximity(q_all, compiled)``。
      4. **已提供 ``ik_candidates`` 检查**：对每个目标中已给出的 ``ik_candidates``，
         核验关节限位、FK 位姿残差（对照 ``problem.rules``）与单臂静态无碰
         （不传 ``fixed_arms``）。
      5. **深度可达性检查（默认 ``deep=True``；``deep=False`` 可跳过做快速结构校验）**：
         对未提供 ``ik_candidates`` 的目标重新求解单臂静态可达性：
         - 支持解析 IK 的臂调用 ``ik_analytic``，经 ``within_position_limits`` 与
           ``check_single_arm_batch(arm, Q)``（不传 ``fixed_arms``）若无任何静态无碰解
           则报 ``FAILED``。
         - 非解析 IK 的臂用固定种子 ``ik_seed`` 在有效关节限位盒内采样 ``dls_ik_seeds``
           个种子调用 ``ik_dls_batch``；在有限预算内未找到可行解时记录到 ``warnings`` 并
           将结果标为 ``INCONCLUSIVE``（不误判为 ``FAILED``）。

    输入要求：
      - ``fixed_penetration_tolerance_m >= 0``、``dls_ik_seeds >= 1``、``ik_seed >= 0``。

    边界情况与失败方式：
      - 非法调用参数（如负容差、``dls_ik_seeds < 1``、无效 ``clearance_policy``）抛出
        ``ValueError``。
      - 被检文件缺失、格式错误、穿透、初态碰撞、候选 IK 违规或 ``deep=True`` 下解析 IK
        无可行解时，**不抛出异常**，而是返回 ``status=VerifyStatus.FAILED``；仅数值 IK
        未收敛时返回 ``status=VerifyStatus.INCONCLUSIVE``。
    """
    # Input validation for caller-supplied options.
    _validate_options(
        fixed_penetration_tolerance_m=fixed_penetration_tolerance_m,
        dls_ik_seeds=dls_ik_seeds,
        ik_seed=ik_seed,
    )

    path = Path(problem_path)
    sample_id = path.stem

    try:
        problem = mw.load_problem(path)
    except (OSError, mw.FormatError, ValueError, RuntimeError) as exc:
        return ProblemVerificationResult(
            sample_id=sample_id,
            problem_path=path,
            status=VerifyStatus.FAILED,
            errors=(f"Failed to load problem file: {exc}",),
        )

    sample_id = problem.sample_id or sample_id

    try:
        world = mw.WorldModel.from_problem(problem)
    except (OSError, mw.FormatError, ValueError, KeyError, RuntimeError) as exc:
        return ProblemVerificationResult(
            sample_id=sample_id,
            problem_path=path,
            status=VerifyStatus.FAILED,
            errors=(f"Failed to build WorldModel from problem: {exc}",),
        )

    try:
        mw.validate_problem(world, problem)
    except (mw.FormatError, ValueError, KeyError, RuntimeError) as exc:
        return ProblemVerificationResult(
            sample_id=sample_id,
            problem_path=path,
            status=VerifyStatus.FAILED,
            errors=(f"Problem validation failed: {exc}",),
        )

    errors: list[str] = []
    warnings: list[str] = []
    has_inconclusive = False

    query = world.create_query()

    # Stage A: full fixed-layout penetration check.
    pen_hit = query.first_fixed_penetration(tolerance_m=fixed_penetration_tolerance_m)
    if pen_hit is not None:
        name_a = _format_geometry_name(world, pen_hit.geometry_pair[0])
        name_b = _format_geometry_name(world, pen_hit.geometry_pair[1])
        errors.append(
            f"Fixed-layout penetration between '{name_a}' and '{name_b}': "
            f"depth={pen_hit.penetration_depth_m:.6g}m > "
            f"tolerance={fixed_penetration_tolerance_m:.6g}m."
        )

    # Stage B: joint initial_q limits and world collision/clearance.
    q_all = np.empty(world.total_dof, dtype=np.float64)
    initial_q_ok = True
    for arm_task in problem.arms:
        arm_info = world.arm(arm_task.id)
        q_init = np.asarray(arm_task.initial_q, dtype=np.float64)
        if not world.within_position_limits(arm_info, q_init):
            errors.append(f"arm '{arm_info.id}': initial_q violates joint position limits.")
            initial_q_ok = False
        q_all[arm_info.q_slice] = q_init

    compiled_clearance: mw.CompiledClearance | None = None
    if clearance_policy is not None:
        compiled_clearance = world.compile_clearance(clearance_policy)

    if initial_q_ok:
        if compiled_clearance is None:
            prox_hit = query.first_world_proximity(q_all, 0.0)
        else:
            prox_hit = query.first_world_proximity(q_all, compiled_clearance)
        if prox_hit is not None:
            name_a = _format_geometry_name(world, prox_hit.geometry_pair[0])
            name_b = _format_geometry_name(world, prox_hit.geometry_pair[1])
            errors.append(
                f"Joint initial_q violates collision/clearance between '{name_a}' and '{name_b}': "
                f"separation={prox_hit.separation_m:.6g}m <= threshold={prox_hit.threshold_m:.6g}m."
            )

    # Per-arm goal checks.
    for arm_task in problem.arms:
        arm_info = world.arm(arm_task.id)
        initial_q = np.asarray(arm_task.initial_q, dtype=np.float64)
        for goal_idx, goal in enumerate(arm_task.goals):
            target_pose = world.resolve_goal_pose(goal)
            if goal.ik_candidates:
                _check_provided_ik_candidates(
                    world,
                    query,
                    problem,
                    arm_info,
                    goal_idx,
                    goal,
                    target_pose,
                    errors,
                )
            elif deep:
                inconclusive = _check_deep_goal_reachability(
                    world,
                    query,
                    problem,
                    arm_info,
                    initial_q,
                    goal_idx,
                    target_pose,
                    dls_ik_seeds=dls_ik_seeds,
                    ik_seed=ik_seed,
                    errors=errors,
                    warnings=warnings,
                )
                if inconclusive:
                    has_inconclusive = True

    if errors:
        status = VerifyStatus.FAILED
    elif has_inconclusive:
        status = VerifyStatus.INCONCLUSIVE
    else:
        status = VerifyStatus.PASSED

    return ProblemVerificationResult(
        sample_id=sample_id,
        problem_path=path,
        status=status,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _load_manifest_entries(manifest_path: Path, dataset_root: Path) -> list[tuple[str, str]]:
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"Failed to read manifest file '{manifest_path}': {exc}") from exc

    try:
        data = yaml.load(raw_text, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in manifest '{manifest_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Manifest '{manifest_path}' must be a YAML mapping.")

    version = data.get("manifest_version")
    if version != "1.0":
        raise ValueError(
            f"Unsupported manifest_version {version!r} in '{manifest_path}' (expected '1.0')."
        )

    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest '{manifest_path}' must contain a non-empty list 'entries'.")

    resolved_root = dataset_root.resolve()
    seen_sample_ids: set[str] = set()
    parsed: list[tuple[str, str]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry #{idx} must be a mapping.")
        sample_id = entry.get("sample_id")
        rel_problem = entry.get("problem")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"Manifest entry #{idx} must have a non-empty string 'sample_id'.")
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample_id {sample_id!r} in manifest '{manifest_path}'.")
        seen_sample_ids.add(sample_id)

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
        parsed.append((sample_id, rel_problem))
    return parsed


def verify_dataset(
    dataset_dir: Path,
    *,
    fixed_penetration_tolerance_m: float = 1e-4,
    clearance_policy: mw.ClearancePolicy | None = None,
    dls_ik_seeds: int = 16,
    workers: int = 1,
    deep: bool = True,
) -> DatasetVerificationResult:
    """Independently verify every problem listed in `<dataset_dir>/manifest.yaml`.

    职责：
      读取 ``dataset_dir / "manifest.yaml"``，按条目并行（``workers`` 线程）
      调用 ``verify_problem``，汇总 ``passed_problems`` / ``failed_problems`` /
      ``inconclusive_problems`` 并按 ``manifest.yaml`` 顺序返回
      ``DatasetVerificationResult``。不读取 ``Recipe``、``generate.py`` 或 ``report.yaml``。

    输入要求：
      - ``dataset_dir`` 包含合法的 ``manifest.yaml``。
      - ``workers >= 1``、``fixed_penetration_tolerance_m >= 0``、``dls_ik_seeds >= 1``。

    边界情况与失败方式：
      - ``dataset_dir`` 或 ``manifest.yaml`` 缺失时抛出 ``FileNotFoundError``。
      - ``manifest.yaml`` 结构损坏或非法参数时抛出 ``ValueError``。
      - 单个 ``Problem`` 校验失败或 ``INCONCLUSIVE`` 均记录在 ``results`` 中，
        不会中途中断对剩余样本的校验。
    """
    # Input validation for caller-supplied options.
    _validate_options(
        fixed_penetration_tolerance_m=fixed_penetration_tolerance_m,
        dls_ik_seeds=dls_ik_seeds,
        workers=workers,
    )

    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    manifest_path = root / "manifest.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    entries = _load_manifest_entries(manifest_path, root)

    def _run_one(item: tuple[str, str]) -> ProblemVerificationResult:
        entry_sample_id, rel_problem = item
        problem_path = root / rel_problem
        result = verify_problem(
            problem_path,
            fixed_penetration_tolerance_m=fixed_penetration_tolerance_m,
            clearance_policy=clearance_policy,
            dls_ik_seeds=dls_ik_seeds,
            deep=deep,
        )
        if result.status == VerifyStatus.FAILED and result.sample_id == problem_path.stem:
            return ProblemVerificationResult(
                sample_id=entry_sample_id,
                problem_path=problem_path,
                status=result.status,
                errors=result.errors,
                warnings=result.warnings,
            )
        if result.sample_id != entry_sample_id:
            mismatch_err = (
                f"Manifest sample_id mismatch: manifest has '{entry_sample_id}', "
                f"problem file has '{result.sample_id}'."
            )
            return ProblemVerificationResult(
                sample_id=entry_sample_id,
                problem_path=problem_path,
                status=VerifyStatus.FAILED,
                errors=(*result.errors, mismatch_err),
                warnings=result.warnings,
            )
        return result

    if workers == 1 or len(entries) <= 1:
        results = tuple(_run_one(item) for item in entries)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = tuple(executor.map(_run_one, entries))

    passed = sum(1 for r in results if r.status == VerifyStatus.PASSED)
    failed = sum(1 for r in results if r.status == VerifyStatus.FAILED)
    inconclusive = sum(1 for r in results if r.status == VerifyStatus.INCONCLUSIVE)

    return DatasetVerificationResult(
        dataset_dir=root,
        total_problems=len(results),
        passed_problems=passed,
        failed_problems=failed,
        inconclusive_problems=inconclusive,
        results=results,
    )
