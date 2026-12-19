"""Independent consumer-side dataset verification using multiarm-world.

职责：
  仅依赖 ``multiarm-world`` 公开接口（绝不读取 ``Recipe`` 或 ``report.yaml``），
  对单份 ``Problem`` 或整套数据集执行消费者侧独立验卷，核验 v1 样本准入承诺
  （``per_goal_static_ik_feasible``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import multiarm_world as mw


class VerifyStatus(StrEnum):
    """Three-state consumer-side verification outcome.

    - ``PASSED``：所有确定性检查与每站静态 IK 可达均通过。
    - ``FAILED``：存在明确违规（文件/格式错误、穿透、初态碰撞、解析 IK 无可行解等）。
    - ``INCONCLUSIVE``：确定性检查均通过，但数值 IK 在有限 ``dls_ik_seeds`` 预算内
      未找到可行解，不误判题目非法。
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


def verify_problem(
    problem_path: Path,
    *,
    fixed_penetration_tolerance_m: float = 1e-4,
    clearance_policy: mw.ClearancePolicy | None = None,
    dls_ik_seeds: int = 16,
    ik_seed: int = 0,
) -> ProblemVerificationResult:
    """Independently verify a single ``Problem`` YAML file using ``multiarm-world``.

    职责与检查项（不读取任何 ``Recipe`` 或 ``report.yaml``）：
      1. **格式与世界一致性**：调用 ``mw.load_problem(problem_path)``、
         ``mw.WorldModel.from_problem(problem)`` 与 ``mw.validate_problem(world, problem)``。
      2. **Stage A 静态防穿模**：调用
         ``query.check_fixed_penetration(tolerance_m=fixed_penetration_tolerance_m)``，
         确认底图物体与 ``extra_obstacles`` 间无超过容差的穿透。
      3. **联合初态合法性**：校验全臂 ``initial_q`` 满足 ``world.within_position_limits``，
         并在 ``clearance_policy is None`` 时调用 ``query.check_world_collision(q_all)``，
         提供 ``clearance_policy`` 时调用 ``query.within_world_distance(q_all, compiled)``。
      4. **每站中立静态 IK 可达**：对每条臂的每个 ``Goal``：
         - 支持解析 IK 的臂调用 ``ik_analytic``，经 ``check_single_arm_batch(arm, Q)``
           （不传 ``fixed_arms``）若无任何静态无碰解则报 ``FAILED``。
         - 非解析 IK 的臂用固定种子 ``ik_seed`` 在有效关节限位盒内采样 ``dls_ik_seeds``
           个种子调用 ``ik_dls_batch``；在有限预算内未找到可行解时记录到 ``warnings`` 并
           将结果标为 ``INCONCLUSIVE``（不误判为 ``FAILED``）。

    输入要求：
      - ``fixed_penetration_tolerance_m >= 0``、``dls_ik_seeds >= 1``、``ik_seed >= 0``。

    边界情况与失败方式：
      - 非法调用参数（如负容差、``dls_ik_seeds < 1``）抛出 ``ValueError``。
      - 被检文件缺失、格式错误、穿透、初态碰撞或解析 IK 无可行解时，**不抛出异常**，
        而是返回 ``status=VerifyStatus.FAILED``；仅数值 IK 未收敛时返回
        ``status=VerifyStatus.INCONCLUSIVE``。
    """
    raise NotImplementedError


def verify_dataset(
    dataset_dir: Path,
    *,
    fixed_penetration_tolerance_m: float = 1e-4,
    clearance_policy: mw.ClearancePolicy | None = None,
    dls_ik_seeds: int = 16,
    workers: int = 1,
) -> DatasetVerificationResult:
    """Independently verify every problem listed in `<dataset_dir>/manifest.yaml`.

    职责：
      读取 ``dataset_dir / "manifest.yaml"``，按条目并行（``workers`` 进程/线程）
      调用 ``verify_problem``，汇总 ``passed_problems`` / ``failed_problems`` /
      ``inconclusive_problems`` 并按 ``manifest.yaml`` 顺序返回
      ``DatasetVerificationResult``。不读取 ``Recipe`` 或 ``report.yaml``。

    输入要求：
      - ``dataset_dir`` 包含合法的 ``manifest.yaml``。
      - ``workers >= 1``、``fixed_penetration_tolerance_m >= 0``、``dls_ik_seeds >= 1``。

    边界情况与失败方式：
      - ``dataset_dir`` 或 ``manifest.yaml`` 缺失时抛出 ``FileNotFoundError``。
      - ``manifest.yaml`` 结构损坏或非法参数时抛出 ``ValueError``。
      - 单个 ``Problem`` 校验失败或 ``INCONCLUSIVE`` 均记录在 ``results`` 中，
        不会中途中断对剩余样本的校验。
    """
    raise NotImplementedError
