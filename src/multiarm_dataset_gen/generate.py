"""Single-sample generation pipeline returning `(Problem | None, SampleTrace)`.

职责：
  实现方案 A 事务边界：单样本生成器 ``generate_one`` 不含任何 ``if dry_run:``
  分支，始终按四层随机变量生命周期执行完整采样，样本结束后一次性返回
  ``(problem, trace)``。
"""

from __future__ import annotations

from pathlib import Path

import multiarm_world as mw

from .config import Recipe, SamplingBudgets
from .sampling import SamplePlan
from .trace import SampleTrace


def generate_one(
    scene_model: mw.SceneModel,
    recipe: Recipe,
    plan: SamplePlan,
    *,
    scene_path: Path,
    rules: mw.ProblemRules,
    budgets: SamplingBudgets,
    master_seed: int,
) -> tuple[mw.Problem | None, SampleTrace]:
    """Generate a single benchmark ``Problem`` and its full ``SampleTrace``.

    职责与四层采样行为约定：
      在最多 ``budgets.max_world_attempts`` 次世界尝试（``attempt_idx = 0, 1, ...``）
      内，保持 ``plan`` 锁死的障碍数量/尺寸与各臂区域序列完全不变，依次执行：
        1. **世界微扰与障碍摆位（World attempt 层）**：
           - 按 ``attempt_idx`` 子流微扰 ``recipe.object_perturbations`` 中的底图物体
             （单层 ``parent`` 联动在生成器内展开为世界系 ``PoseOverrides.objects``）。
           - 按随机打乱顺序为 ``plan.obstacles`` 中的每个障碍抽取支撑面摆位（``anchor: bottom``
             自动沿 ``+Z`` 抬升 ``height / 2``），每次摆放后通过
             ``query.check_fixed_penetration(tolerance_m=..., involving=...)``
             （容差取 ``budgets.fixed_penetration_tolerance_m``）验防穿模
             （允许接触支撑面，禁止超过容差的穿透）。
           - 底图微扰穿模记 ``FIXED_PENETRATION``，障碍摆位超预算记
             ``OBSTACLE_PLACEMENT_EXHAUSTED``，直接结束当前 attempt。
        2. **完整世界联合初态验收（World attempt 层）**：
           - 在包含全部 ``extra_obstacles`` 的最终完整 ``WorldModel`` 上，按
             ``recipe.initial_q``（优先 ``by_arm``、回退 ``by_robot[robot_id]``）
             联合同时抽取全臂 ``initial_q``，校验 ``world.within_position_limits``
             与 ``query.within_world_distance(q_all, compiled_clearance)``（由
             ``recipe.initial_q.clearance`` 编译为 ``mw.ClearancePolicy``）。
           - 超出 ``budgets.max_initial_q_retries`` 记 ``INITIAL_Q_EXHAUSTED`` 并作废当前 attempt。
        3. **中立单站目标采样与 IK 验收（Goal retry + IK retry 层）**：
           - 逐臂逐站（锁死 ``plan.arm_region_sequences[arm_id][goal_idx]``）在最多
             ``budgets.max_goal_retries`` 次提议内调用 ``sample_region_pose`` 生成局部 6D 目标。
           - 仅检验**静态环境 + 邻臂固定底座无碰**（调用 ``query.check_single_arm_batch(arm, Q)``
             且不传 ``fixed_arms``），绝不检验其他臂的 ``initial_q`` 或其他臂目标，保持对
             规划器初规划假设完全中立。
           - 支持解析 IK 的臂（``arm_info.supports_analytic_ik``）调用
             ``query.ik_analytic(arm, target_world, reference_q=initial_q)``；其余臂在全关节
             有效限位盒（``arm_info.effective_active_joints``）内均匀随机采样
             ``budgets.dls_ik_seeds`` 个种子（与几何流隔离）调用 ``query.ik_dls_batch``。
           - 每次提议严格记录 1 条 ``GoalTrial``；若全部 IK 解均碰撞，调用
             ``query.first_single_arm_proximity(arm, q, threshold_m=0.0)`` 并结合
             ``world.collision_geometry(idx)`` 归因到 ``SELF_COLLISION`` /
             ``STATIC_ENV_COLLISION``（含 ``colliding_object_id``）/
             ``NEIGHBOR_BASE_COLLISION``（含 ``colliding_neighbor_arm_id``）。
           - 任意一站耗尽 ``budgets.max_goal_retries`` 时记 ``GOAL_BUDGET_EXHAUSTED``
             并**整次 attempt 作废**，进入下一次 ``attempt_idx``。
        4. **入卷组装**：
           - 全部臂全部站点通过后，构造合法 ``mw.Problem``（``ik_candidates`` 默认为空列表，
             不固化生成器 IK 偏好），返回 ``(problem, trace)``，此时
             ``trace.outcome == SampleOutcome.ACCEPTED`` 且
             ``trace.accepted_attempt == attempt_idx``。
           - 若耗尽全部 ``budgets.max_world_attempts``，返回 ``(None, trace)``，此时
             ``trace.outcome == SampleOutcome.EXHAUSTED`` 且 ``trace.accepted_attempt is None``。

    输入要求：
      - ``scene_model.scene_id == recipe.scene_id == plan.scene_id``。
      - ``scene_path`` 为指向底图 ``scene.yaml`` 的绝对路径。
      - ``recipe.arm_tasks`` 覆盖 ``scene_model`` 中的全部机械臂 ID，且每条臂在
        ``recipe.initial_q`` 中均可解析出与 DOF 匹配的 ``nominal_rad``。
      - ``recipe.object_perturbations``、``extra_obstacles.placement.parent`` 与
        ``regions[*].parent`` 引用的非 ``"world"`` 物体 ID 均存在于 ``scene_model.spec.objects``。

    边界情况与失败方式：
      - 配方与 ``scene_model`` 不一致（未知臂 ID、未知物体 ID、缺失初态配置、DOF 不匹配、
        ``scene_id`` 不匹配、``scene_path`` 非绝对路径）时立即抛出 ``ValueError``，不静默降级。
      - 采样预算耗尽时**不抛出异常**，而是返回 ``(None, trace)``，由上层 ``run`` / ``dry-run``
        决定是否报错中止或继续诊断。
    """
    raise NotImplementedError
