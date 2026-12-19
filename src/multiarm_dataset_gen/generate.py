"""Single-sample generation pipeline returning `(Problem | None, SampleTrace)`.

职责：
  实现方案 A 事务边界：单样本生成器 ``generate_one`` 不含任何 ``if dry_run:``
  分支，始终按四层随机变量生命周期执行完整采样，样本结束后一次性返回
  ``(problem, trace)``。
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import multiarm_world as mw
import numpy as np

from .config import (
    ArmLinkEndpointSpec,
    ClearanceConfig,
    CollisionEndpointSpec,
    InitialQConfig,
    ObjectPerturbationSpec,
    Recipe,
    SamplingBudgets,
    _validate_identifier,
)
from .sampling import (
    PlannedObstacle,
    SamplePlan,
    SubstreamKey,
    _quat_from_axis_angle,
    _quat_mul,
    _quat_normalize,
    make_rng,
    sample_region_pose,
)
from .trace import (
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

_BUCKET_TIE_ORDER: dict[GoalOutcomeBucket, int] = {
    GoalOutcomeBucket.SELF_COLLISION: 0,
    GoalOutcomeBucket.STATIC_ENV_COLLISION: 1,
    GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION: 2,
}


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    return _quat_from_axis_angle((0.0, 0.0, 1.0), yaw_rad)


def _to_vec3(arr: np.ndarray) -> tuple[float, float, float]:
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _to_quat4(arr: np.ndarray) -> tuple[float, float, float, float]:
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def _to_pose_record(pose: mw.Pose) -> PoseRecord:
    return PoseRecord(xyz_m=_to_vec3(pose.xyz), quat_xyzw=_to_quat4(pose.quat_xyzw))


def _serialize_overrides(overrides: dict[str, mw.Pose]) -> dict[str, PoseRecord]:
    return {obj_id: _to_pose_record(pose) for obj_id, pose in overrides.items()}


def _serialize_placed_obstacles(
    placed_specs: list[tuple[PlannedObstacle, mw.ObjectSpec]],
) -> tuple[PlacedObstacleRecord, ...]:
    return tuple(
        PlacedObstacleRecord(
            obstacle_id=planned.obstacle_id,
            shape=planned.shape,
            dimensions_m=planned.dimensions_m,
            pose=_to_pose_record(obj_spec.pose),
            rgba=planned.rgba,
        )
        for planned, obj_spec in placed_specs
    )


def _serialize_initial_q(initial_q_by_arm: dict[str, np.ndarray]) -> dict[str, tuple[float, ...]]:
    return {arm_id: tuple(float(v) for v in q) for arm_id, q in initial_q_by_arm.items()}


def _build_clearance_policy(cfg: ClearanceConfig) -> mw.ClearancePolicy:
    def _convert_endpoint(ep: CollisionEndpointSpec) -> mw.CollisionEndpoint:
        if isinstance(ep, ArmLinkEndpointSpec):
            return mw.ArmLinkRef(arm=ep.arm, link=ep.link)
        return mw.ObjectRef(object=ep.object)

    overrides = [
        mw.ClearanceOverride(
            a=_convert_endpoint(item.a),
            b=_convert_endpoint(item.b),
            margin_m=item.margin_m,
        )
        for item in cfg.overrides
    ]
    return mw.ClearancePolicy(
        default_margin_m=cfg.default_margin_m,
        self_margin_m=cfg.self_margin_m,
        environment_margin_m=cfg.environment_margin_m,
        inter_arm_margin_m=cfg.inter_arm_margin_m,
        overrides=overrides,
    )


def _resolve_arm_initial_q(
    cfg: InitialQConfig,
    arm_id: str,
    robot_id: str,
    dof: int,
) -> tuple[np.ndarray, np.ndarray]:
    by_arm = cfg.by_arm.get(arm_id)
    by_robot = cfg.by_robot.get(robot_id)

    nominal_list: list[float] | None
    jitter_val: float | list[float] | None

    if by_arm is not None:
        nominal_list = by_arm.nominal_rad
        if by_arm.jitter_rad is not None:
            jitter_val = by_arm.jitter_rad
        elif by_robot is not None:
            jitter_val = by_robot.jitter_rad
        else:
            jitter_val = 0.0
    elif by_robot is not None:
        nominal_list = by_robot.nominal_rad
        jitter_val = by_robot.jitter_rad
    else:
        raise ValueError(
            f"No initial_q entry found for arm {arm_id!r} (robot_id={robot_id!r})"
        )

    if nominal_list is None:
        raise ValueError(
            f"No nominal_rad configured for arm {arm_id!r} (robot_id={robot_id!r})"
        )
    if len(nominal_list) != dof:
        raise ValueError(
            f"initial_q nominal_rad length ({len(nominal_list)}) does not match "
            f"DOF ({dof}) for arm {arm_id!r}"
        )

    nominal = np.asarray(nominal_list, dtype=np.float64)
    if isinstance(jitter_val, list):
        if len(jitter_val) != dof:
            raise ValueError(
                f"initial_q jitter_rad length ({len(jitter_val)}) does not match "
                f"DOF ({dof}) for arm {arm_id!r}"
            )
        jitter = np.asarray(jitter_val, dtype=np.float64)
    else:
        jitter = np.full(dof, float(jitter_val), dtype=np.float64)
    return nominal, jitter


def _sample_object_overrides(
    nominal_poses: dict[str, mw.Pose],
    perturbations: dict[str, ObjectPerturbationSpec],
    rng: np.random.Generator,
) -> dict[str, mw.Pose]:
    if not perturbations:
        return {}

    overrides: dict[str, mw.Pose] = {}
    roots = sorted(obj_id for obj_id, spec in perturbations.items() if spec.parent is None)
    children = sorted(obj_id for obj_id, spec in perturbations.items() if spec.parent is not None)

    for obj_id in roots:
        spec = perturbations[obj_id]
        dx = float(rng.uniform(*spec.dx_m))
        dy = float(rng.uniform(*spec.dy_m))
        dz = float(rng.uniform(*spec.dz_m))
        yaw_rad = math.radians(float(rng.uniform(*spec.yaw_deg)))
        nom = nominal_poses[obj_id]
        new_xyz = nom.xyz + np.array([dx, dy, dz], dtype=np.float64)
        new_q = _quat_normalize(_quat_mul(_quat_from_yaw(yaw_rad), _to_quat4(nom.quat_xyzw)))
        overrides[obj_id] = mw.Pose(xyz=new_xyz, quat_xyzw=new_q)

    for obj_id in children:
        spec = perturbations[obj_id]
        assert spec.parent is not None
        parent_nom = nominal_poses[spec.parent]
        parent_cur = overrides.get(spec.parent, parent_nom)
        obj_in_parent = parent_nom.inverse() @ nominal_poses[obj_id]
        dx = float(rng.uniform(*spec.dx_m))
        dy = float(rng.uniform(*spec.dy_m))
        dz = float(rng.uniform(*spec.dz_m))
        yaw_rad = math.radians(float(rng.uniform(*spec.yaw_deg)))
        new_local_xyz = obj_in_parent.xyz + np.array([dx, dy, dz], dtype=np.float64)
        new_local_q = _quat_normalize(
            _quat_mul(_quat_from_yaw(yaw_rad), _to_quat4(obj_in_parent.quat_xyzw))
        )
        overrides[obj_id] = parent_cur @ mw.Pose(xyz=new_local_xyz, quat_xyzw=new_local_q)

    return overrides


def _make_obstacle_spec(
    planned: PlannedObstacle,
    world_pose: mw.Pose,
) -> mw.ObjectSpec:
    if planned.shape == "box":
        geom: mw.ShapeGeometry = mw.Box(size=planned.dimensions_m)
    else:
        radius, length = planned.dimensions_m
        geom = mw.Cylinder(radius=radius, length=length)
    return mw.ObjectSpec(
        id=planned.obstacle_id,
        pose=world_pose,
        shapes=[mw.ShapeSpec(geometry=geom, rgba=planned.rgba)],
    )


def _obstacle_height(planned: PlannedObstacle) -> float:
    if planned.shape == "box":
        return planned.dimensions_m[2]
    return planned.dimensions_m[1]


def _classify_proximity_hit(
    world: mw.WorldModel,
    arm_id: str,
    hit: mw.ProximityHit,
) -> tuple[GoalOutcomeBucket, str | None, str | None]:
    desc_a = world.collision_geometry(hit.geometry_pair[0])
    desc_b = world.collision_geometry(hit.geometry_pair[1])
    a_is_arm = desc_a.owner_kind == mw.GeometryOwnerKind.ARM_LINK
    b_is_arm = desc_b.owner_kind == mw.GeometryOwnerKind.ARM_LINK

    if a_is_arm and b_is_arm:
        if desc_a.arm_id == arm_id and desc_b.arm_id == arm_id:
            return (GoalOutcomeBucket.SELF_COLLISION, None, None)
        neighbor_id = desc_b.arm_id if desc_a.arm_id == arm_id else desc_a.arm_id
        return (GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION, None, neighbor_id)

    obj_id = desc_a.object_id if not a_is_arm else desc_b.object_id
    return (GoalOutcomeBucket.STATIC_ENV_COLLISION, obj_id, None)


def _attribute_all_colliding(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    arm_info: mw.ArmInfo,
    candidates_q: np.ndarray,
) -> tuple[GoalOutcomeBucket, str | None, str | None]:
    bucket_counts: Counter[GoalOutcomeBucket] = Counter()
    obj_counts: Counter[str] = Counter()
    neighbor_counts: Counter[str] = Counter()

    for idx in range(candidates_q.shape[0]):
        hit = query.first_single_arm_proximity(arm_info, candidates_q[idx], threshold_m=0.0)
        if hit is None:
            continue
        bucket, obj_id, neighbor_id = _classify_proximity_hit(world, arm_info.id, hit)
        bucket_counts[bucket] += 1
        if bucket == GoalOutcomeBucket.STATIC_ENV_COLLISION and obj_id is not None:
            obj_counts[obj_id] += 1
        elif bucket == GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION and neighbor_id is not None:
            neighbor_counts[neighbor_id] += 1

    if not bucket_counts:
        raise RuntimeError(
            f"Inconsistent collision query: check_single_arm_batch reported collision for arm "
            f"{arm_info.id!r}, but first_single_arm_proximity returned None for all "
            f"{candidates_q.shape[0]} candidates"
        )

    winning_bucket = min(
        bucket_counts.keys(),
        key=lambda b: (-bucket_counts[b], _BUCKET_TIE_ORDER[b]),
    )
    if winning_bucket == GoalOutcomeBucket.STATIC_ENV_COLLISION and obj_counts:
        win_obj = min(obj_counts.keys(), key=lambda oid: (-obj_counts[oid], oid))
        return (winning_bucket, win_obj, None)
    if winning_bucket == GoalOutcomeBucket.NEIGHBOR_BASE_COLLISION and neighbor_counts:
        win_neighbor = min(neighbor_counts.keys(), key=lambda aid: (-neighbor_counts[aid], aid))
        return (winning_bucket, None, win_neighbor)
    return (winning_bucket, None, None)


def _sample_dls_seeds(
    arm_info: mw.ArmInfo,
    num_seeds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    lows = np.empty(arm_info.dof, dtype=np.float64)
    highs = np.empty(arm_info.dof, dtype=np.float64)
    for j_idx, joint in enumerate(arm_info.effective_active_joints):
        if joint.position_limits is not None:
            lows[j_idx], highs[j_idx] = joint.position_limits
        else:
            lows[j_idx], highs[j_idx] = -math.pi, math.pi
    return rng.uniform(lows, highs, size=(num_seeds, arm_info.dof))


def _validate_inputs(
    scene_model: mw.SceneModel,
    recipe: Recipe,
    plan: SamplePlan,
    scene_path: Path,
    rules: mw.ProblemRules,
) -> tuple[mw.SceneSpec, mw.WorldModel, dict[str, tuple[np.ndarray, np.ndarray]]]:
    # Input validation: cross-check scene, recipe, plan, rules, and scene_path consistency.
    if not scene_path.is_absolute():
        raise ValueError(f"scene_path must be absolute, got {scene_path!r}")
    _validate_identifier(recipe.scene_id, "scene_id")
    _validate_identifier(plan.tier, "tier")
    _validate_identifier(plan.split, "split")
    if scene_model.scene_id != recipe.scene_id or recipe.scene_id != plan.scene_id:
        raise ValueError(
            f"scene_id mismatch: scene_model={scene_model.scene_id!r}, "
            f"recipe={recipe.scene_id!r}, plan={plan.scene_id!r}"
        )

    nominal_spec = scene_model.spec
    scene_arm_ids = [arm.id for arm in nominal_spec.arms]
    scene_arm_set = set(scene_arm_ids)
    recipe_arm_set = set(recipe.arm_tasks.keys())
    if recipe_arm_set != scene_arm_set:
        missing = sorted(scene_arm_set - recipe_arm_set)
        unknown = sorted(recipe_arm_set - scene_arm_set)
        raise ValueError(
            f"recipe.arm_tasks must match scene arms exactly "
            f"(missing={missing}, unknown={unknown})"
        )

    plan_arm_set = set(plan.arm_region_sequences.keys())
    if plan_arm_set != scene_arm_set:
        raise ValueError(
            f"plan.arm_region_sequences must match scene arms exactly "
            f"(expected={sorted(scene_arm_set)}, got={sorted(plan_arm_set)})"
        )
    seq_lengths: set[int] = set()
    for arm_id, seq in plan.arm_region_sequences.items():
        if not seq:
            raise ValueError(f"plan.arm_region_sequences[{arm_id!r}] must be non-empty")
        seq_lengths.add(len(seq))
        for region_id in seq:
            if region_id not in recipe.regions:
                raise ValueError(
                    f"plan.arm_region_sequences[{arm_id!r}] references unknown "
                    f"region_id {region_id!r}"
                )
    if len(seq_lengths) > 1:
        raise ValueError(
            f"plan.arm_region_sequences must have equal length across all arms, "
            f"got lengths={sorted(seq_lengths)}"
        )

    scene_obj_ids = {obj.id for obj in nominal_spec.objects}
    seen_obs_ids: set[str] = set()
    for obs in plan.obstacles:
        if obs.obstacle_id in scene_obj_ids:
            raise ValueError(
                f"planned obstacle_id {obs.obstacle_id!r} conflicts with base scene object"
            )
        if obs.obstacle_id in seen_obs_ids:
            raise ValueError(f"duplicate planned obstacle_id {obs.obstacle_id!r}")
        seen_obs_ids.add(obs.obstacle_id)

    for obj_id, pert in recipe.object_perturbations.items():
        if obj_id not in scene_obj_ids:
            raise ValueError(
                f"object_perturbations references unknown object_id {obj_id!r}"
            )
        if pert.parent is not None and pert.parent not in scene_obj_ids:
            raise ValueError(
                f"object_perturbations[{obj_id!r}].parent references unknown "
                f"object_id {pert.parent!r}"
            )

    if (
        recipe.extra_obstacles.placement is not None
        and recipe.extra_obstacles.placement.parent != "world"
        and recipe.extra_obstacles.placement.parent not in scene_obj_ids
    ):
        raise ValueError(
            "extra_obstacles.placement.parent references unknown object_id "
            f"{recipe.extra_obstacles.placement.parent!r}"
        )

    for region_id, region in recipe.regions.items():
        if region.parent != "world" and region.parent not in scene_obj_ids:
            raise ValueError(
                f"regions[{region_id!r}].parent references unknown object_id {region.parent!r}"
            )

    # Validate ProblemRules structure and home tolerances against actual joint kinds.
    if not math.isfinite(rules.position_tolerance_m) or rules.position_tolerance_m <= 0.0:
        raise ValueError(
            f"rules.position_tolerance_m must be finite and > 0, got {rules.position_tolerance_m!r}"
        )
    if not math.isfinite(rules.orientation_tolerance_rad) or rules.orientation_tolerance_rad <= 0.0:
        raise ValueError(
            "rules.orientation_tolerance_rad must be finite and > 0, "
            f"got {rules.orientation_tolerance_rad!r}"
        )
    if rules.home_joint_tolerance_rad is not None and (
        not math.isfinite(rules.home_joint_tolerance_rad)
        or rules.home_joint_tolerance_rad <= 0.0
    ):
        raise ValueError(
            "rules.home_joint_tolerance_rad must be finite and > 0, "
            f"got {rules.home_joint_tolerance_rad!r}"
        )
    if rules.home_joint_tolerance_m is not None and (
        not math.isfinite(rules.home_joint_tolerance_m) or rules.home_joint_tolerance_m <= 0.0
    ):
        raise ValueError(
            "rules.home_joint_tolerance_m must be finite and > 0, "
            f"got {rules.home_joint_tolerance_m!r}"
        )

    nominal_world = scene_model.instantiate()
    has_angular = False
    has_linear = False
    initial_q_specs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm_id in scene_arm_ids:
        arm_info = nominal_world.arm(arm_id)
        for joint in arm_info.active_joints:
            if joint.kind in (mw.JointKind.REVOLUTE, mw.JointKind.CONTINUOUS):
                has_angular = True
            elif joint.kind == mw.JointKind.PRISMATIC:
                has_linear = True
        initial_q_specs[arm_id] = _resolve_arm_initial_q(
            recipe.initial_q, arm_id, arm_info.robot_id, arm_info.dof
        )

    if rules.return_home:
        if has_angular and rules.home_joint_tolerance_rad is None:
            raise ValueError(
                "rules.home_joint_tolerance_rad is required when return_home=True "
                "for arms with revolute/continuous joints"
            )
        if has_linear and rules.home_joint_tolerance_m is None:
            raise ValueError(
                "rules.home_joint_tolerance_m is required when return_home=True "
                "for arms with prismatic joints"
            )

    return nominal_spec, nominal_world, initial_q_specs


def _place_obstacles(
    scene_model: mw.SceneModel,
    recipe: Recipe,
    plan: SamplePlan,
    overrides: dict[str, mw.Pose],
    nominal_poses: dict[str, mw.Pose],
    budgets: SamplingBudgets,
    master_seed: int,
    attempt_idx: int,
) -> tuple[bool, int | None, list[tuple[PlannedObstacle, mw.ObjectSpec]]]:
    """Whole-batch extra obstacle placement preserving locked count and dimensions."""
    if not plan.obstacles:
        return True, None, []

    assert recipe.extra_obstacles.placement is not None
    placement = recipe.extra_obstacles.placement
    place_rng = make_rng(
        SubstreamKey(
            master_seed=master_seed,
            scene_id=recipe.scene_id,
            tier=plan.tier,
            split=plan.split,
            sample_idx=plan.sample_idx,
            attempt_idx=attempt_idx,
            substream="obstacle_placement",
        )
    )
    parent_pose = (
        mw.Pose()
        if placement.parent == "world"
        else overrides.get(placement.parent, nominal_poses[placement.parent])
    )
    obs_retries = 0
    for _batch_attempt in range(budgets.max_obstacle_placement_retries):
        batch_pairs: list[tuple[PlannedObstacle, mw.ObjectSpec]] = []
        batch_objects: list[mw.ObjectSpec] = []
        order = [int(i) for i in place_rng.permutation(len(plan.obstacles))]
        batch_ok = True
        for obs_idx in order:
            planned = plan.obstacles[obs_idx]
            local_z = placement.surface_z_m + 0.5 * _obstacle_height(planned)
            x = float(place_rng.uniform(*placement.x_range_m))
            y = float(place_rng.uniform(*placement.y_range_m))
            yaw_rad = math.radians(float(place_rng.uniform(*placement.yaw_deg_range)))
            local_pose = mw.Pose(xyz=[x, y, local_z], quat_xyzw=_quat_from_yaw(yaw_rad))
            candidate_obj = _make_obstacle_spec(planned, parent_pose @ local_pose)
            cand_world = scene_model.instantiate(
                pose_overrides=mw.PoseOverrides(objects=overrides),
                extra_obstacles=[*batch_objects, candidate_obj],
            )
            cand_query = cand_world.create_query()
            if cand_query.check_fixed_penetration(
                budgets.fixed_penetration_tolerance_m,
                involving=[mw.ObjectRef(planned.obstacle_id)],
            ):
                batch_ok = False
                break
            batch_pairs.append((planned, candidate_obj))
            batch_objects.append(candidate_obj)
        if batch_ok:
            return True, obs_retries, batch_pairs
        obs_retries += 1
    return False, obs_retries, []


def _evaluate_goal_proposal(
    world: mw.WorldModel,
    query: mw.WorldQuery,
    arm_info: mw.ArmInfo,
    initial_q: np.ndarray,
    world_pose: mw.Pose,
    budgets: SamplingBudgets,
    dls_options: mw.DlsIkOptions,
    ik_rng: np.random.Generator,
) -> tuple[GoalOutcomeBucket, str | None, str | None, int, int]:
    """Solve IK and run neutral static collision check for a single goal pose proposal."""
    if arm_info.supports_analytic_ik:
        raw_solutions = query.ik_analytic(arm_info, world_pose, reference_q=initial_q)
        valid_list = [
            raw_solutions[i]
            for i in range(raw_solutions.shape[0])
            if world.within_position_limits(arm_info, raw_solutions[i])
        ]
    else:
        seeds_q = _sample_dls_seeds(arm_info, budgets.dls_ik_seeds, ik_rng)
        dls_res = query.ik_dls_batch(arm_info, world_pose, seeds_q, dls_options)
        valid_list = [
            dls_res.q[i]
            for i in range(dls_res.q.shape[0])
            if bool(dls_res.converged[i]) and world.within_position_limits(arm_info, dls_res.q[i])
        ]

    ik_count = len(valid_list)
    if ik_count == 0:
        return (GoalOutcomeBucket.IK_NO_SOLUTION, None, None, 0, 0)

    candidates_q = np.asarray(valid_list, dtype=np.float64)
    # Neutral static check only: do NOT pass fixed_arms.
    colliding_mask = query.check_single_arm_batch(arm_info, candidates_q)
    feasible_count = int(np.count_nonzero(~colliding_mask))
    if feasible_count > 0:
        return (GoalOutcomeBucket.PASSED, None, None, ik_count, feasible_count)

    win_bucket, win_obj, win_neighbor = _attribute_all_colliding(
        world, query, arm_info, candidates_q
    )
    return (win_bucket, win_obj, win_neighbor, ik_count, 0)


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
      各层 ``max_*_retries`` 均表示**含首次在内的最大总尝试次数**，首次即成功记 ``0``；
      未执行到的阶段其重试计数与现场参数在 ``WorldTrial`` 中记为 ``None``。
      在最多 ``budgets.max_world_attempts`` 次世界尝试（``attempt_idx = 0, 1, ...``）
      内，保持 ``plan`` 锁死的障碍数量/尺寸与各臂区域序列完全不变，依次执行：
        1. **世界微扰与障碍整批摆位（World attempt 层）**：
           - 按 ``attempt_idx`` 子流微扰 ``recipe.object_perturbations`` 中的底图物体
             （单层 ``parent`` 联动在生成器内展开为世界系 ``PoseOverrides.objects``）。
           - 底图微扰穿模记 ``FIXED_PENETRATION``（``obstacle_placement_retries=None``、
             ``initial_q_retries=None``），直接结束当前 attempt。
           - 若存在 ``plan.obstacles``，按**整批重摆**策略重试最多
             ``budgets.max_obstacle_placement_retries`` 批（保持锁死数量 ``k`` 与障碍尺寸不变）：
             每批内随机打乱顺序并按 ``anchor: bottom``（沿 ``+Z`` 抬升 ``height / 2``）摆放，
             每次经 ``query.check_fixed_penetration(tolerance_m=..., involving=...)``
             校验防穿模；整批任一障碍失败则整批重摆。超预算记
             ``OBSTACLE_PLACEMENT_EXHAUSTED``（``initial_q_retries=None``）。
        2. **完整世界联合初态验收（World attempt 层）**：
           - 在包含全部 ``extra_obstacles`` 的最终完整 ``WorldModel`` 上，按
             ``recipe.initial_q``（优先 ``by_arm``、回退 ``by_robot[robot_id]``）
             联合同时抽取全臂 ``initial_q``，校验 ``world.within_position_limits``
             与 ``query.within_world_distance(q_all, compiled_clearance)``
             （含自碰、环境与臂间间距）。
           - 超出 ``budgets.max_initial_q_retries`` 记 ``INITIAL_Q_EXHAUSTED`` 并作废当前 attempt。
        3. **中立单站目标采样与 IK 验收（Goal retry + IK retry 层）**：
           - 逐臂逐站（锁死 ``plan.arm_region_sequences[arm_id][goal_idx]``）在最多
             ``budgets.max_goal_retries`` 次提议内调用 ``sample_region_pose`` 生成局部 6D 目标；
             不同臂/站点使用独立子流（``goals:<arm_id>:<goal_idx>`` 与
             ``ik_seeds:<arm_id>:<goal_idx>``），确保修改 ``dls_ik_seeds`` 不影响几何提议流。
           - 仅检验**同臂自碰 + 静态环境 + 邻臂固定底座无碰**（调用
             ``query.check_single_arm_batch(arm, Q)`` 且不传 ``fixed_arms``），绝不检验他臂
             ``initial_q`` 或他臂目标。
           - 支持解析 IK 的臂（``arm_info.supports_analytic_ik``）调用
             ``query.ik_analytic(arm, target_world, reference_q=initial_q)``（``reference_q``
             为本臂 ``initial_q`` 切片）；其余臂在全有效关节限位盒内均匀采样
             ``budgets.dls_ik_seeds`` 个种子调用 ``query.ik_dls_batch``。
           - 每次提议严格记录 1 条 ``GoalTrial``；若全部 IK 解均碰撞，调用
             ``query.first_single_arm_proximity(arm, q, threshold_m=0.0)`` 并结合
             ``world.collision_geometry(idx)`` 做多数派 5 桶归因。
           - 任意一站耗尽 ``budgets.max_goal_retries`` 时记 ``GOAL_BUDGET_EXHAUSTED``
             并**整次 attempt 作废**，进入下一次 ``attempt_idx``。
        4. **入卷组装**：
           - 全部臂全部站点通过后，构造合法 ``mw.Problem``（``ik_candidates`` 默认为空列表），
             返回 ``(problem, trace)``，此时 ``trace.outcome == SampleOutcome.ACCEPTED`` 且
             ``trace.accepted_attempt == attempt_idx``。
           - 若耗尽全部 ``budgets.max_world_attempts``，返回 ``(None, trace)``。

    输入要求：
      - ``scene_model.scene_id == recipe.scene_id == plan.scene_id``。
      - ``scene_path`` 为指向底图 ``scene.yaml`` 的绝对路径。
      - ``recipe.arm_tasks`` 覆盖 ``scene_model`` 中的全部机械臂 ID，且每条臂在
        ``recipe.initial_q`` 中均可解析出与 DOF 匹配的 ``nominal_rad``。
      - ``plan``（含手工构造的 ``SamplePlan``）引用的臂 ID 与 ``region_id`` 均须与
        ``scene_model`` 和 ``recipe`` 一致。
      - ``recipe.object_perturbations``、``extra_obstacles.placement.parent`` 与
        ``regions[*].parent`` 引用的非 ``"world"`` 物体 ID 均存在于 ``scene_model.spec.objects``。

    边界情况与失败方式：
      - 配方或 ``plan`` 与 ``scene_model`` 不一致时立即抛出 ``ValueError``，不静默降级。
      - 采样预算耗尽时**不抛出异常**，而是返回 ``(None, trace)``，由上层 ``run`` / ``dry-run``
        决定是否报错中止或继续诊断。
    """
    scene_path = Path(scene_path)
    nominal_spec, _nominal_world, initial_q_specs = _validate_inputs(
        scene_model, recipe, plan, scene_path, rules
    )
    scene_arm_ids = [arm.id for arm in nominal_spec.arms]
    nominal_poses = {obj.id: obj.pose for obj in nominal_spec.objects}
    clearance_policy = _build_clearance_policy(recipe.initial_q.clearance)
    dls_options = mw.DlsIkOptions(
        max_iterations=budgets.dls_ik_max_iterations,
        position_tolerance_m=min(1e-4, rules.position_tolerance_m),
        orientation_tolerance_rad=min(1e-3, rules.orientation_tolerance_rad),
        enforce_joint_limits=True,
    )
    obstacle_records = tuple(
        ObstacleRecord(
            obstacle_id=obs.obstacle_id,
            template_name=obs.template_name,
            shape=obs.shape,
            dimensions_m=obs.dimensions_m,
            rgba=obs.rgba,
        )
        for obs in plan.obstacles
    )

    world_trials: list[WorldTrial] = []

    for attempt_idx in range(budgets.max_world_attempts):
        # 1a. World-attempt object perturbations
        perturb_rng = make_rng(
            SubstreamKey(
                master_seed=master_seed,
                scene_id=recipe.scene_id,
                tier=plan.tier,
                split=plan.split,
                sample_idx=plan.sample_idx,
                attempt_idx=attempt_idx,
                substream="object_perturb",
            )
        )
        overrides = _sample_object_overrides(
            nominal_poses, recipe.object_perturbations, perturb_rng
        )
        override_records = _serialize_overrides(overrides)
        if overrides:
            perturbed_world = scene_model.instantiate(
                pose_overrides=mw.PoseOverrides(objects=overrides)
            )
            perturbed_query = perturbed_world.create_query()
            involving_perturbed = [mw.ObjectRef(obj_id) for obj_id in sorted(overrides.keys())]
            if perturbed_query.check_fixed_penetration(
                budgets.fixed_penetration_tolerance_m,
                involving=involving_perturbed,
            ):
                world_trials.append(
                    WorldTrial(
                        attempt_idx=attempt_idx,
                        succeeded=False,
                        rejection_reason=WorldRejectionReason.FIXED_PENETRATION,
                        obstacle_placement_retries=None,
                        initial_q_retries=None,
                        pose_overrides_objects=override_records,
                    )
                )
                continue

        # 1b. Extra obstacle whole-batch placement on supporting surface (anchor: bottom)
        obs_ok, obs_retries, placed_pairs = _place_obstacles(
            scene_model,
            recipe,
            plan,
            overrides,
            nominal_poses,
            budgets,
            master_seed,
            attempt_idx,
        )
        if not obs_ok:
            world_trials.append(
                WorldTrial(
                    attempt_idx=attempt_idx,
                    succeeded=False,
                    rejection_reason=WorldRejectionReason.OBSTACLE_PLACEMENT_EXHAUSTED,
                    obstacle_placement_retries=obs_retries,
                    initial_q_retries=None,
                    pose_overrides_objects=override_records,
                )
            )
            continue

        placed_objects = [obj_spec for _, obj_spec in placed_pairs]
        placed_obs_records = _serialize_placed_obstacles(placed_pairs)

        # 2. Final complete world + unfiltered Stage A fixed penetration + joint initial_q
        world = scene_model.instantiate(
            pose_overrides=mw.PoseOverrides(objects=overrides),
            extra_obstacles=placed_objects,
        )
        query = world.create_query()
        if query.check_fixed_penetration(budgets.fixed_penetration_tolerance_m):
            world_trials.append(
                WorldTrial(
                    attempt_idx=attempt_idx,
                    succeeded=False,
                    rejection_reason=WorldRejectionReason.FIXED_PENETRATION,
                    obstacle_placement_retries=obs_retries,
                    initial_q_retries=None,
                    pose_overrides_objects=override_records,
                    extra_obstacles=placed_obs_records,
                )
            )
            continue

        compiled_clearance = world.compile_clearance(clearance_policy)

        init_rng = make_rng(
            SubstreamKey(
                master_seed=master_seed,
                scene_id=recipe.scene_id,
                tier=plan.tier,
                split=plan.split,
                sample_idx=plan.sample_idx,
                attempt_idx=attempt_idx,
                substream="initial_q",
            )
        )
        init_q_retries = 0
        initial_q_by_arm: dict[str, np.ndarray] | None = None
        for _ in range(budgets.max_initial_q_retries):
            candidate_by_arm: dict[str, np.ndarray] = {}
            q_all = np.empty(world.total_dof, dtype=np.float64)
            limits_ok = True
            for arm_id in scene_arm_ids:
                nominal, jitter = initial_q_specs[arm_id]
                q_arm = nominal + init_rng.uniform(-jitter, jitter)
                arm_info = world.arm(arm_id)
                if not world.within_position_limits(arm_info, q_arm):
                    limits_ok = False
                    break
                candidate_by_arm[arm_id] = q_arm
                q_all[arm_info.q_slice] = q_arm
            if limits_ok and not query.within_world_distance(q_all, compiled_clearance):
                initial_q_by_arm = candidate_by_arm
                break
            init_q_retries += 1

        if initial_q_by_arm is None:
            world_trials.append(
                WorldTrial(
                    attempt_idx=attempt_idx,
                    succeeded=False,
                    rejection_reason=WorldRejectionReason.INITIAL_Q_EXHAUSTED,
                    obstacle_placement_retries=obs_retries,
                    initial_q_retries=init_q_retries,
                    pose_overrides_objects=override_records,
                    extra_obstacles=placed_obs_records,
                )
            )
            continue

        initial_q_records = _serialize_initial_q(initial_q_by_arm)

        # 3. Neutral single-station goal sampling + IK + 5-bucket attribution
        goal_trials: list[GoalTrial] = []
        arm_goals: dict[str, list[mw.Goal]] = {arm_id: [] for arm_id in scene_arm_ids}
        failed_arm_id: str | None = None
        failed_goal_idx: int | None = None

        for arm_id in scene_arm_ids:
            arm_info = world.arm(arm_id)
            initial_q = initial_q_by_arm[arm_id]
            region_seq = plan.arm_region_sequences[arm_id]

            for goal_idx, region_id in enumerate(region_seq):
                region = recipe.regions[region_id]
                parent_pose = (
                    mw.Pose() if region.parent == "world" else world.object_pose(region.parent)
                )
                # Isolated per-(arm_id, goal_idx) substreams keep geometry and IK independent.
                goal_rng = make_rng(
                    SubstreamKey(
                        master_seed=master_seed,
                        scene_id=recipe.scene_id,
                        tier=plan.tier,
                        split=plan.split,
                        sample_idx=plan.sample_idx,
                        attempt_idx=attempt_idx,
                        substream=f"goals:{arm_id}:{goal_idx}",
                    )
                )
                ik_rng = make_rng(
                    SubstreamKey(
                        master_seed=master_seed,
                        scene_id=recipe.scene_id,
                        tier=plan.tier,
                        split=plan.split,
                        sample_idx=plan.sample_idx,
                        attempt_idx=attempt_idx,
                        substream=f"ik_seeds:{arm_id}:{goal_idx}",
                    )
                )
                station_passed = False

                for retry_idx in range(budgets.max_goal_retries):
                    local_pose = sample_region_pose(region, goal_rng)
                    world_pose = parent_pose @ local_pose
                    local_xyz = _to_vec3(local_pose.xyz)
                    world_xyz = _to_vec3(world_pose.xyz)
                    world_quat = _to_quat4(world_pose.quat_xyzw)

                    win_bucket, win_obj, win_neighbor, ik_count, feasible_count = (
                        _evaluate_goal_proposal(
                            world,
                            query,
                            arm_info,
                            initial_q,
                            world_pose,
                            budgets,
                            dls_options,
                            ik_rng,
                        )
                    )
                    goal_trials.append(
                        GoalTrial(
                            attempt_idx=attempt_idx,
                            arm_id=arm_id,
                            goal_idx=goal_idx,
                            retry_idx=retry_idx,
                            region_id=region_id,
                            local_xyz_m=local_xyz,
                            world_xyz_m=world_xyz,
                            world_quat_xyzw=world_quat,
                            bucket=win_bucket,
                            colliding_object_id=win_obj,
                            colliding_neighbor_arm_id=win_neighbor,
                            ik_solution_count=ik_count,
                            feasible_ik_count=feasible_count,
                        )
                    )
                    if win_bucket == GoalOutcomeBucket.PASSED:
                        arm_goals[arm_id].append(
                            mw.Goal(parent=region.parent, local_pose=local_pose)
                        )
                        station_passed = True
                        break

                if not station_passed:
                    failed_arm_id = arm_id
                    failed_goal_idx = goal_idx
                    break

            if failed_arm_id is not None:
                break

        if failed_arm_id is not None:
            world_trials.append(
                WorldTrial(
                    attempt_idx=attempt_idx,
                    succeeded=False,
                    rejection_reason=WorldRejectionReason.GOAL_BUDGET_EXHAUSTED,
                    obstacle_placement_retries=obs_retries,
                    initial_q_retries=init_q_retries,
                    failed_arm_id=failed_arm_id,
                    failed_goal_idx=failed_goal_idx,
                    pose_overrides_objects=override_records,
                    extra_obstacles=placed_obs_records,
                    initial_q=initial_q_records,
                    goal_trials=tuple(goal_trials),
                )
            )
            continue

        # 4. All arms and all stations passed -> assemble final Problem.
        world_trials.append(
            WorldTrial(
                attempt_idx=attempt_idx,
                succeeded=True,
                rejection_reason=None,
                obstacle_placement_retries=obs_retries,
                initial_q_retries=init_q_retries,
                pose_overrides_objects=override_records,
                extra_obstacles=placed_obs_records,
                initial_q=initial_q_records,
                goal_trials=tuple(goal_trials),
            )
        )
        arm_tasks = [
            mw.ArmTask(
                id=arm_id,
                initial_q=initial_q_by_arm[arm_id],
                goals=arm_goals[arm_id],
            )
            for arm_id in scene_arm_ids
        ]
        problem = mw.Problem(
            sample_id=plan.sample_id,
            scene=scene_path,
            arms=arm_tasks,
            rules=rules,
            pose_overrides=mw.PoseOverrides(objects=overrides),
            extra_obstacles=placed_objects,
        )
        mw.validate_problem(world, problem)
        trace = SampleTrace(
            sample_id=plan.sample_id,
            scene_id=plan.scene_id,
            tier=plan.tier,
            split=plan.split,
            sample_idx=plan.sample_idx,
            obstacle_count=len(plan.obstacles),
            arm_region_sequences=dict(plan.arm_region_sequences),
            outcome=SampleOutcome.ACCEPTED,
            accepted_attempt=attempt_idx,
            world_trials=tuple(world_trials),
            obstacles=obstacle_records,
            alternating_start_phases=dict(plan.alternating_start_phases),
        )
        return problem, trace

    trace = SampleTrace(
        sample_id=plan.sample_id,
        scene_id=plan.scene_id,
        tier=plan.tier,
        split=plan.split,
        sample_idx=plan.sample_idx,
        obstacle_count=len(plan.obstacles),
        arm_region_sequences=dict(plan.arm_region_sequences),
        outcome=SampleOutcome.EXHAUSTED,
        accepted_attempt=None,
        world_trials=tuple(world_trials),
        obstacles=obstacle_records,
        alternating_start_phases=dict(plan.alternating_start_phases),
    )
    return None, trace
