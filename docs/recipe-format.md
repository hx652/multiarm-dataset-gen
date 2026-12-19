# `multiarm-dataset-gen` 配方格式、产物规范与 CLI 说明

本文档定义 `multiarm-dataset-gen` v1 的两层配方格式（`recipe.yaml`、`suite.yaml`）、输出产物规范（`manifest.yaml`、`report.yaml`、诊断 `trace` 文件）、四个无状态 CLI 命令（`run` / `dry-run` / `view` / `verify`），以及一份完整的多轮重试手工走查样例。

> 底层物理模型、`SceneSpec` 与 `Problem` YAML 规范由兄弟仓库 `multiarm-world`（`SCHEMA_VERSION = "1.0"`，v1.2 接口）提供。本生成器不向 `Problem` 写入任何生成层专有字段。

---

## 1. 两层零继承配方

配方严格拆分为两层，**不做模板继承**：

- **场景配方 `recipe.yaml`**：1 场景 1 份，只描述工位布置、物体微扰、联合初态、额外障碍、目标采样区域与每臂区域调度模式；**禁止出现 `num_goals`、`split`、`seed`**。
- **发卷清单 `suite.yaml`**：1 份总表，统一配置 `master_seed`、`robot_track`、`default_rules`、`tiers`、`splits`、`budgets` 与待运行 `recipes` 列表。

所有配方字段均开启严格校验（未知字段直接报错）。关节角字段（`nominal_rad`、`jitter_rad`）统一使用弧度 `_rad`，姿态与容差角度字段统一以 `_deg` 结尾并在落盘时转为弧度或单位四元数 `quat_xyzw`。

### 1.1 `recipe.yaml` 字段说明

```yaml
recipe_version: "1.0"
scene_id: tabletop_divider_mesh
scene: scenes/tabletop_divider_mesh/scene.yaml

object_perturbations:
  divider:
    parent: null            # 可选单层父物体 ID；null 表示相对世界系微扰
    dx_m: [-0.03, 0.03]
    dy_m: [-0.03, 0.03]
    dz_m: [0.0, 0.0]
    yaw_deg: [-10.0, 10.0]

initial_q:
  by_robot:
    ur7e:
      nominal_rad: [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
      jitter_rad: 0.08      # 标量或与 DOF 等长的列表，>= 0
  by_arm:
    arm_0:
      nominal_rad: [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
      jitter_rad: null      # 为 null 时回退到 by_robot[robot_id].jitter_rad
  clearance:
    default_margin_m: 0.01
    self_margin_m: null     # null 表示继承 default_margin_m
    environment_margin_m: null
    inter_arm_margin_m: 0.02
    overrides:
      - a: { arm: arm_0, link: base_link }
        b: { object: table }
        margin_m: 0.0

extra_obstacles:
  count_range: [0, 2]       # 闭区间 [k_min, k_max]，在 Sample 级锁死 k
  placement:
    parent: table           # "world" 或底图 object_id（单层）
    x_range_m: [-0.35, 0.35]
    y_range_m: [-0.25, 0.25]
    surface_z_m: 0.02       # parent 坐标系下的支撑面高度
    anchor: bottom          # v1 仅支持 bottom（落盘自动抬升 height/2）
    yaw_deg_range: [-180.0, 180.0]
  templates:
    - name: small_box
      shape: box            # v1 仅支持 box / cylinder
      weight: 1.0
      size_x_range_m: [0.06, 0.12]
      size_y_range_m: [0.06, 0.12]
      size_z_range_m: [0.08, 0.18]
      rgba: [0.7, 0.3, 0.2, 1.0]
    - name: tall_cyl
      shape: cylinder
      weight: 1.0
      radius_range_m: [0.03, 0.06]
      length_range_m: [0.10, 0.22]

regions:
  shared_center:
    parent: table           # "world" 或底图 object_id
    box_min_m: [-0.15, -0.15, 0.12]
    box_max_m: [0.15, 0.15, 0.28]  # 允许某轴 min == max（零厚平面/线段区域）
    nominal_rpy_deg: [180.0, 0.0, 0.0]
    yaw_deg_range: [-180.0, 180.0]
    tilt_max_deg: 20.0      # 工具 +Z 轴球冠均匀倾角上限，范围 [0, 180]
  left_private:
    parent: table
    box_min_m: [-0.45, -0.20, 0.12]
    box_max_m: [-0.20, 0.20, 0.28]
    nominal_rpy_deg: [180.0, 0.0, 0.0]
    yaw_deg_range: [-180.0, 180.0]
    tilt_max_deg: 20.0

arm_tasks:
  arm_0:
    mode: alternating       # pool_random | alternating
    pool_a:
      - { region_id: shared_center, weight: 1.0 }
    pool_b:
      - { region_id: left_private, weight: 1.0 }
  arm_1:
    mode: pool_random
    pool:
      - { region_id: shared_center, weight: 1.0 }
      - { region_id: left_private, weight: 1.0 }
    avoid_consecutive_same: true
```

#### 关键校验规则

| 模块 | 校验规则 |
| --- | --- |
| `scene` | 相对路径相对于 `recipe.yaml` 所在目录解析，传给 `multiarm_world` 时转为绝对路径。 |
| `object_perturbations` | 仅支持单层 `parent`：不得自指，不得形成两层及以上父子链；所有 `(min, max)` 区间须满足 `min <= max`。落盘时全部展开为世界系 `pose_overrides.objects`。 |
| `initial_q` | `by_arm` 与 `by_robot` 至少填一个；运行时优先按 `arm_id` 查 `by_arm`，未指定项回退到 `by_robot[robot_id]`。`clearance` 映射到 `multiarm_world.ClearancePolicy`；所有 margin 须有限且 `>= 0`。 |
| `extra_obstacles` | 仅支持 `shape: box | cylinder` 与 `anchor: bottom`。若 `count_range[1] > 0`，必须同时提供 `placement` 与非空 `templates`；所有模板尺寸 `min > 0`、`min <= max`、`weight > 0`、模板 `name` 唯一。 |
| `regions` | 非空；`box_min_m[i] <= box_max_m[i]`（允许相等以表达零厚平面/线段）；`yaw_deg_range[0] <= yaw_deg_range[1]`；`0 <= tilt_max_deg <= 180`。姿态采样固定在**工具自身 `+Z` 轴坐标系**下执行：偏航均匀抽自 `yaw_deg_range`，倾角按球冠均匀 `tilt = arccos(U(cos(tilt_max), 1))`。 |
| `arm_tasks` | 引用的 `region_id` 必须全部存在于 `regions`。`pool_random` 模式下，仅当 `len(pool) >= 2` 且所有区域 `weight` 相等时才允许 `avoid_consecutive_same: true`（防止剔除重归一化扭曲边际占比）。`alternating` 模式下，每臂在 Sample 级独立 50/50 抽取起始相位（0 从 `pool_a` 起，1 从 `pool_b` 起）并严格交替。 |

### 1.2 `suite.yaml` 字段说明

```yaml
suite_version: "1.0"
suite_name: benchmark_v1
robot_track: ur7e
master_seed: 20261219

default_rules:
  position_tolerance_m: 0.005
  orientation_tolerance_deg: 5.0
  must_stop: false
  return_home: true
  home_joint_tolerance_deg: 2.0
  home_joint_tolerance_m: null

tiers:
  short: 4
  long: 10

splits:
  dev: 20
  test: 30

budgets:
  max_world_attempts: 20
  max_initial_q_retries: 100
  max_obstacle_placement_retries: 50
  max_goal_retries: 100
  dls_ik_seeds: 16
  dls_ik_max_iterations: 200
  fixed_penetration_tolerance_m: 0.0001

recipes:
  - ../recipes/tabletop_divider_mesh.yaml
```

- `tiers`：键为 tier 名，值为每臂目标数 `num_goals >= 1`。
- `splits`：键为 split 名，值为每个 `(recipe, tier)` 生成的样本数 `count >= 1`。
- `recipes`：非空路径列表，相对路径相对于 `suite.yaml` 所在目录解析。
- 确定性子流：`sha256` 基于 `(master_seed, scene_id, tier, split, sample_idx, attempt_idx, substream)` 独立派生随机流，禁用 Python `hash()`，保证不同 `tier` / `split` / `attempt_idx` 之间互不污染。

---

## 2. 输出产物规范

执行 `run` 后，在目标输出目录生成如下结构：发卷开始前统一检查 `output_dir` 与 `--overwrite`；每道 `Problem` 先写入同目录临时文件并通过 `multiarm_world.load_problem` 回环自检后再原子替换到正式路径（失败时清理临时文件）；全部题目成功后写出 `provenance/` 快照并最后发布 `report.yaml` 与 `manifest.yaml`：

```text
<output_dir>/
├── manifest.yaml                 # 扁平发卷索引（下游规划器统一入口）
├── report.yaml                   # 去偏体检报告（唯一统计投影产物）
├── provenance/
│   ├── suite.yaml                # 运行时的 suite 配方快照
│   ├── metadata.yaml             # 生成器版本、multiarm-world 版本、时间戳、git commit
│   └── recipes/
│       └── <scene_id>.yaml       # 运行时的各 scene 配方快照
├── problems/
│   └── <scene_id>/<tier>/<split>/<sample_id>.yaml
└── traces/                       # 可选：指定 --save-trace 时写出诊断 trace
    └── <suite_name>_trace.json
```

### 2.1 `manifest.yaml`

供下游规划器与 `verify` 读取的扁平清单：

```yaml
manifest_version: "1.0"
suite_name: benchmark_v1
robot_track: ur7e
master_seed: 20261219
generator_version: "0.1.0"
entries:
  - sample_id: tabletop_divider_mesh__short__dev__0000
    scene_id: tabletop_divider_mesh
    tier: short
    split: dev
    sample_idx: 0
    obstacle_count: 1
    problem: problems/tabletop_divider_mesh/short/dev/tabletop_divider_mesh__short__dev__0000.yaml
```

### 2.2 `report.yaml`

由纯函数管线 `score(trace) -> merge -> make_report` 生成的 4 组高信噪比体检指标：

1. **`world_acceptance`**：按 `(scene_id, tier, obstacle_count)` 分组统计样本总数、入卷数、耗尽丢弃数、世界尝试总数、世界接受率、整例丢弃率，以及 `obstacle_placement_retries` / `initial_q_retries` / `goal_retries` 的 P50 与 P95（采用 `linear` 线性插值；各阶段 `max_*_retries` 均表示含首次在内的最大总尝试次数，首次即成功记 `0`；未执行到的阶段记 `null` 且不参与分位数；`goal_retries` 按每站统计失败提议数）。
2. **`arm_region_stats`**：按 `(scene_id, arm_id, region_id)` 统计：
   - **主拒绝表（5 桶守恒）**：`ik_no_solution`、`self_collision`、`static_env_collision`（附 top-5 碰撞物体 ID 计数，按次数降序、ID 升序）、`neighbor_base_collision`、`passed`。五桶计数之和**严格等于**该 `(arm_id, region_id)` 发生的总 `GoalTrial` 提议次数。
   - **入卷空间展布**：仅对最终入卷（`attempt_idx == accepted_attempt`）的 `passed` 目标计算局部 X/Y/Z 展布比 `empirical_std / (L / sqrt(12))`（`empirical_std` 固定 `ddof=0`）及 5 桶左闭右开 `[a, b)`（最后一桶右闭）粗直方图；当某轴区间长度 `L == 0` 时展布比与直方图均为 `null`。
3. **`region_tvd`**：按 `(scene_id, tier, arm_id)` 统计最终入卷目标的实测区域占比、任务模式理论参照占比，以及总变差距离 `TVD = 0.5 * sum(|p_obs - p_ref|)`（当入卷目标数为 0 时 `tvd` 为 `null`）。
4. **`same_region_step_m` / `cross_region_step_m`**：仅对最终入卷样本中同一臂相邻目标之间的世界系欧氏步距，按同区/跨区分别统计 `count`、`min`、`p10`、`p50`、`p90`（`linear` 线性插值）。

### 2.3 诊断 `trace` 产物

诊断 `trace` 文件（JSON 格式）序列化 `DiagnosticBundle`，包含文件级 `format_version`、`scene_paths`、`recipes` 快照与 `traces: list[SampleTrace]`，完整保留每个样本的：

- 样本元信息（`sample_id`、`scene_id`、`tier`、`split`、`sample_idx`）
- Sample 级锁死变量（`obstacle_count`、`obstacles`、`arm_region_sequences`、`alternating_start_phases`）
- 最终结果（`outcome: accepted | exhausted`、`accepted_attempt: int | None`）
- 每次世界尝试 `world_trials`（`attempt_idx`、`succeeded`、`rejection_reason`、各阶段重试计数（未执行为 `null`）、已产生的世界参数 `pose_overrides_objects` / `extra_obstacles` / `initial_q` 以及全部 `goal_trials`）

`view --mode diagnostic` 直接消费该文件，支持两层观察：
- **`region_aggregated`**：按 `(arm_id, region_id)` 在局部坐标聚合成功/失败点云，快速发现区域偏置或死角；
- **`sample_attempt`**：按 `(sample_id, attempt_idx)` 还原该次尝试的具体世界与提议点位，排查单次失败原因。

---

## 3. CLI 命令说明

统一入口为 `multiarm-dataset-gen <command> ...`：

| 命令 | 用途 | 主要参数 |
| --- | --- | --- |
| `run` | 按 `suite.yaml` 正式发卷，写出 `problems/`、`manifest.yaml`、`report.yaml` 与 `provenance/` | `<suite>`、`--output / -o <dir>`（执行必填）、`--overwrite`、`--workers / -j <N>`、`--save-trace <path>` |
| `dry-run` | 对单份 `recipe.yaml` 做快速冒烟采样与 5 桶拒绝诊断，不写正式考题；无 `--suite` 时默认 `num_goals=4`、`tier="dry_run"`、`split="dry_run"`、`master_seed=0`、默认 `rules`/`budgets`，有 `--suite` 时继承清单配置并允许命令行覆盖 | `<recipe>`、`-n / --num-samples <N>`（默认 10）、`--suite <suite>`、`--tier <tier>`、`--split <split>`、`--seed <int>`、`--trace-out <path>` |
| `view` | 启动只读 Viser 3D 观察器（不修改任何磁盘文件）；`sample` 模式支持单份 `problem.yaml` 或数据集目录（含 `manifest.yaml`）并支持翻样本、visual/collision 切换与现场 IK 展示 | `<target>`、`--mode recipe\|diagnostic\|sample`、`--layer region_aggregated\|sample_attempt`、`--host`、`--port` |
| `verify` | 消费者侧独立验卷（只依赖 `multiarm-world`，不读取 `Recipe` 与 `report.yaml`）；采用三态结果 `PASSED \| FAILED \| INCONCLUSIVE`（数值 IK 有限预算未收敛报 `INCONCLUSIVE`，不误判题目非法），全部 `PASSED` 才返回退出码 0 | `<target>`（数据集目录或单份 `problem.yaml`）、`--workers / -j <N>`、`--penetration-tol <m>`、`--dls-seeds <N>` |

---

## 4. 手工走查样例：Attempt 0 作废 → Attempt 1 入卷

假设场景 `tabletop_divider_mesh` 有两臂（`arm_0`、`arm_1`），`tier: short`（每臂 `num_goals = 2`），`budgets.max_goal_retries = 3`，`budgets.max_world_attempts = 5`。

### 步骤 1：Sample 级锁死（`draw_plan`）

调用 `draw_plan(...)` 生成 `SamplePlan`，以下变量在整例生命周期内**永久锁死**，跨重试绝不重抽：

- `obstacle_count = 1`，锁定 1 个障碍：`obs_0`（`shape: box`，尺寸 `0.10 × 0.08 × 0.14 m`）
- `arm_0` 区域序列：`("shared_center", "left_private")`（`alternating` 起始相位锁死为 `0`）
- `arm_1` 区域序列：`("left_private", "shared_center")`

### 步骤 2：World Attempt 0（第 2 站耗尽预算 → 整例作废）

1. **世界层重抽**：按 `attempt_idx = 0` 子流微扰底图物体、为 `obs_0` 抽取支撑面摆位（经 `check_fixed_penetration` 通过，耗时 `obstacle_placement_retries = 1`），再联合抽取两臂 `initial_q`（经完整世界 `within_world_distance(q_all, compiled_clearance)` 通过，耗时 `initial_q_retries = 2`）。
2. **`arm_0` 第 0 站（`shared_center`）**：
   - `retry_idx = 0`：姿态落在隔板附近，IK 有 4 个解但全部与隔板静态碰撞 → 记 1 条 `GoalTrial(bucket="static_env_collision", colliding_object_id="divider")`。
   - `retry_idx = 1`：IK 有 6 个解，其中 2 个无静态碰 → 记 1 条 `GoalTrial(bucket="passed", ik_solution_count=6, feasible_ik_count=2)`。第 0 站**局部成功**。
3. **`arm_0` 第 1 站（`left_private`）**：
   - `retry_idx = 0`：目标太远无 IK 解 → `GoalTrial(bucket="ik_no_solution")`。
   - `retry_idx = 1`：IK 有解但全撞 `obs_0` → `GoalTrial(bucket="static_env_collision", colliding_object_id="obs_0")`。
   - `retry_idx = 2`：IK 有解但全撞 `arm_1` 固定底座 → `GoalTrial(bucket="neighbor_base_collision", colliding_neighbor_arm_id="arm_1")`。
   - 已耗尽 `max_goal_retries = 3`！**Attempt 0 整次作废**，不再继续抽 `arm_1`，记录：
     `WorldTrial(attempt_idx=0, succeeded=False, rejection_reason="goal_budget_exhausted", failed_arm_id="arm_0", failed_goal_idx=1, goal_trials=[...5条...])`。

### 步骤 3：World Attempt 1（全过入卷）

1. **锁死不变 vs 重抽**：`obs_0` 仍是同一个 `0.10 × 0.08 × 0.14 m` 的 `box`，两臂区域序列仍严格保持 `("shared_center", "left_private")` 与 `("left_private", "shared_center")`；仅按 `attempt_idx = 1` 子流重新抽取物体微扰、`obs_0` 摆位与联合 `initial_q`。
2. **`arm_0` 第 0 站、第 1 站，以及 `arm_1` 第 0 站、第 1 站** 各自在预算内取得 `passed`（假设共产生 4 条 `passed` 与 1 条 `self_collision`，合计 5 条 `GoalTrial`）。
3. **返回结果**：`generate_one` 返回 `(problem, trace)`，其中：
   - `trace.outcome == "accepted"`
   - `trace.accepted_attempt == 1`
   - `trace.world_trials` 包含 Attempt 0（失败，5 条 `GoalTrial`）与 Attempt 1（成功，5 条 `GoalTrial`）。

### 步骤 4：`score(trace)` 如何计算

- **主拒绝表（按“一次目标提议”守恒）**：统计 `trace.world_trials` 中**全部** 10 条 `GoalTrial`（包含 Attempt 0 的 5 条与 Attempt 1 的 5 条）：
  - `passed = 5`（Attempt 0 的 1 条局部成功 + Attempt 1 的 4 条最终入卷）
  - `static_env_collision = 2`（`divider: 1`, `obs_0: 1`）
  - `ik_no_solution = 1`
  - `neighbor_base_collision = 1`
  - `self_collision = 1`
  - 五桶之和 `5 + 2 + 1 + 1 + 1 = 10 == 总 GoalTrial 数`，严格守恒。
- **区分局部成功与最终入卷**：展布比、5 桶直方图、区域占比 TVD 与相邻步距**只统计 `attempt_idx == trace.accepted_attempt`（即 Attempt 1）中每站最终入卷的 4 个目标**，Attempt 0 中虽然局部 `passed` 的 `arm_0` 第 0 站**绝不混入**入卷空间分布与步距统计。
- **世界接受率**：该样本在 `(tabletop_divider_mesh, short, k=1)` 分组中贡献 `total_samples += 1`、`accepted_samples += 1`、`total_world_attempts += 2`（世界接受率 `1 / 2 = 0.5`）。
