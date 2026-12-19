开始工作前，若以下通用约定未被自动展开，先读取：
- @[GENERAL](/home/fainic/data/my-agent-kit/human-agent-collaboration-rules/GENERAL.md)

涉及代码设计、编写、评审或测试时，先读取：
- `/home/fainic/data/my-agent-kit/human-agent-collaboration-rules/CODE.md`

## 仓库定位与边界

- 本仓库是**纯数据集生成器代码仓**（仅包含生成器代码、单测与极简 `examples/` 示例），不存放真实基准场景的 `recipes/`、`suites/`、底图或生成的数据产物（均放于外部独立数据仓库/目录）。
- 底层物理与通用格式由兄弟仓 `../multiarm-world` 提供，数据规范见 `../multiarm-world/docs/dataset-format.md`。

## 开发与协作约定

- **先声明、后实现**：本仓采用 `declare-then-fill` 工作流，先定模块边界、数据结构与公开接口声明，再填充实现。
- **用词偏好**：在沟通与注释中，使用“职责”“输入要求”“接口与行为约定”“共享规则”等具体表述，不使用笼统的“契约”（引用原文专有术语或现有标识符时除外）。
- **开发环境**：所有类型检查、静态检查与测试统一通过 `./tools/build-image` 与 `./tools/dev` 在 `multiarm-dataset-gen:dev` 容器内执行（基于 `multiarm-world:dev` 衍生），不在宿主机配置业务依赖。
- **Serena 受限视角**：按抽象边界浏览与编辑 Python 符号时，配合 Serena 使用（通过 `./tools/serena-pyright` 在容器内运行）。

## 知识库

- **统一检索 MCP**：`vela`（按 `kb` 参数区分库）
- **项目专属知识库**：`research-kb`（本仓设计脉络位于 `topics/multiarm-dataset-gen/`）
- **个人通用知识库**：`personal-kb`
- **读取原则**：**不要默认读入**；仅在用户明确提到“知识库”或要求查阅/记录时，再按需读取。
