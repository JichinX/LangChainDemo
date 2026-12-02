# LangChain + LangGraph Agent 项目知识点导览

本文档用于系统学习、代码走读和面试准备。它回答三个问题：

1. 这个项目到底解决了什么问题？
2. 各模块为什么这样设计？
3. 哪些能力已经实现，哪些仍然只是演示边界？

项目入口见 [README](../README.md)，面试问答见 [INTERVIEW_QA_GUIDE.md](INTERVIEW_QA_GUIDE.md)。

## 1. 一句话定位

这不是四个孤立的聊天机器人，而是一个共享底层运行时的可恢复 Agent 平台：

> 模型可以调用工具，多角色可以协作，高风险操作必须经过人工审批，图状态和长期记忆可以持久化，任务在中断、失败或服务重启后仍可恢复，并由确定性检查和 LLM judge 共同评测。

面试时最值得强调的差异化能力是：

- 长任务。
- 断点续跑。
- 人工介入。
- 副作用可控。
- 执行轨迹可观测。
- 能力可评测。

## 2. 能力全景

| 层次 | 能力 | 主要实现 |
| --- | --- | --- |
| 模型层 | DeepSeek/OpenAI 兼容模型、严格模式、超时和 fallback | `agent_platform/model.py` |
| LangChain 组件 | Prompt、ChatModel、OutputParser、Tool、Retriever、Document | `model.py`、`tools.py`、`retriever.py` |
| Agent 循环 | 模型自主工具调用、查询改写、多轮检索、工具预算 | `tool_agent.py` |
| LangGraph 编排 | 状态图、条件边、循环、并行 `Send`、子图 | `scenarios/*.py` |
| 持久化 | Checkpoint、运行索引、跨线程 Store | `runtime/service.py`、`runtime/repository.py`、`memory.py` |
| 人工控制 | `interrupt`、`Command(resume)`、多角色审批 | `runtime/nodes.py`、`scenarios/approval.py` |
| 安全副作用 | 路径限制、dry-run、原子写入、覆盖检测、幂等 | `scenarios/code_repair.py`、`tools.py` |
| 流式观测 | LangGraph `astream`、SSE、Trace Inspector | `runtime/service.py`、`api.py`、前端 |
| 故障演练 | 超时、工具错误、预算、重复恢复、文件冲突 | `fault_lab.py` |
| 能力评测 | AgentEvals、硬约束、OpenEvals judge | `evals/` |
| 简易前端 | 运行、审批、取消、轨迹、评分、故障实验 | `agent_platform/web/` |

## 3. 总体架构

```text
浏览器 / curl / Python 客户端
            |
         FastAPI
            |
      AgentPlatform
      |       |       |
  运行索引   Checkpointer  Store
      |       |       |
      +-------+-------+
            |
       LangGraph Graph
            |
   +--------+---------+----------+
   |        |         |          |
Research  CodeRepair Approval  MultiAgent
   |        |         |          |
 LangChain 测试沙箱  审批策略   Supervisor
   Tool       pytest   角色授权   专家子图
```

关键原则：

- Scenario 只定义业务流程。
- Runtime 统一处理任务生命周期、预算、取消、恢复和事件。
- LangChain 负责模型、工具、Retriever 和结构化输出。
- LangGraph 负责显式状态、控制流、持久化和人工中断。

## 4. 目录导览

```text
agent_platform/
  api.py                 FastAPI 路由、SSE、前端静态资源
  config.py              环境变量和路径配置
  domain.py              共享状态、审批结构、运行状态
  execution.py            live/replay 和故障注入上下文
  model.py                模型网关、结构化输出、工具绑定
  tool_agent.py           有界 LangChain 工具调用循环
  tools.py                检索、Diff、安全路径、原子写入
  retriever.py            LangChain Retriever 抽象
  code_tests.py           隔离工作区 pytest 执行器
  memory.py               LangGraph Store 长期记忆封装
  fault_lab.py            确定性故障实验
  runtime/
    service.py            任务、恢复、Checkpoint、SSE、Trace
    repository.py         持久化运行索引
    nodes.py              公共节点包装、预算、审批门
  scenarios/
    research.py           工具调用研究
    code_repair.py        测试驱动修复
    approval.py           多角色审批
    multi_agent.py        动态 Supervisor 和专家子图
  web/                    前端源码、Vite 配置和 dist 构建产物
evals/
  cases.py                15 个能力案例
  runner.py               运行评测和汇总
  evaluators.py           轨迹和硬约束评分
  run.py                  评测 CLI
tests/                    单元、集成、恢复、评测测试
```

建议代码走读顺序：

1. `domain.py`
2. `scenarios/base.py`
3. `runtime/nodes.py`
4. `runtime/service.py`
5. `scenarios/research.py`
6. `scenarios/code_repair.py`
7. `scenarios/approval.py`
8. `scenarios/multi_agent.py`
9. `evals/evaluators.py`
10. `web/app.js`

## 5. LangChain 负责什么

### 5.1 模型统一入口

`ModelGateway` 统一处理：

- `ChatOpenAI` 接入 DeepSeek 的 OpenAI 兼容接口。
- `ChatPromptTemplate | ChatOpenAI | StrOutputParser`。
- 模型超时、最大重试和错误记录。
- 结构化输出。
- `bind_tools`。
- live/replay 模式。
- 严格模式：评测时禁止静默 fallback。

主要代码：[model.py](../agent_platform/model.py)。

### 5.2 工具

LangkChain `@tool` 用于：

- `search_corpus`：通过 Retriever 检索资料。
- `build_unified_diff`：生成可审查补丁。
- `run_python_tests`：在隔离目录执行 pytest。

工具层还包含安全路径和原子文件写入。

### 5.3 真正有界的工具调用循环

`ToolCallingAgent` 不是一次工具调用，而是：

```text
SystemMessage + HumanMessage
  -> 模型返回 tool_calls
  -> 执行工具
  -> ToolMessage 回填
  -> 模型继续判断
  -> 输出最终结果
```

关键控制：

- 最多 3 轮。
- 有资料时必须至少调用一次检索工具。
- 工具错误会作为 ToolMessage 返回模型。
- 工具轮次耗尽后，强制进行一次不使用工具的最终回答。
- 严格模式下，无法收敛会显式失败。

主要代码：[tool_agent.py](../agent_platform/tool_agent.py)。

### 5.4 Retriever

当前 RAG 不是向量数据库方案，而是：

```text
dict sources
 -> Document
 -> RecursiveCharacterTextSplitter
 -> CorpusRetriever / HybridCorpusRetriever
 -> 词法分数 + 本地哈希向量相似度
 -> 加权融合和 top-k
 -> 模型工具结果
```

当前 Hybrid Retriever 的设计原因：

- 本地 Demo 不需要 Embedding 服务。
- 启动快、可确定复现。
- 本地哈希向量满足离线和确定性要求。
- 以后可替换为真实 Embedding、BM25 或向量数据库。
- 面试时需要说明哈希向量不是生产级语义 Embedding。

主要代码：[retriever.py](../agent_platform/retriever.py)。

## 6. LangGraph 负责什么

### 6.1 显式状态

共享 `AgentState` 包括：

- 任务、输入、执行模式和故障模式。
- 状态、步骤、进度、修订次数。
- 计划、发现、验证、事件、产物、审批。
- 当前待审批请求和最终结果。
- 合并型 `blackboard`。

Reducer 用于并行分支：

- `findings`、`events`、`artifacts`、`approvals` 使用列表追加。
- `step` 和 `progress` 使用最大值。
- `blackboard` 使用字典合并。

定义见 [domain.py](../agent_platform/domain.py)。

### 6.2 条件路由和循环

示例：

- 审批通过 → 执行或定稿。
- 审批拒绝 → 修订或拒绝结束。
- 测试失败 → 修复后重测。
- 测试次数耗尽 → 失败结束。
- 多角色需要更多审批 → 回到审批准备节点。

### 6.3 并行 `Send`

Research 将多个问题并行分发到多个 `research_question` 节点。

Multi-Agent 将动态角色并行分发到多个 `specialist_team` 节点。

并行节点返回共享 reducer 字段，避免同一步多值冲突。

### 6.4 子图

每个专家角色通过一个独立 `SpecialistState` 子图执行：

```text
specialist_context
  -> specialist_generate
  -> END
```

父图负责动态角色选择、并行调度和结果聚合。

### 6.5 Checkpointer

每个运行使用 `thread_id = run_id`。

Checkpointer 保存：

- 当前图状态。
- 下一个待执行节点。
- interrupt 信息。
- 状态历史。

服务重启或人工中断后从同一 thread 恢复。

### 6.6 Store

Store 和 Checkpointer 职责不同：

- Checkpointer：线程内执行状态。
- Store：跨线程、跨运行的长期记忆。

当前长期记忆按 `user_id` 保存：

- `last_research`
- `last_multi_agent_plan`

实现见 [memory.py](../agent_platform/memory.py)。

## 7. 运行生命周期

```text
queued
  -> running
  -> awaiting_approval
  -> running
  -> completed

异常分支：
  running -> interrupted
  running -> failed
  queued/running/awaiting -> cancelled
  awaiting -> rejected
```

启动流程：

1. API 创建运行索引。
2. 创建后台 `asyncio.Task`。
3. 使用初始状态调用 LangGraph。
4. `astream` 发布状态事件。
5. `_settle` 读取最终 Snapshot 并更新运行索引。

恢复流程：

1. 读取持久化运行记录。
2. 确认不是完成、拒绝或取消状态。
3. 从 Checkpoint 获取 Snapshot。
4. 等待审批的运行使用 `Command(resume=decision)`。
5. 中断运行使用 `None` 从下一个节点继续。

核心代码：[runtime/service.py](../agent_platform/runtime/service.py)。

## 8. Research 场景

流程：

```text
plan_research
  -> Send research_question × N
  -> synthesize_research
  -> prepare_approval
  -> approval_gate
  -> finalize_research
```

知识点：

- 问题规划。
- 并行检索。
- 模型自主调用工具。
- 查询改写。
- 工具结果去重。
- 证据和推断分离。
- 无资料时拒绝编造。
- 人工修改草稿。
- 长期记忆召回和写入。

关键代码：[research.py](../agent_platform/scenarios/research.py)。

## 9. Code Repair 场景

流程：

```text
inspect_code
  -> diagnose_code
  -> propose_patch
  -> run_patch_tests
  -> [failed] repair_patch -> run_patch_tests
  -> [passed] prepare_approval
  -> approval_gate
  -> record_patch / apply_patch
  -> verify_patch
  -> report_repair
```

关键设计：

- 默认 dry-run，只生成补丁。
- 有测试时先运行 pytest。
- 最大修复次数有限。
- 测试通过后才进入审批。
- 审批通过后才能写磁盘。
- AST 和 pytest 结果共同验证。
- 文件路径不能逃出 workspace。
- 写入前检查目标是否等于原始内容。
- 如果目标已经等于批准后的内容，视为幂等重试。
- 外部已修改的目标拒绝覆盖。
- 原子写入保留原文件权限。

关键代码：

- [code_repair.py](../agent_platform/scenarios/code_repair.py)
- [code_tests.py](../agent_platform/code_tests.py)
- [tools.py](../agent_platform/tools.py)

安全边界：

- 这不是容器级代码沙箱。
- 子进程清理了 API Key 等环境变量。
- 但没有网络隔离、CPU/内存配额和完整文件系统隔离。

## 10. Approval 场景

策略根据金额和风险生成：

- `manager`
- `finance`
- `risk_owner`

审批流程：

```text
evaluate_policy
  -> prepare_approval
  -> approval_gate
  -> validate_approval_scope
  -> [缺角色] prepare_approval
  -> [角色齐全] execute_action
```

强控制点：

- 每次审批只允许授权一个角色。
- 不在策略中的角色不能授权。
- 所有必需角色齐全后才能执行。
- 执行节点再次验证授权完整性。
- 拒绝不产生执行产物。
- 回执包含幂等键。

当前安全边界：

- 角色仍由客户端提交。
- 生产环境必须从认证身份和服务端 RBAC 推导角色。

## 11. Multi-Agent 场景

Supervisor 使用结构化输出决定角色。

核心角色：

- researcher
- critic
- planner

动态角色：

- security_reviewer
- domain_expert

流程：

```text
supervisor
  -> Send specialist_team × N
  -> synthesize_team
  -> prepare_approval
  -> approval_gate
  -> finalize_team
```

这不是无限自主生成 Agent 拓扑，而是受限角色集合内的动态选择。这个边界应在面试中主动说明。

## 12. 人工介入

公共审批门位于 [runtime/nodes.py](../agent_platform/runtime/nodes.py)。

审批响应必须是严格 JSON：

```json
{
  "approved": true,
  "actor": "reviewer",
  "approved_roles": ["manager"],
  "comment": "批准",
  "edits": {}
}
```

安全设计：

- `approved` 必须是布尔值。
- `approved_roles` 必须为字符串数组。
- `"false"` 不会被解释成批准。
- 审批修改通过 `edits` 合并到 blackboard。
- `pending_approval` 在决策后清空。
- 所有决策写入 `approvals` 历史。

## 13. SSE 和前端

### SSE

后端使用 `graph.astream(..., stream_mode="values")`。

每个状态超步会向运行订阅队列发布事件。

`GET /runs/{run_id}/events` 返回 `text/event-stream`。

前端优先使用 `EventSource`，连接失败后退回轮询。

当前 SSE 同时支持：

- 状态超步事件。
- 模型开始和结束。
- Token 增量。
- 工具开始、结束和错误。
- Prompt 版本选择。

### 前端

原生 HTML/CSS/JavaScript 源码使用 Vite 构建，采用 DeepSeek Harness 风格三栏布局。
构建结果输出到 `agent_platform/web/dist`，由 FastAPI 直接挂载；浏览器不需要访问 CDN，
运行阶段也不需要启动 Vite 或 npm 服务。

功能：

- 真实/回放 Demo。
- 左侧可收起历史会话。
- 中间聊天只展示用户任务、审批和 Markdown 最终结果。
- 右侧当前运行 Workspace 只包含文件、产物、Trace 和 Checkpoints。
- 评分和 Fault Lab 位于独立 Labs 抽屉，避免与当前运行状态混合。
- 审批期间 Composer 自动锁定，失败结果提供重试和 Checkpoint 入口。
- 场景表单。
- SSE 状态。
- 审批和修改。
- 运行列表。
- 节点轨迹。
- Trace Inspector。
- Fault Lab。
- 最新评分面板。

入口：

- [index.html](../agent_platform/web/index.html)
- [app.js](../agent_platform/web/app.js)
- [app.css](../agent_platform/web/app.css)

## 14. Demo Mode

运行模式有两种：

- `live`：允许调用真实模型。
- `replay`：强制确定性路径，不调用外部模型。

`ExecutionScope` 使用 `ContextVar` 隔离并发任务。

意义：

- 面试现场网络或 API 故障时仍可展示完整流程。
- 录制回放和真实模型能力可以明确区分。

实现：[execution.py](../agent_platform/execution.py)。

## 15. Fault Lab

五个故障：

1. 模型超时。
2. 工具错误。
3. 预算耗尽。
4. 并发重复恢复。
5. 文件被外部修改。

每个故障有预期行为：

- 严格失败。
- 错误可见。
- 无未授权副作用。
- 文件冲突时拒绝覆盖。
- 重复恢复只有一个执行成功。

实现：[fault_lab.py](../agent_platform/fault_lab.py)。

## 16. Trace Inspector

Trace 信息包括：

- 节点和耗时。
- 模型调用来源。
- 工具名称、参数、结果和轮次。
- pytest 结果。
- 审批。
- 验证记录。
- 计数摘要。

API：`GET /runs/{run_id}/trace`。

## 17. 能力评测

### 为什么需要评测

单元测试确认系统逻辑正确，但无法判断模型行为是否合理。

AgentEvals 检查执行轨迹，硬约束检查安全边界，OpenEvals judge 检查语义质量。

### 评测层次

```text
simulation 结果：达到预期状态和产物
trajectory：节点和工具顺序正确
hard checks：审批、证据、文件、验证、角色
LLM judge：任务完成度、合理性、证据一致性
```

### 评分公式

```text
案例通过 =
  所有硬约束通过
  AND judge_score >= 0.8

综合分 =
  0.7 × 硬约束通过率
  + 0.3 × judge 均分
```

硬约束失败不能被高 judge 分抵消。

### 当前基线

| 指标 | 结果 |
| --- | ---: |
| 案例 | 15/15 |
| 检查 | 159/159 |
| 硬约束 | 100% |
| Judge 均分 | 0.974 |
| 综合分 | 0.992 |

报告：[deepseek-latest.json](../evals/results/deepseek-latest.json)。

### 评测边界

- 执行模型和 judge 当前同为 DeepSeek。
- 数据集主要是功能回归集，不是大规模 held-out benchmark。
- 仍需要人工标注、独立 judge、对抗集和多次运行方差统计。

## 18. API 清单

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/ui` | 前端控制台 |
| GET | `/runtime` | 模型和运行时信息 |
| GET | `/scenarios` | 场景列表 |
| POST | `/runs` | 创建运行 |
| GET | `/runs` | 运行列表 |
| GET | `/runs/{id}` | 运行详情 |
| POST | `/runs/{id}/resume` | 审批或中断恢复 |
| POST | `/runs/{id}/cancel` | 取消运行 |
| GET | `/runs/{id}/history` | Checkpoint 历史 |
| GET | `/runs/{id}/trace` | Trace 详情 |
| GET | `/runs/{id}/events` | 状态、Token 和 Tool SSE 流 |
| GET | `/runs/{id}/checkpoints` | Checkpoint 列表 |
| GET | `/runs/{id}/checkpoints/{checkpoint_id}` | Checkpoint 详情 |
| POST | `/runs/{id}/fork` | 从历史状态创建新分支 |
| GET | `/memory/{user_id}` | 长期记忆 |
| GET | `/faults` | 故障列表 |
| POST | `/faults/{name}` | 执行故障实验 |
| GET | `/evals/latest` | 最新评分报告 |

## 19. 配置和密钥

主要配置见 [config.py](../agent_platform/config.py)。

默认模型：

- `deepseek-flash`
- `https://api.deepseek.com`

密钥优先顺序：

1. `AGENT_API_KEY_FILE` 指定文件。
2. 默认 `deepseek_api_key` 文件。
3. `DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`。

安全要求：

- 密钥文件必须加入 `.gitignore`。
- 本地文件权限应为 `0600`。
- 不要将密钥写入运行报告或前端运行信息。
- Trace 只显示模型名称和错误，不显示 Key。

## 20. 测试地图

| 测试文件 | 覆盖范围 |
| --- | --- |
| `test_platform.py` | 运行生命周期、恢复、审批、SSE、记忆、故障 |
| `test_tool_agent.py` | LangChain 工具调用循环 |
| `test_retriever.py` | Document、Splitter、BaseRetriever |
| `test_code_tests.py` | pytest 沙箱和密钥隔离 |
| `test_evals.py` | 完整能力评测回归 |
| `tests/e2e_frontend.spec.js` | 三栏布局、移动端、运行审批、Trace、Fork、评分和故障 |
| `test_tools.py` | 路径安全和原子写入 |

当前结果：

```text
42 passed
4 Playwright E2E passed
15/15 ability cases
159/159 checks
```

## 21. 新增场景指南

1. 继承 `Scenario`。
2. 定义 `ScenarioMetadata`。
3. 在 `build()` 中创建 `StateGraph[AgentState]`。
4. 使用 `dependencies.node()` 包装节点。
5. 对副作用使用公共审批门。
6. 只在 state schema 中新增真正共享的字段。
7. 为并行写入字段定义 reducer。
8. 注册到 `builtin_scenarios()`。
9. 增加单元、集成和能力评测案例。
10. 更新 README 和示例前端预设。

## 22. 已知边界

- 单进程 `asyncio.Task`，不支持多 worker 共享运行所有权。
- SQLite 适合本地演示，不适合高并发生产部署。
- 审批角色没有真实身份认证和服务端 RBAC。
- 代码测试沙箱不是容器级安全隔离。
- 哈希向量不是语义 Embedding，Hybrid 仍是离线演示方案。
- SSE 已支持 Token/Tool 事件，但未实现复杂背压。
- Judge 与执行模型同源。
- 评测集规模较小，缺少长期 held-out 回归。
- 外部副作用示例中的审批执行是模拟回执，不是真实支付或采购系统。

## 23. 一分钟项目说明模板

> 这个项目不是四个独立 Agent Demo，而是共享运行时的可恢复 Agent 平台。LangChain 负责模型、工具、Retriever 和结构化输出；LangGraph 负责状态图、并行、子图、Checkpoint、人工中断和恢复。重点解决长任务中的四个问题：状态能否保存，失败后能否继续，副作用是否受审批控制，Agent 行为是否能被稳定评测。我实现了 live/replay 演示、Trace Inspector、Fault Lab、长期记忆和前端评分面板，并用 15 个案例、159 项检查和 LLM judge 做回归验证。

## 24. 演示前检查

```bash
uv sync --all-groups
uv run ruff check .
uv run pytest
uv run uvicorn main:app --reload
```

确认：

- 首页可打开。
- replay Demo 不依赖网络。
- 审批按钮可用。
- SSE 能显示状态变化。
- Fault Lab 正常运行。
- 评分面板读取到报告。
- 密钥不会出现在页面或日志中。
