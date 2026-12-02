# Framework Decisions

本文档以 ADR 形式记录项目中最重要的框架和工程设计取舍。

## ADR-001：同时使用 LangChain 和 LangGraph

### Decision

LangChain 负责模型、工具、Retriever、结构化输出和组件适配；LangGraph 负责状态、控制流、持久化和人工介入。

### Rationale

两者关注点不同。只用 LangGraph 会重复实现模型和工具适配；只用 LangChain 则需要自行建设长任务状态机、Checkpoint 和审批恢复。

### Consequences

- 组件能力可以替换，不与流程代码耦合。
- 流程和副作用控制可独立测试。
- 需要明确维护两层职责，避免把 Runtime 逻辑写回 Scenario。

## ADR-002：自定义有界工具循环，而非直接 create_agent

### Decision

使用 `ToolCallingAgent` 组合 `bind_tools`、ToolMessage 和最大轮次，而不是把主流程完全交给通用 Agent。

### Rationale

项目需要：

- 与 LangGraph Checkpoint 对齐。
- 节点级预算和运行取消。
- Tool Trace 和指标。
- live/replay 双模式。
- 严格模式禁止静默 fallback。

### Consequences

- 需要维护模型消息循环。
- 换来更细粒度的观测和控制。

## ADR-003：Checkpoint 与 Store 分离

### Decision

运行内状态使用 SQLite Checkpointer；跨运行长期记忆使用 LangGraph Store。

### Rationale

- Checkpoint 是线程内可恢复状态。
- 长期记忆需要跨 thread 检索。
- 混合二者会让恢复状态无限增长。

### Consequences

- 需要明确什么数据进入 State，什么数据进入 Store。
- 当前仍依赖 SQLite，生产需要替换为共享数据库。

## ADR-004：所有危险副作用放在审批之后

### Decision

Code Repair 和 Approval 都先生成 dry-run 或审批请求，通过审批后才执行写操作。

### Rationale

模型输出不能直接作为外部副作用授权。审批是状态转换门，而不是 UI 提示。

### Consequences

- 流程节点更多。
- 审批角色和状态修改需要持久化。
- 执行节点必须再次校验授权，防止恢复绕过。

## ADR-005：硬约束与 LLM judge 分离

### Decision

状态、轨迹、审批、副作用、测试和证据使用确定性硬约束；语义质量使用 LLM judge。

### Rationale

安全边界不能被高质量文本抵消。

### Consequences

- 任一硬约束失败，案例直接失败。
- Judge 只贡献部分质量分。
- 仍需 held-out、人工标注和独立 judge 提升评测可信度。

## ADR-006：SSE 优先，轮询作为后备

### Decision

运行状态使用 LangGraph `astream` 和 SSE 推送；浏览器断线时退回轮询。

### Rationale

- 状态流是单向服务端推送。
- EventSource 部署简单。
- 轮询保证演示稳定性。

### Consequences

- 当前以状态和 Trace 事件为主，不是完整 Token-only 协议。
- 高并发 SSE 需要连接数和背压治理。

## ADR-007：Retriever 采用 Hybrid 离线方案

### Decision

使用 LangChain `Document`、`RecursiveCharacterTextSplitter`、`BaseRetriever` 和 `Embeddings` 抽象，实现词法分数与确定性哈希向量融合。

### Rationale

- 面试环境不应依赖外部 Embedding 服务。
- 结果需要可重复。
- 后续可以替换为 BM25、向量数据库或语义 Embedding。

### Consequences

- 哈希向量不是生产级语义向量。
- 当前优势是确定性和框架边界，不是开放域 RAG 效果。

## ADR-008：模型相关节点重试，副作用节点不自动重试

### Decision

模型和专家节点配置 RetryPolicy；写入、审批和外部副作用节点不自动重试。

### Rationale

瞬时模型故障适合重试，未知副作用的重复执行风险更高。

### Consequences

- 重试策略按节点语义配置。
- 外部副作用仍需业务幂等键。

## ADR-009：支持时间旅行 Fork

### Decision

从历史 Checkpoint 向新 thread 写入选中状态，并从该状态下一节点继续。

### Rationale

时间旅行不是简单重跑输入，而是保留历史状态并创建可追踪分支。

### Consequences

- 新运行记录 `forked_from` 和 `forked_checkpoint`。
- 分叉运行与原运行共享历史前缀，但后续状态独立。

## ADR-010：单进程 SQLite 作为演示边界

### Decision

当前任务调度使用进程内 `asyncio.Task`，持久化使用 SQLite。

### Rationale

降低本地运行门槛，适合面试和功能验证。

### Consequences

- 不支持多 worker 共享任务所有权。
- 高并发需要队列、租约、分布式锁和数据库升级。
- 当前不宣称生产级高可用。
