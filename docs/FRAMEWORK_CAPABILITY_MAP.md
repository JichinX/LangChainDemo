# Framework Capability Map

本表用于面试时把“框架掌握”映射到可验证代码和测试。

## LangChain

| 能力 | 实现 | 代码 | 证据 |
| --- | --- | --- | --- |
| ChatModel | DeepSeek OpenAI 兼容接入 | `model.py` | live 评分运行 |
| PromptTemplate | 系统/人类消息模板 | `model.py` | 模型调用 |
| OutputParser | StrOutputParser | `model.py` | 文本生成 |
| Tool | `@tool` | `tools.py` | 检索、Diff、pytest |
| Tool Calling | `bind_tools` + ToolMessage | `tool_agent.py` | 真实多轮检索 |
| Structured Output | SupervisorDecision | `multi_agent.py` | 动态角色 |
| Document | 资料抽象 | `retriever.py` | Retriever 测试 |
| TextSplitter | 递归字符切分 | `retriever.py` | chunk 测试 |
| BaseRetriever | 词法/Hybrid Retriever | `retriever.py` | Retriever 测试 |
| Embeddings | 本地确定性哈希向量 | `retriever.py` | Hybrid 测试 |
| Fallback | 主/备用模型切换 | `model.py` | ModelGateway 测试 |
| Model Routing | light/primary 角色 | `model.py` | Supervisor 使用 light |
| Token Streaming | chain.astream | `model.py` | Execution event 测试 |

## LangGraph

| 能力 | 实现 | 代码 | 证据 |
| --- | --- | --- | --- |
| StateGraph | 四个业务图 | `scenarios/` | 场景测试 |
| Typed State | AgentState | `domain.py` | 全量运行 |
| Reducer | append/merge/max | `domain.py` | 并行 Research/Multi |
| Conditional Edge | 审批/测试/修复路由 | `scenarios/` | 分支测试 |
| Cycles | 审批和修复循环 | `scenarios/` | 多审批/回测 |
| Send | Research 和专家并行 | `research.py`、`multi_agent.py` | 轨迹评测 |
| Subgraph | 专家子图 | `multi_agent.py` | 动态角色测试 |
| Checkpointer | SQLite 状态持久化 | `service.py` | 重启恢复 |
| interrupt | 审批暂停 | `nodes.py` | 审批测试 |
| Command resume | 人工恢复 | `service.py` | 恢复测试 |
| State History | Checkpoint 历史 | `service.py` | Fork 测试 |
| State Fork | 新 thread 时间旅行 | `service.py` | Fork 测试 |
| astream | 状态级流 | `service.py` | SSE 测试 |
| RetryPolicy | 模型节点重试 | `base.py` | Retry 测试 |
| Store | 跨线程长期记忆 | `memory.py` | 重启记忆测试 |

## 工程能力

| 能力 | 实现 |
| --- | --- |
| Human-in-the-loop | 多角色逐次审批 |
| Side-effect safety | dry-run、路径约束、原子写入、覆盖检测 |
| Fault Injection | 超时、工具错误、预算、重复恢复、文件冲突 |
| Metrics | 模型/工具调用、耗时、字符和 Token |
| Trace | 模型、工具、节点、测试、审批 |
| Evaluation | AgentEvals + 硬约束 + OpenEvals judge |
| UI | 左历史、中聊天、右工作区 |
| Replay | 外部模型零调用的确定性演示 |

## 测试映射

| 测试 | 验证 |
| --- | --- |
| `test_tool_agent.py` | Tool Calling 和 Tool 事件 |
| `test_execution_events.py` | Token 和 ContextVar 隔离 |
| `test_model_gateway.py` | Fallback 和模型路由 |
| `test_prompts.py` | Prompt 版本与哈希 |
| `test_retriever.py` | Document、Splitter、Hybrid Retriever |
| `test_platform.py` | 生命周期、Fork、SSE、审批、记忆、Fault Lab |
| `test_code_tests.py` | pytest 沙箱和密钥隔离 |
| `test_evals.py` | 完整能力评测回归 |
| `e2e_frontend.spec.js` | 浏览器三栏布局与完整用户交互 |

## 面试展示建议

优先展示：

1. Tool Calling Trace。
2. 审批 interrupt 和恢复。
3. Checkpoint Fork。
4. Token/Tool Live Events。
5. Fault Lab。
6. 能力评分。

不要逐个罗列表格中的所有 API，而是围绕“可恢复、可控、可观测、可评测”介绍。
