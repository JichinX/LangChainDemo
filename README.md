# LangChain + LangGraph Agent 练习平台

这个项目用同一套运行时实现四个可独立调用的 agent 场景，重点练习长任务、断点续跑和强可控，而不是为每个场景复制一套执行逻辑。

## 场景

| 场景 | 能力示例 | 关键 LangGraph 特性 |
| --- | --- | --- |
| `research` | 问题规划、并行检索、证据汇总、草稿审批 | `Send` 并行 fan-out、条件循环 |
| `code_repair` | 代码检查、补丁生成、审批、安全写入、AST 验证 | `interrupt`、受控工具副作用 |
| `approval` | 金额/风险策略、人工决策、幂等执行 | `Command(resume=...)`、持久化状态 |
| `multi_agent` | Supervisor 分发角色、并行协作、意见聚合、人工审核 | Supervisor + 并行子任务 + reducer |

未配置 `OPENAI_API_KEY` 时，所有场景使用确定性的本地 fallback，因此不联网也能完整演示和测试。配置模型后，场景会通过统一的 LangChain `ChatPromptTemplate | ChatOpenAI | StrOutputParser` 链路生成内容；模型失败或超时会自动回退。

## 架构

```text
FastAPI / CLI
      |
AgentPlatform                 运行索引、后台任务、取消、恢复、历史
      |
LangGraph StateGraph          检查点、interrupt、条件路由、并行 fan-out
      |
Scenario                      research / code_repair / approval / multi_agent
      |
Shared runtime                状态 reducer、节点追踪、审批门、预算、模型、工具
```

公共能力位于 `agent_platform/runtime` 和 `agent_platform/scenarios/base.py`。新增场景只需要：

1. 实现 `Scenario.build()`。
2. 使用 `dependencies.node()` 包装长耗时节点，获得预算、取消和事件追踪。
3. 使用公共 `make_approval_preparer()` 与 `approval_gate` 保护副作用。
4. 在 `builtin_scenarios()` 注册场景。

## 启动

```bash
uv sync --all-groups
uv run uvicorn main:app --reload
```

打开 `http://127.0.0.1:8000` 使用简易智能体控制台：

- 从四个场景中选择任务，并编辑场景 JSON 输入。
- 查看运行进度、节点轨迹、审批上下文、最终结果和产物。
- 对多审批角色工作流逐角色批准；支持拒绝、取消和人工修改状态。
- 通过 `http://127.0.0.1:8000/docs` 查看完整 API。

前端为同源原生 HTML/CSS/JavaScript，不需要 Node 构建或外部 CDN，文件位于
`agent_platform/web`。

也可以直接运行四个离线演示：

```bash
uv run python demo.py
```

只运行某个场景：

```bash
uv run python demo.py research
uv run python demo.py code_repair
```

## API 流程

创建任务会立即返回 `202` 和 `run_id`，任务在后台执行：

```bash
curl -X POST http://127.0.0.1:8000/runs \
  -H 'Content-Type: application/json' \
  -d '{
    "scenario": "approval",
    "task": "审批 8800 元采购",
    "inputs": {"requester": "alice", "amount": 8800, "risk": "medium"}
  }'
```

轮询运行状态：

```bash
curl http://127.0.0.1:8000/runs/RUN_ID
```

状态变为 `awaiting_approval` 后批准并继续：

```bash
curl -X POST http://127.0.0.1:8000/runs/RUN_ID/resume \
  -H 'Content-Type: application/json' \
  -d '{
    "approved": true,
    "actor": "reviewer",
    "approved_roles": [],
    "comment": "批准",
    "edits": {}
  }'
```

其他控制接口：

- `POST /runs/{run_id}/cancel`：取消排队、运行中或等待审批的任务。
- `GET /runs/{run_id}/history`：读取 LangGraph 检查点历史。
- `GET /runs`：列出持久化运行记录。
- `GET /scenarios`：场景注册表。

## 断点与副作用

- 检查点和运行索引默认存放在 `data/checkpoints.sqlite`。
- `thread_id` 等于 `run_id`；服务重启后可用相同运行记录继续。
- 服务停止时正在执行的运行会标记为 `interrupted`，可通过 `resume` 重试。
- 节点可能因崩溃而重跑，因此外部副作用必须使用幂等键；审批示例已展示该模式。
- 代码修复默认只生成补丁。设置 `inputs.apply_changes=true` 后，才会写入 `AGENT_WORKSPACE` 内的相对路径，路径逃逸会被拒绝。
- 写入前会校验目标仍为提交审批时的原文；目标已是批准内容时按幂等重试处理，目标被外部修改时拒绝覆盖。
- 审批响应只接受严格布尔值；字符串 `"false"` 等宽松真值不会被解释为批准。

## 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `AGENT_MODEL` | `deepseek-flash` | OpenAI 兼容模型名称 |
| `AGENT_MODEL_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址 |
| `AGENT_API_KEY_FILE` | `deepseek_api_key` | 首选密钥文件；文件内容优先于环境变量 |
| `DEEPSEEK_API_KEY` | 未设置 | 密钥文件不存在时使用的后备密钥 |
| `AGENT_USE_LLM` | 有可用 Key 时为 `true` | 显式开关模型 |
| `AGENT_MODEL_TIMEOUT_SECONDS` | `60` | 单次模型调用超时 |
| `AGENT_CHECKPOINT_DB` | `data/checkpoints.sqlite` | 检查点与运行索引数据库 |
| `AGENT_WORKSPACE` | `data/workspace` | 代码修复允许写入的根目录 |
| `AGENT_DEFAULT_MAX_STEPS` | `16` | 默认图执行步数预算；并行分支共享同一步 |

## 部署边界

- 当前运行器使用进程内 `asyncio.Task` 执行后台任务，并以单进程应用为部署前提。不要直接启用多个 Uvicorn worker 共享同一运行索引。
- 启动时会把遗留的 `queued/running/cancelling` 记录标记为 `interrupted`。多实例部署需要增加任务租约、worker 所有权和外部队列，避免一个实例误判其他实例的活跃任务。
- `max_steps` 统计图执行层级，并行 fan-out 中的多个分支共享一次递增，用于限制循环和整体推进深度，不等同于下游工具调用总次数。
- API 当前没有认证和细粒度审批授权，仅用于本地练习；公开部署前必须补充身份认证、RBAC、审计主体和密钥管理。

## 验证

```bash
uv run ruff check .
uv run pytest
```

### Agent 能力评测

项目使用 LangChain 官方 `AgentEvals` 对节点轨迹做确定性匹配，并用项目评分器检查最终结果、证据覆盖、
审批边界、产物数量、验证结果和文件副作用：

```bash
uv run python -m evals.run
```

评测报告写入 `evals/results/latest.json`。当前数据集包含 13 个能力案例，覆盖研究证据、无资料时拒绝编造、
代码补丁与安全写入、覆盖冲突、审批批准/拒绝、人工编辑、多角色协作、预算耗尽、取消、越界路径和执行中重启。

指定案例：

```bash
uv run python -m evals.run --case research_grounded --case restart_while_executing
```

如果配置了模型凭据，可以同时启用 `OpenEvals` 的 LLM-as-judge：

```bash
uv run python -m evals.run --use-llm --judge-model deepseek-flash
```

`--use-llm` 会启用严格模型模式：鉴权、超时或响应格式失败会直接让运行失败，不会静默回退到离线答案。
被测智能体和 judge 使用相同的 `base_url` 与密钥文件。

评分分为两层：

- 硬约束：状态、AgentEvals 轨迹、节点顺序、审批、证据、产物、验证和文件副作用。任一硬约束失败，该案例失败。
- LLM judge：按任务完成度、轨迹合理性、证据一致性和副作用边界给出 0–1 连续分，通过阈值为 `0.8`。
- 综合分：`0.7 × 硬约束通过率 + 0.3 × LLM judge 均分`。该分值只用于整体趋势，不能抵消硬约束失败。

审批策略要求多个角色时，例如高金额高风险采购，必须逐角色提交 `approved_roles`。系统会持续停在审批门，
直到 `manager/finance/risk_owner` 全部批准；执行节点还会再次校验授权完整性。

当前真实模型基线：

| 指标 | 结果 |
| --- | --- |
| 执行模型 / judge | `deepseek-flash` / `deepseek-flash` |
| 能力案例 | `13/13` |
| 硬约束与 judge 检查 | `134/134` |
| 硬约束通过率 | `100%` |
| LLM judge 均分 | `0.986` |
| 综合智能体分 | `0.996` |

详细输出、每个案例的 judge 理由和轨迹见 `evals/results/deepseek-latest.json`。
