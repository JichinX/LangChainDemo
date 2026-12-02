import DOMPurify from "dompurify";
import { marked } from "marked";

const PRESETS = {
  research: {
    task: "解释 LangGraph 的断点续跑与人工审批如何配合",
    inputs: {
      user_id: "demo-user",
      questions: ["断点续跑依赖什么机制？", "人工审批如何控制副作用？"],
      sources: [
        {
          title: "LangGraph persistence",
          content:
            "Checkpointer 按 thread id 保存图状态。Command(resume=value) 恢复中断。",
        },
        {
          title: "Human-in-the-loop",
          content: "interrupt 在副作用前暂停，人工审批后继续执行。",
        },
      ],
    },
  },
  code_repair: {
    task: "修复空值比较并生成可审查补丁",
    inputs: {
      file_path: "buggy.py",
      issue: "修复使用 == None 比较空值的问题",
      apply_changes: false,
    },
  },
  approval: {
    task: "审批一笔高金额高风险采购",
    inputs: {
      requester: "alice",
      amount: 12000,
      category: "purchase",
      risk: "high",
    },
  },
  multi_agent: {
    task: "为包含敏感账号数据的线上数据库迁移生成可执行计划",
    inputs: { user_id: "demo-user" },
  },
};

const STATUS_LABELS = {
  queued: "排队中",
  running: "运行中",
  awaiting_approval: "等待审批",
  interrupted: "已中断",
  completed: "已完成",
  rejected: "已拒绝",
  cancelling: "取消中",
  cancelled: "已取消",
  failed: "失败",
};

const ACTIVE_STATUSES = new Set(["queued", "running", "cancelling"]);
const FINAL_PROMPT_KEYS = new Set([
  "research.synthesize",
  "multi_agent.synthesize",
]);

const elements = {
  toggleHistory: document.querySelector("#toggle-history"),
  toggleWorkspace: document.querySelector("#toggle-workspace"),
  closeWorkspace: document.querySelector("#close-workspace"),
  openLabs: document.querySelector("#open-labs"),
  closeLabs: document.querySelector("#close-labs"),
  labsDialog: document.querySelector("#labs-dialog"),
  newChat: document.querySelector("#new-chat"),
  refreshRuns: document.querySelector("#refresh-runs"),
  runList: document.querySelector("#run-list"),
  runtimePill: document.querySelector("#runtime-pill"),
  sidebarModel: document.querySelector("#sidebar-model"),
  sidebarMode: document.querySelector("#sidebar-mode"),
  runScenario: document.querySelector("#run-scenario"),
  runStatus: document.querySelector("#run-status"),
  chatTitle: document.querySelector("#chat-title"),
  runIdLabel: document.querySelector("#run-id-label"),
  refreshRun: document.querySelector("#refresh-run"),
  cancelRun: document.querySelector("#cancel-run"),
  progressBar: document.querySelector("#progress-bar"),
  chatScroll: document.querySelector("#chat-scroll"),
  emptyState: document.querySelector("#empty-state"),
  runPanel: document.querySelector("#run-panel"),
  chatMessages: document.querySelector("#chat-messages"),
  approvalCard: document.querySelector("#approval-card"),
  approvalTitle: document.querySelector("#approval-title"),
  approvalSummary: document.querySelector("#approval-summary"),
  approvalPayload: document.querySelector("#approval-payload"),
  roleInput: document.querySelector("#role-input"),
  actorInput: document.querySelector("#actor-input"),
  commentInput: document.querySelector("#comment-input"),
  editsJson: document.querySelector("#edits-json"),
  approveRun: document.querySelector("#approve-run"),
  rejectRun: document.querySelector("#reject-run"),
  scenarioSelect: document.querySelector("#scenario-select"),
  executionMode: document.querySelector("#execution-mode"),
  loadExample: document.querySelector("#load-example"),
  toggleOptions: document.querySelector("#toggle-options"),
  advancedComposer: document.querySelector("#advanced-composer"),
  inputsJson: document.querySelector("#inputs-json"),
  maxSteps: document.querySelector("#max-steps"),
  taskInput: document.querySelector("#task-input"),
  startRun: document.querySelector("#start-run"),
  composerScenario: document.querySelector("#composer-scenario"),
  workspaceRunLabel: document.querySelector("#workspace-run-label"),
  workspaceMetrics: document.querySelector("#workspace-metrics"),
  workspaceFiles: document.querySelector("#workspace-files"),
  refreshFiles: document.querySelector("#refresh-files"),
  artifactCount: document.querySelector("#artifact-count"),
  artifactList: document.querySelector("#artifact-list"),
  workspacePreview: document.querySelector("#workspace-preview"),
  checkpointList: document.querySelector("#checkpoint-list"),
  rawState: document.querySelector("#raw-state"),
  checkpointId: document.querySelector("#checkpoint-id"),
  eventList: document.querySelector("#event-list"),
  liveEvents: document.querySelector("#live-events"),
  traceCounts: document.querySelector("#trace-counts"),
  traceList: document.querySelector("#trace-list"),
  scoreSummary: document.querySelector("#score-summary"),
  scoreCases: document.querySelector("#score-cases"),
  refreshScores: document.querySelector("#refresh-scores"),
  faultButtons: document.querySelector("#fault-buttons"),
  faultResult: document.querySelector("#fault-result"),
  workspaceTabs: document.querySelectorAll("[data-workspace-tab]"),
  workspacePanels: document.querySelectorAll("[data-workspace-panel]"),
  labTabs: document.querySelectorAll("[data-lab-tab]"),
  labPanels: document.querySelectorAll("[data-lab-panel]"),
  toast: document.querySelector("#toast"),
};

let scenarios = [];
let runtime = null;
let currentRun = null;
let currentRunId = null;
let eventSource = null;
let pollTimer = null;
let toastTimer = null;
let liveTraceEvents = [];
let lastTraceKey = null;
let typingTimer = null;
let typingState = null;
const animatedRuns = new Set();

function pretty(value) {
  return typeof value === "string" ? value : JSON.stringify(value ?? null, null, 2);
}

function parseJsonInput(value, label) {
  try {
    const parsed = JSON.parse(value || "{}");
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") {
      throw new Error("必须是 JSON 对象");
    }
    return parsed;
  } catch (error) {
    throw new Error(`${label}格式错误：${error.message}`);
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!response.ok) {
    let detail = `请求失败 (${response.status})`;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      // Keep status message.
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  const contentType = response.headers.get("content-type") || "";
  return contentType.includes("application/json") ? response.json() : response.text();
}

function showToast(message, isError = false) {
  window.clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.toggle("error", isError);
  elements.toast.hidden = false;
  toastTimer = window.setTimeout(() => {
    elements.toast.hidden = true;
  }, 4200);
}

function setBusy(button, busy, text) {
  if (!button.dataset.defaultText) {
    button.dataset.defaultText = button.textContent.trim();
  }
  button.disabled = busy;
  button.textContent = busy ? text : button.dataset.defaultText;
}

function scenarioTitle(name) {
  return scenarios.find((item) => item.name === name)?.title || name;
}

function statusLabel(status) {
  return STATUS_LABELS[status] || status;
}

function applyPreset(name) {
  const preset = PRESETS[name] || { task: "", inputs: {} };
  elements.taskInput.value = preset.task;
  elements.inputsJson.value = JSON.stringify(preset.inputs, null, 2);
  elements.composerScenario.textContent = scenarioTitle(name);
}

function renderScenarioOptions() {
  elements.scenarioSelect.replaceChildren();
  for (const scenario of scenarios) {
    const option = document.createElement("option");
    option.value = scenario.name;
    option.textContent = scenario.title;
    elements.scenarioSelect.append(option);
  }
  if (scenarios.length) {
    elements.scenarioSelect.value = scenarios[0].name;
    applyPreset(scenarios[0].name);
  }
}

function renderRuntime(data) {
  runtime = data;
  elements.runtimePill.classList.toggle("live", Boolean(data.llm_enabled));
  elements.runtimePill.textContent = data.llm_enabled
    ? `${data.model}${data.strict_model ? " · strict" : ""}`
    : "离线 fallback";
  elements.sidebarModel.textContent = data.model || "offline";
  elements.sidebarMode.textContent = `${data.prompt_variant || "v1"} · replay/live`;
  elements.maxSteps.value = data.default_max_steps || 16;
}

function renderRuns(runs) {
  elements.runList.replaceChildren();
  if (!runs.length) {
    const empty = document.createElement("p");
    empty.className = "empty-copy";
    empty.textContent = "暂无历史记录";
    elements.runList.append(empty);
    return;
  }
  const groups = new Map();
  for (const run of runs) {
    const updated = new Date(run.updated_at);
    const now = new Date();
    const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const yesterday = new Date(today);
    yesterday.setDate(today.getDate() - 1);
    let label = updated.toLocaleDateString();
    if (updated >= today) {
      label = "今天";
    } else if (updated >= yesterday) {
      label = "昨天";
    }
    if (!groups.has(label)) {
      groups.set(label, []);
    }
    groups.get(label).push(run);
  }

  for (const [label, groupedRuns] of groups) {
    const group = document.createElement("div");
    group.className = "run-group";
    const groupLabel = document.createElement("div");
    groupLabel.className = "run-group-label";
    groupLabel.textContent = label;
    group.append(groupLabel);
    for (const run of groupedRuns) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "run-list-item";
      button.classList.toggle("active", run.run_id === currentRunId);
      button.addEventListener("click", () => {
        void loadRun(run.run_id);
        if (window.innerWidth < 980) {
          document.body.classList.add("history-collapsed");
        }
      });
      const title = document.createElement("strong");
      title.textContent = run.task || scenarioTitle(run.scenario);
      const status = document.createElement("span");
      status.className = "list-status";
      status.textContent = statusLabel(run.status);
      const meta = document.createElement("small");
      meta.textContent = `${scenarioTitle(run.scenario)} · ${new Date(run.updated_at).toLocaleTimeString()}`;
      button.append(title, status, meta);
      group.append(button);
    }
    elements.runList.append(group);
  }
}

async function loadRuns() {
  renderRuns(await api("/runs?limit=50"));
}

function renderMarkdown(content) {
  return DOMPurify.sanitize(marked.parse(content, { breaks: true }));
}

function createMessage(role, meta, content, { markdown = false, extraClass = "" } = {}) {
  const wrapper = document.createElement("article");
  wrapper.className = `message ${role} ${extraClass}`.trim();
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = role === "user" ? "你" : "AI";
  const body = document.createElement("div");
  body.className = "message-content";
  const metaNode = document.createElement("div");
  metaNode.className = "message-meta";
  metaNode.textContent = meta;
  const contentNode = document.createElement("div");
  if (markdown) {
    contentNode.className = "markdown";
    contentNode.innerHTML = renderMarkdown(content);
  } else {
    contentNode.textContent = content;
  }
  body.append(metaNode, contentNode);
  wrapper.append(avatar, body);
  return wrapper;
}

function isChatNearBottom() {
  const remaining =
    elements.chatScroll.scrollHeight -
    elements.chatScroll.scrollTop -
    elements.chatScroll.clientHeight;
  return remaining < 120;
}

function scrollChatToBottom() {
  elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
}

function stopTyping() {
  if (typingTimer) {
    window.clearInterval(typingTimer);
    typingTimer = null;
  }
  typingState = null;
}

function updateTypingDom() {
  if (!currentRun || !typingState || typingState.runId !== currentRun.run_id) {
    return;
  }
  const typed = elements.chatMessages.querySelector(
    ".streaming-message .typing-text",
  );
  if (!typed) {
    renderChat(currentRun);
    return;
  }
  const follow = isChatNearBottom();
  typed.textContent = typingState.displayed;
  if (follow) {
    scrollChatToBottom();
  }
}

function scheduleTyping() {
  if (typingTimer) {
    return;
  }
  typingTimer = window.setInterval(() => {
    if (!typingState) {
      stopTyping();
      return;
    }
    if (typingState.queue) {
      const step = Math.min(6, Math.max(2, Math.ceil(typingState.queue.length / 100)));
      typingState.displayed += typingState.queue.slice(0, step);
      typingState.queue = typingState.queue.slice(step);
      updateTypingDom();
      return;
    }
    if (!typingState.sourceActive) {
      window.clearInterval(typingTimer);
      typingTimer = null;
      typingState = null;
      if (currentRun) {
        renderChat(currentRun);
      }
    }
  }, 16);
}

function beginTyping(runId) {
  animatedRuns.add(runId);
  typingState = {
    runId,
    queue: "",
    displayed: "",
    sourceActive: true,
  };
  scheduleTyping();
}

function enqueueToken(text) {
  if (!typingState) {
    beginTyping(currentRunId);
  }
  typingState.queue += text;
  scheduleTyping();
}

function startLocalResultTyping(run) {
  if (
    !run.result ||
    typingState?.runId === run.run_id ||
    animatedRuns.has(run.run_id)
  ) {
    return;
  }
  animatedRuns.add(run.run_id);
  typingState = {
    runId: run.run_id,
    queue: run.result,
    displayed: "",
    sourceActive: false,
  };
  scheduleTyping();
}

function renderChat(run) {
  elements.chatMessages.replaceChildren();
  elements.chatMessages.append(
    createMessage(
      "user",
      `${scenarioTitle(run.scenario)} · ${run.state?.execution_mode === "replay" ? "确定性回放" : "真实模型"}`,
      run.task,
    ),
  );

  const typingForRun = typingState?.runId === run.run_id;
  if (typingForRun) {
    const streaming = createMessage(
      "assistant",
      "正在生成",
      typingState.displayed,
      { extraClass: "streaming-message" },
    );
    streaming
      .querySelector(".message-content > div:last-child")
      .classList.add("typing-text");
    elements.chatMessages.append(streaming);
  } else if (run.result) {
    elements.chatMessages.append(
      createMessage("assistant", scenarioTitle(run.scenario), run.result, {
        markdown: true,
      }),
    );
  }
  if (run.error) {
    const errorMessage = createMessage("assistant", "运行失败", run.error, {
      extraClass: "error-message",
    });
    const actions = document.createElement("div");
    actions.className = "message-actions";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button ghost compact";
    retry.textContent = "使用原参数重试";
    retry.addEventListener("click", retryCurrentRun);
    const checkpoints = document.createElement("button");
    checkpoints.type = "button";
    checkpoints.className = "button ghost compact";
    checkpoints.textContent = "查看 Checkpoints";
    checkpoints.addEventListener("click", () => switchWorkspaceTab("checkpoints"));
    actions.append(retry, checkpoints);
    errorMessage.querySelector(".message-content").append(actions);
    elements.chatMessages.append(errorMessage);
  }
  if (run.status === "awaiting_approval") {
    elements.chatMessages.append(
      createMessage(
        "assistant",
        "人工审批",
        "智能体已暂停，请处理下方审批请求。",
        { extraClass: "approval-message" },
      ),
    );
  }
}

function renderApproval(run) {
  const approval = run.pending_approval;
  elements.approvalCard.hidden = !approval || run.status !== "awaiting_approval";
  if (!approval || run.status !== "awaiting_approval") {
    return;
  }
  const payload = approval.payload || {};
  const remaining = payload.remaining_roles || [];
  const role = remaining[0] || "";
  elements.approvalTitle.textContent = approval.title || "需要审批";
  elements.approvalSummary.textContent = remaining.length
    ? `剩余角色：${remaining.join(" → ")}`
    : "检查上下文后批准或拒绝。";
  elements.approvalPayload.textContent = pretty(payload);
  elements.roleInput.value = role;
  elements.actorInput.value = role || "reviewer";
  elements.commentInput.value = "";
  elements.editsJson.value = "{}";
  elements.approveRun.textContent = role ? `批准 ${role}` : "批准并继续";
}

function setComposerApprovalLock(locked) {
  elements.scenarioSelect.disabled = locked;
  elements.executionMode.disabled = locked;
  elements.taskInput.disabled = locked;
  elements.startRun.disabled = locked;
  elements.loadExample.disabled = locked;
  elements.taskInput.placeholder = locked
    ? "请先批准或拒绝当前任务"
    : "描述任务… Enter 发送，Shift+Enter 换行";
  elements.composerScenario.textContent = locked
    ? "当前运行等待人工审批"
    : scenarioTitle(elements.scenarioSelect.value);
}

function renderArtifacts(artifacts = []) {
  elements.artifactCount.textContent = String(artifacts.length);
  elements.artifactList.replaceChildren();
  if (!artifacts.length) {
    const empty = document.createElement("p");
    empty.className = "empty-copy";
    empty.textContent = "暂无产物";
    elements.artifactList.append(empty);
    return;
  }
  artifacts.forEach((artifact, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "file-item";
    const name = document.createElement("span");
    name.textContent = artifact.name || `artifact-${index + 1}`;
    const kind = document.createElement("small");
    kind.textContent = artifact.kind || "file";
    button.append(name, kind);
    button.addEventListener("click", () => {
      elements.workspacePreview.textContent = pretty(artifact.content);
    });
    elements.artifactList.append(button);
  });
}

function renderEvents(events = []) {
  elements.eventList.replaceChildren();
  if (!events.length) {
    const empty = document.createElement("li");
    empty.className = "empty-copy";
    empty.textContent = "等待事件";
    elements.eventList.append(empty);
    return;
  }
  for (const event of events) {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = event.node || event.type || "event";
    const time = document.createElement("time");
    time.textContent = event.timestamp
      ? new Date(event.timestamp).toLocaleTimeString()
      : "";
    item.append(name, time);
    elements.eventList.append(item);
  }
}

function renderLiveEvents() {
  elements.liveEvents.replaceChildren();
  if (!liveTraceEvents.length) {
    const empty = document.createElement("p");
    empty.className = "empty-copy";
    empty.textContent = "等待模型和工具事件";
    elements.liveEvents.append(empty);
    return;
  }
  const grouped = [];
  for (const event of liveTraceEvents.slice(-240)) {
    if (event.event === "token" && grouped.at(-1)?.event === "token") {
      grouped.at(-1).count += 1;
      grouped.at(-1).text += event.text || "";
      continue;
    }
    grouped.push({ ...event, count: 1 });
  }
  for (const event of grouped.slice(-60).reverse()) {
    const row = document.createElement("div");
    const isTool = event.event?.startsWith("tool");
    row.className = `live-event ${isTool ? "tool" : "model"}`;
    if (event.event === "token") {
      row.textContent = `tokens · ${event.count} chunks`;
    } else if (event.event === "tool_start") {
      row.textContent = `tool → ${event.name} ${JSON.stringify(event.args || {})}`;
    } else if (event.event === "tool_end") {
      row.textContent = `tool ← ${event.name} ${event.error ? "ERROR" : "ok"}`;
    } else {
      row.textContent = `${event.event} · ${event.model || event.source || ""}`;
    }
    elements.liveEvents.append(row);
  }
}

function createTraceBlock(title, tag, value) {
  const details = document.createElement("details");
  details.className = "trace-block";
  const summary = document.createElement("summary");
  const label = document.createElement("span");
  label.textContent = title;
  const code = document.createElement("code");
  code.textContent = tag;
  summary.append(label, code);
  const pre = document.createElement("pre");
  pre.textContent = pretty(value);
  details.append(summary, pre);
  return details;
}

function renderTrace(trace) {
  const counts = trace.counts || {};
  elements.traceCounts.textContent = `${counts.nodes || 0} nodes`;
  elements.traceList.replaceChildren();
  elements.workspaceMetrics.innerHTML = `
    <div><strong>${counts.model_calls || 0}</strong><small>MODELS</small></div>
    <div><strong>${counts.tool_calls || 0}</strong><small>TOOLS</small></div>
    <div><strong>${counts.nodes || 0}</strong><small>NODES</small></div>
    <div><strong>${Math.round(trace.metrics?.model_duration_ms || 0)} ms</strong><small>MODEL TIME</small></div>
  `;
  for (const call of trace.model_calls || []) {
    elements.traceList.append(
      createTraceBlock(
        `${call.scope || "model"} → ${call.model || call.source || "unknown"}`,
        call.prompt_version || "model",
        call,
      ),
    );
  }
  for (const tool of trace.tools || []) {
    elements.traceList.append(
      createTraceBlock(
        `${tool.name || "tool"} · ${tool.context || "task"}`,
        `round ${tool.round || 1}`,
        tool,
      ),
    );
  }
  if (trace.test_result) {
    elements.traceList.append(
      createTraceBlock(
        `pytest · ${trace.test_result.passed ? "passed" : "failed"}`,
        `${trace.test_result.duration_ms || 0} ms`,
        trace.test_result,
      ),
    );
  }
  if (trace.approvals?.length) {
    elements.traceList.append(
      createTraceBlock("Approvals", `${trace.approvals.length}`, trace.approvals),
    );
  }
}

async function loadTrace(run) {
  const key = `${run.run_id}:${run.state?.events?.length || 0}:${run.status}`;
  if (key === lastTraceKey) {
    return;
  }
  lastTraceKey = key;
  try {
    const trace = await api(`/runs/${encodeURIComponent(run.run_id)}/trace`);
    if (currentRunId === run.run_id) {
      if (!liveTraceEvents.length && trace.events?.length) {
        liveTraceEvents = trace.events;
        renderLiveEvents();
      }
      renderTrace(trace);
    }
  } catch (error) {
    elements.traceList.textContent = error.message;
  }
}

function renderWorkspaceFiles(files) {
  elements.workspaceFiles.replaceChildren();
  if (!files.length) {
    const empty = document.createElement("p");
    empty.className = "empty-copy";
    empty.textContent = "暂无文件";
    elements.workspaceFiles.append(empty);
    return;
  }
  for (const file of files) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "file-item";
    const name = document.createElement("span");
    name.textContent = file.path;
    const meta = document.createElement("small");
    meta.textContent = `${file.size} bytes`;
    button.append(name, meta);
    button.addEventListener("click", async () => {
      try {
        const preview = await api(
          `/workspace/file?path=${encodeURIComponent(file.path)}`,
        );
        elements.workspacePreview.textContent = preview.content;
      } catch (error) {
        showToast(error.message, true);
      }
    });
    elements.workspaceFiles.append(button);
  }
}

async function loadWorkspaceFiles() {
  try {
    renderWorkspaceFiles(await api("/workspace/files?limit=200"));
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderCheckpoints(checkpoints) {
  elements.checkpointList.replaceChildren();
  if (!checkpoints.length) {
    const empty = document.createElement("p");
    empty.className = "empty-copy";
    empty.textContent = "暂无 Checkpoint";
    elements.checkpointList.append(empty);
    return;
  }
  checkpoints.slice(0, 12).forEach((checkpoint) => {
    const item = document.createElement("div");
    item.className = "checkpoint-item";
    const name = document.createElement("span");
    name.textContent = `step ${checkpoint.step || 0} · ${checkpoint.checkpoint_id.slice(0, 10)}`;
    const meta = document.createElement("small");
    meta.textContent = checkpoint.next?.length
      ? `next: ${checkpoint.next.join(", ")}`
      : statusLabel(checkpoint.status || "completed");
    const actions = document.createElement("div");
    actions.className = "checkpoint-actions";
    const preview = document.createElement("button");
    preview.type = "button";
    preview.textContent = "查看";
    preview.addEventListener("click", () => previewCheckpoint(checkpoint.checkpoint_id));
    const fork = document.createElement("button");
    fork.type = "button";
    fork.textContent = "Fork";
    fork.addEventListener("click", () => forkCheckpoint(checkpoint.checkpoint_id));
    actions.append(preview, fork);
    item.append(name, meta, actions);
    elements.checkpointList.append(item);
  });
}

async function loadCheckpoints(runId) {
  try {
    renderCheckpoints(await api(`/runs/${encodeURIComponent(runId)}/checkpoints`));
  } catch (error) {
    showToast(error.message, true);
  }
}

async function previewCheckpoint(checkpointId) {
  if (!currentRunId) {
    return;
  }
  try {
    const checkpoint = await api(
      `/runs/${encodeURIComponent(currentRunId)}/checkpoints/${checkpointId}`,
    );
    elements.workspacePreview.textContent = pretty(checkpoint);
    switchWorkspaceTab("files");
  } catch (error) {
    showToast(error.message, true);
  }
}

async function forkCheckpoint(checkpointId) {
  if (!currentRunId) {
    return;
  }
  if (
    !window.confirm(
      "将从所选 Checkpoint 创建新分支，原运行不会被修改。是否继续？",
    )
  ) {
    return;
  }
  try {
    const forked = await api(`/runs/${encodeURIComponent(currentRunId)}/fork`, {
      method: "POST",
      body: JSON.stringify({ checkpoint_id: checkpointId, updates: {} }),
    });
    showToast(`已从 Checkpoint 分叉：${forked.run_id.slice(0, 8)}`);
    await loadRun(forked.run_id);
  } catch (error) {
    showToast(error.message, true);
  }
}

function renderScores(report) {
  elements.scoreSummary.replaceChildren();
  elements.scoreCases.replaceChildren();
  if (!report.available) {
    elements.scoreSummary.textContent = report.message || "暂无评分";
    return;
  }
  const summary = report.summary || {};
  for (const [label, value] of [
    ["Cases", `${summary.cases_passed || 0}/${summary.cases_total || 0}`],
    ["Hard", `${Math.round((summary.hard_check_pass_rate || 0) * 100)}%`],
    ["Judge", (summary.llm_judge_average ?? 0).toFixed(3)],
    ["Composite", (summary.composite_agent_score ?? 0).toFixed(3)],
  ]) {
    const card = document.createElement("div");
    card.className = "score-metric";
    card.innerHTML = `<strong>${value}</strong><small>${label}</small>`;
    elements.scoreSummary.append(card);
  }
  for (const item of report.results || []) {
    const row = document.createElement("div");
    row.className = "score-case";
    const title = document.createElement("span");
    title.textContent = item.title || item.case_id;
    const state = document.createElement("span");
    state.textContent = item.passed ? "PASS" : "FAIL";
    const judge = item.evaluators?.find((evaluator) => evaluator.key === "llm_quality");
    const score = document.createElement("strong");
    score.textContent = Number(judge?.score || 0).toFixed(2);
    row.append(title, state, score);
    elements.scoreCases.append(row);
  }
}

async function loadScores() {
  try {
    renderScores(await api("/evals/latest"));
  } catch (error) {
    elements.scoreSummary.textContent = error.message;
  }
}

function renderFaultButtons(faults) {
  elements.faultButtons.replaceChildren();
  for (const fault of faults) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "fault-button";
    button.textContent = fault.title;
    button.title = fault.description;
    button.addEventListener("click", () => runFault(fault.name, button));
    elements.faultButtons.append(button);
  }
}

async function runFault(name, button) {
  button.disabled = true;
  elements.faultResult.hidden = false;
  elements.faultResult.textContent = `运行 ${name}...`;
  try {
    const result = await api(`/faults/${encodeURIComponent(name)}`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    elements.faultResult.textContent = pretty(result);
    showToast(result.passed ? `故障演练通过：${name}` : `故障演练失败：${name}`, !result.passed);
    await loadRuns();
  } catch (error) {
    elements.faultResult.textContent = error.message;
    showToast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

function renderRun(run) {
  const followChat = isChatNearBottom();
  if (
    typingState &&
    typingState.runId === run.run_id &&
    (run.error || ["failed", "cancelled"].includes(run.status))
  ) {
    stopTyping();
  }
  if (
    run.status === "completed" &&
    run.result &&
    !typingState &&
    !animatedRuns.has(run.run_id)
  ) {
    startLocalResultTyping(run);
  }
  currentRun = run;
  currentRunId = run.run_id;
  elements.emptyState.hidden = true;
  elements.runPanel.hidden = false;
  elements.runScenario.textContent = scenarioTitle(run.scenario);
  elements.runStatus.textContent = statusLabel(run.status);
  elements.runStatus.className = `status-dot ${run.status}`;
  elements.chatTitle.textContent = scenarioTitle(run.scenario);
  elements.runIdLabel.textContent = run.run_id;
  elements.workspaceRunLabel.textContent = run.run_id.slice(0, 14);
  const progress = Math.round(Math.max(0, Math.min(1, run.progress || 0)) * 100);
  elements.progressBar.style.width = `${progress}%`;
  renderChat(run);
  renderApproval(run);
  setComposerApprovalLock(run.status === "awaiting_approval");
  renderArtifacts(run.state?.artifacts || []);
  renderEvents(run.state?.events || []);
  elements.rawState.textContent = pretty(run.state || {});
  elements.checkpointId.textContent = run.checkpoint_id
    ? `checkpoint ${run.checkpoint_id.slice(0, 10)}`
    : "checkpoint —";
  elements.cancelRun.disabled = ["completed", "rejected", "cancelled"].includes(run.status);
  void loadTrace(run);
  void loadCheckpoints(run.run_id);
  if (run.state?.artifacts?.length || !ACTIVE_STATUSES.has(run.status)) {
    void loadWorkspaceFiles();
  }
  if (ACTIVE_STATUSES.has(run.status)) {
    ensureRunStream(run.run_id);
  } else {
    closeRunStream();
  }
  schedulePoll(run.status);
  void loadRuns();
  if (followChat) {
    window.requestAnimationFrame(scrollChatToBottom);
  }
}

async function loadRun(runId, options = {}) {
  clearPoll();
  const run = await api(`/runs/${encodeURIComponent(runId)}`);
  if (typingState && typingState.runId !== run.run_id) {
    stopTyping();
  }
  liveTraceEvents = [];
  renderLiveEvents();
  renderRun(run);
  if (options.focusComposer === false) {
    return;
  }
}

function closeRunStream() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
}

function ensureRunStream(runId) {
  const url = `/runs/${encodeURIComponent(runId)}/events`;
  if (eventSource?.url.endsWith(url)) {
    return;
  }
  closeRunStream();
  eventSource = new EventSource(url);
  eventSource.onmessage = (message) => {
    try {
      const payload = JSON.parse(message.data);
      if (payload.kind === "trace") {
        liveTraceEvents.push(payload);
        renderLiveEvents();
        if (
          FINAL_PROMPT_KEYS.has(payload.key) &&
          payload.event === "token" &&
          payload.text
        ) {
          enqueueToken(payload.text);
        } else if (
          FINAL_PROMPT_KEYS.has(payload.key) &&
          payload.event === "model_end" &&
          typingState?.runId === currentRunId
        ) {
          typingState.sourceActive = false;
          scheduleTyping();
        }
        if (["model_end", "tool_end"].includes(payload.event) && currentRun) {
          lastTraceKey = null;
          void loadTrace(currentRun);
        }
        return;
      }
      if (
        payload.status === "completed" &&
        payload.result &&
        !typingState
      ) {
        startLocalResultTyping(payload);
      }
      renderRun(payload);
    } catch (error) {
      showToast(`SSE 解析失败：${error.message}`, true);
    }
  };
  eventSource.onerror = () => {
    closeRunStream();
    if (currentRun?.status && ACTIVE_STATUSES.has(currentRun.status)) {
      schedulePoll(currentRun.status);
    }
  };
}

function clearPoll() {
  window.clearTimeout(pollTimer);
  pollTimer = null;
}

function schedulePoll(status) {
  clearPoll();
  if (eventSource || !currentRunId || !ACTIVE_STATUSES.has(status)) {
    return;
  }
  pollTimer = window.setTimeout(() => {
    loadRun(currentRunId).catch((error) => showToast(error.message, true));
  }, 900);
}

async function startRun() {
  setBusy(elements.startRun, true, "…");
  try {
    stopTyping();
    const inputs = parseJsonInput(elements.inputsJson.value, "场景输入");
    const run = await api("/runs", {
      method: "POST",
      body: JSON.stringify({
        scenario: elements.scenarioSelect.value,
        task: elements.taskInput.value.trim(),
        inputs,
        max_steps: Number(elements.maxSteps.value || 16),
        execution_mode: elements.executionMode.value,
      }),
    });
    showToast(`任务已启动：${run.run_id.slice(0, 8)}`);
    liveTraceEvents = [];
    await loadRun(run.run_id);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setBusy(elements.startRun, false);
    if (currentRun?.status === "awaiting_approval") {
      setComposerApprovalLock(true);
    }
  }
}

async function retryCurrentRun() {
  if (!currentRun) {
    return;
  }
  try {
    stopTyping();
    const run = await api("/runs", {
      method: "POST",
      body: JSON.stringify({
        scenario: currentRun.scenario,
        task: currentRun.task,
        inputs: currentRun.state?.inputs || {},
        max_steps: currentRun.max_steps,
        execution_mode: currentRun.state?.execution_mode || "live",
      }),
    });
    liveTraceEvents = [];
    await loadRun(run.run_id);
  } catch (error) {
    showToast(error.message, true);
  }
}

async function submitApproval(approved) {
  if (!currentRunId) {
    return;
  }
  const button = approved ? elements.approveRun : elements.rejectRun;
  setBusy(button, true, "…");
  try {
    const edits = parseJsonInput(elements.editsJson.value, "状态修改");
    const role = elements.roleInput.value.trim();
    await api(`/runs/${encodeURIComponent(currentRunId)}/resume`, {
      method: "POST",
      body: JSON.stringify({
        approved,
        actor: elements.actorInput.value.trim() || "reviewer",
        approved_roles: approved && role ? [role] : [],
        comment: elements.commentInput.value.trim(),
        edits,
      }),
    });
    await loadRun(currentRunId);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setBusy(button, false);
  }
}

async function cancelRun() {
  if (!currentRunId) {
    return;
  }
  try {
    await api(`/runs/${encodeURIComponent(currentRunId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    await loadRun(currentRunId);
  } catch (error) {
    showToast(error.message, true);
  }
}

function newChat() {
  stopTyping();
  currentRun = null;
  currentRunId = null;
  closeRunStream();
  clearPoll();
  liveTraceEvents = [];
  lastTraceKey = null;
  elements.emptyState.hidden = false;
  elements.runPanel.hidden = true;
  elements.approvalCard.hidden = true;
  elements.runScenario.textContent = "新会话";
  elements.runStatus.textContent = "准备就绪";
  elements.runStatus.className = "status-dot";
  elements.chatTitle.textContent = "智能体工作台";
  elements.runIdLabel.textContent = "新的会话";
  elements.progressBar.style.width = "0";
  elements.workspaceRunLabel.textContent = "等待运行";
  setComposerApprovalLock(false);
  elements.taskInput.focus();
  void loadRuns();
}

function switchWorkspaceTab(name) {
  elements.workspaceTabs.forEach((button) => {
    button.classList.toggle("active", button.dataset.workspaceTab === name);
  });
  elements.workspacePanels.forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.workspacePanel === name);
  });
}

function switchLabTab(name) {
  elements.labTabs.forEach((button) => {
    button.classList.toggle("active", button.dataset.labTab === name);
  });
  elements.labPanels.forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.labPanel === name);
  });
  if (name === "score") {
    void loadScores();
  }
}

function toggleSidebar(target) {
  const targetClass = target === "history" ? "history-collapsed" : "workspace-collapsed";
  const otherClass = target === "history" ? "workspace-collapsed" : "history-collapsed";
  const willOpen = document.body.classList.contains(targetClass);
  document.body.classList.toggle(targetClass);
  if (willOpen && window.innerWidth < 980) {
    document.body.classList.add(otherClass);
  }
}

function bindEvents() {
  elements.toggleHistory.addEventListener("click", () => toggleSidebar("history"));
  elements.toggleWorkspace.addEventListener("click", () => toggleSidebar("workspace"));
  elements.closeWorkspace.addEventListener("click", () => {
    document.body.classList.add("workspace-collapsed");
  });
  elements.openLabs.addEventListener("click", () => {
    elements.labsDialog.showModal();
    void loadScores();
  });
  elements.closeLabs.addEventListener("click", () => elements.labsDialog.close());
  elements.newChat.addEventListener("click", newChat);
  elements.refreshRuns.addEventListener("click", () =>
    loadRuns().catch((error) => showToast(error.message, true)),
  );
  elements.refreshRun.addEventListener("click", () => {
    if (currentRunId) {
      loadRun(currentRunId).catch((error) => showToast(error.message, true));
    }
  });
  elements.refreshFiles.addEventListener("click", loadWorkspaceFiles);
  elements.refreshScores.addEventListener("click", loadScores);
  elements.cancelRun.addEventListener("click", cancelRun);
  elements.startRun.addEventListener("click", startRun);
  elements.loadExample.addEventListener("click", () =>
    applyPreset(elements.scenarioSelect.value),
  );
  elements.approveRun.addEventListener("click", () => submitApproval(true));
  elements.rejectRun.addEventListener("click", () => submitApproval(false));
  elements.scenarioSelect.addEventListener("change", () =>
    applyPreset(elements.scenarioSelect.value),
  );
  elements.toggleOptions.addEventListener("click", () => {
    elements.advancedComposer.hidden = !elements.advancedComposer.hidden;
  });
  elements.taskInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void startRun();
    }
  });
  elements.workspaceTabs.forEach((button) => {
    button.addEventListener("click", () => switchWorkspaceTab(button.dataset.workspaceTab));
  });
  elements.labTabs.forEach((button) => {
    button.addEventListener("click", () => switchLabTab(button.dataset.labTab));
  });
}

async function initialize() {
  bindEvents();
  try {
    const [scenarioData, runtimeData, faults, evaluation] = await Promise.all([
      api("/scenarios"),
      api("/runtime"),
      api("/faults"),
      api("/evals/latest"),
    ]);
    scenarios = scenarioData;
    renderScenarioOptions();
    renderRuntime(runtimeData);
    renderFaultButtons(faults);
    renderScores(evaluation);
    renderLiveEvents();
    await Promise.all([loadRuns(), loadWorkspaceFiles()]);
    if (window.innerWidth < 980) {
      document.body.classList.add("history-collapsed", "workspace-collapsed");
    }
  } catch (error) {
    showToast(`初始化失败：${error.message}`, true);
  }
}

void initialize();
