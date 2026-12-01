const PRESETS = {
  research: {
    task: "解释 LangGraph 的断点续跑与人工审批如何配合",
    inputs: {
      questions: ["断点续跑依赖什么机制？", "人工审批如何控制副作用？"],
      sources: [
        {
          title: "LangGraph persistence",
          content:
            "Checkpointer 按 thread id 保存图状态。Command(resume=value) 恢复中断。",
        },
        {
          title: "Human-in-the-loop",
          content:
            "interrupt 在副作用前暂停，人工审批后继续执行。",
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
    task: "为一次线上数据库迁移生成可执行计划，重点覆盖停机风险、回滚和验收",
    inputs: {},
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

const elements = {
  scenarioSelect: document.querySelector("#scenario-select"),
  taskInput: document.querySelector("#task-input"),
  inputsJson: document.querySelector("#inputs-json"),
  maxSteps: document.querySelector("#max-steps"),
  startRun: document.querySelector("#start-run"),
  runList: document.querySelector("#run-list"),
  refreshRuns: document.querySelector("#refresh-runs"),
  runtimePill: document.querySelector("#runtime-pill"),
  emptyState: document.querySelector("#empty-state"),
  runPanel: document.querySelector("#run-panel"),
  runScenario: document.querySelector("#run-scenario"),
  runStatus: document.querySelector("#run-status"),
  runTask: document.querySelector("#run-task"),
  runId: document.querySelector("#run-id"),
  runUpdated: document.querySelector("#run-updated"),
  refreshRun: document.querySelector("#refresh-run"),
  cancelRun: document.querySelector("#cancel-run"),
  progressLabel: document.querySelector("#progress-label"),
  progressBar: document.querySelector("#progress-bar"),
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
  resultState: document.querySelector("#result-state"),
  resultText: document.querySelector("#result-text"),
  errorText: document.querySelector("#error-text"),
  artifactCount: document.querySelector("#artifact-count"),
  artifactList: document.querySelector("#artifact-list"),
  checkpointId: document.querySelector("#checkpoint-id"),
  eventList: document.querySelector("#event-list"),
  rawState: document.querySelector("#raw-state"),
  toast: document.querySelector("#toast"),
};

let currentRunId = null;
let currentRun = null;
let pollTimer = null;
let toastTimer = null;
let scenarios = [];

function pretty(value) {
  if (typeof value === "string") {
    return value;
  }
  return JSON.stringify(value ?? null, null, 2);
}

function parseJsonInput(value, label) {
  try {
    const parsed = JSON.parse(value || "{}");
    if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") {
      throw new Error(`${label}必须是 JSON 对象`);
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
      // Keep the status-based message.
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  if (response.status === 204) {
    return null;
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

function applyPreset(name) {
  const preset = PRESETS[name] || { task: "", inputs: {} };
  elements.taskInput.value = preset.task;
  elements.inputsJson.value = JSON.stringify(preset.inputs, null, 2);
}

function scenarioTitle(name) {
  return scenarios.find((item) => item.name === name)?.title || name;
}

function statusLabel(status) {
  return STATUS_LABELS[status] || status;
}

function clearPoll() {
  window.clearTimeout(pollTimer);
  pollTimer = null;
}

function schedulePoll(status) {
  clearPoll();
  if (!currentRunId || !["queued", "running", "cancelling"].includes(status)) {
    return;
  }
  pollTimer = window.setTimeout(async () => {
    try {
      await loadRun(currentRunId, { preserveScroll: true });
    } catch (error) {
      showToast(error.message, true);
    }
  }, 900);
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

function renderRuntime(runtime) {
  elements.runtimePill.classList.toggle("live", Boolean(runtime.llm_enabled));
  elements.runtimePill.textContent = runtime.llm_enabled
    ? `${runtime.model}${runtime.strict_model ? " · strict" : ""}`
    : "离线 fallback 模式";
  elements.maxSteps.value = runtime.default_max_steps || 16;
}

function renderRuns(runs) {
  elements.runList.replaceChildren();
  if (!runs.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "暂无运行记录";
    elements.runList.append(empty);
    return;
  }

  for (const run of runs) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "run-list-item";
    button.classList.toggle("active", run.run_id === currentRunId);
    button.addEventListener("click", () => loadRun(run.run_id));

    const title = document.createElement("strong");
    title.textContent = run.task || scenarioTitle(run.scenario);
    const status = document.createElement("span");
    status.className = "list-status";
    status.textContent = statusLabel(run.status);
    const meta = document.createElement("small");
    meta.textContent = `${scenarioTitle(run.scenario)} · ${new Date(run.updated_at).toLocaleTimeString()}`;
    button.append(title, status, meta);
    elements.runList.append(button);
  }
}

function renderArtifacts(artifacts = []) {
  elements.artifactCount.textContent = String(artifacts.length);
  elements.artifactList.replaceChildren();
  if (!artifacts.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "暂无产物";
    elements.artifactList.append(empty);
    return;
  }

  artifacts.forEach((artifact, index) => {
    const details = document.createElement("details");
    details.className = "artifact";
    if (index === 0) {
      details.open = true;
    }
    const summary = document.createElement("summary");
    const name = document.createElement("span");
    name.textContent = artifact.name || `artifact-${index + 1}`;
    const kind = document.createElement("small");
    kind.textContent = artifact.kind || "file";
    summary.append(name, kind);
    const content = document.createElement("pre");
    content.textContent = pretty(artifact.content);
    details.append(summary, content);
    elements.artifactList.append(details);
  });
}

function renderEvents(events = []) {
  elements.eventList.replaceChildren();
  if (!events.length) {
    const empty = document.createElement("li");
    empty.className = "muted";
    empty.textContent = "等待节点事件";
    elements.eventList.append(empty);
    return;
  }

  for (const event of events) {
    const item = document.createElement("li");
    const node = document.createElement("span");
    node.className = "event-node";
    node.textContent = event.node || event.type || "event";
    const time = document.createElement("time");
    time.textContent = event.timestamp
      ? new Date(event.timestamp).toLocaleTimeString()
      : "";
    item.append(node, time);
    elements.eventList.append(item);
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
  elements.approvalTitle.textContent = approval.title || "需要人工审批";
  elements.approvalSummary.textContent = remaining.length
    ? `还需要角色批准：${remaining.join(" → ")}`
    : "请检查上下文后批准或拒绝。";
  elements.approvalPayload.textContent = pretty(payload);
  elements.roleInput.value = role;
  elements.actorInput.value = role || "reviewer";
  elements.commentInput.value = "";
  elements.editsJson.value = "{}";
  elements.approveRun.textContent = role ? `批准 ${role}` : "批准并继续";
}

function renderRun(run) {
  currentRun = run;
  currentRunId = run.run_id;
  elements.emptyState.hidden = true;
  elements.runPanel.hidden = false;
  elements.runScenario.textContent = scenarioTitle(run.scenario);
  elements.runStatus.textContent = statusLabel(run.status);
  elements.runStatus.className = `status-badge ${run.status}`;
  elements.runTask.textContent = run.task;
  elements.runId.textContent = run.run_id;
  elements.runUpdated.textContent = `更新于 ${new Date(run.updated_at).toLocaleTimeString()}`;

  const progress = Math.round(Math.max(0, Math.min(1, run.progress || 0)) * 100);
  elements.progressLabel.textContent = `${progress}%`;
  elements.progressBar.style.width = `${progress}%`;

  const state = run.state || {};
  const result = run.result || "";
  elements.resultState.textContent = statusLabel(run.status);
  elements.resultText.textContent = result || "运行完成后将在这里显示结果。";
  elements.errorText.hidden = !run.error;
  elements.errorText.textContent = run.error || "";
  elements.checkpointId.textContent = run.checkpoint_id
    ? `checkpoint ${run.checkpoint_id.slice(0, 12)}`
    : "checkpoint —";
  elements.rawState.textContent = pretty(state);
  renderApproval(run);
  renderArtifacts(state.artifacts || []);
  renderEvents(state.events || []);

  elements.cancelRun.disabled = ["completed", "rejected", "cancelled"].includes(
    run.status,
  );
  schedulePoll(run.status);
  void loadRuns();
}

async function loadRun(runId, options = {}) {
  clearPoll();
  const run = await api(`/runs/${encodeURIComponent(runId)}`);
  const scrollPosition = options.preserveScroll ? window.scrollY : null;
  renderRun(run);
  if (scrollPosition !== null) {
    window.scrollTo({ top: scrollPosition });
  }
}

async function loadRuns() {
  const runs = await api("/runs?limit=20");
  renderRuns(runs);
}

async function startRun() {
  setBusy(elements.startRun, true, "正在启动…");
  try {
    const inputs = parseJsonInput(elements.inputsJson.value, "场景输入");
    const maxSteps = Number(elements.maxSteps.value || 16);
    const run = await api("/runs", {
      method: "POST",
      body: JSON.stringify({
        scenario: elements.scenarioSelect.value,
        task: elements.taskInput.value.trim(),
        inputs,
        max_steps: maxSteps,
      }),
    });
    showToast(`任务已启动：${run.run_id.slice(0, 8)}`);
    await loadRun(run.run_id);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setBusy(elements.startRun, false);
  }
}

async function submitApproval(approved) {
  if (!currentRunId) {
    return;
  }
  const button = approved ? elements.approveRun : elements.rejectRun;
  setBusy(button, true, approved ? "正在继续…" : "正在拒绝…");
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
    showToast(approved ? "审批已提交" : "任务已拒绝");
    elements.approvalCard.hidden = true;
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
  setBusy(elements.cancelRun, true, "正在取消…");
  try {
    await api(`/runs/${encodeURIComponent(currentRunId)}/cancel`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    showToast("取消请求已提交");
    await loadRun(currentRunId);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setBusy(elements.cancelRun, false);
  }
}

elements.scenarioSelect.addEventListener("change", () => {
  applyPreset(elements.scenarioSelect.value);
});
elements.startRun.addEventListener("click", startRun);
elements.refreshRuns.addEventListener("click", () => {
  loadRuns().catch((error) => showToast(error.message, true));
});
elements.refreshRun.addEventListener("click", () => {
  if (currentRunId) {
    loadRun(currentRunId).catch((error) => showToast(error.message, true));
  }
});
elements.cancelRun.addEventListener("click", cancelRun);
elements.approveRun.addEventListener("click", () => submitApproval(true));
elements.rejectRun.addEventListener("click", () => submitApproval(false));

async function initialize() {
  try {
    const [scenarioData, runtime] = await Promise.all([
      api("/scenarios"),
      api("/runtime"),
    ]);
    scenarios = scenarioData;
    renderScenarioOptions();
    renderRuntime(runtime);
    await loadRuns();
  } catch (error) {
    showToast(`初始化失败：${error.message}`, true);
  }
}

void initialize();
