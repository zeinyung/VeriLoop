/* Agent 仪表盘。
 *
 * 刻意不使用框架：整个界面只包含一条 WebSocket 流和四个 REST 端点，
 * 在这里引入构建步骤的成本会高于收益。
 */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

let apiToken = "";

const api = {
  async request(path, options = {}) {
    if (path !== "/api/health" && !apiToken) throw new Error("Enter the API token to connect");
    const token = apiToken;
    const res = await fetch(path, {
      ...options,
      headers: {
        ...options.headers,
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
    });
    if (res.status === 401 && token === apiToken) {
      apiToken = "";
      $("#auth-status").textContent = "Token rejected — reconnect";
      live.socket?.close();
    }
    if (!res.ok) throw new Error(await describe(res));
    return res.json();
  },
  get(path) {
    return this.request(path);
  },
  async post(path, body) {
    return this.request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },
  del(path) {
    return this.request(path, { method: "DELETE" });
  },
};

function websocketProtocols(token) {
  const bytes = new TextEncoder().encode(token);
  const binary = Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");
  const encoded = btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  return ["aca.v1", `aca.bearer.${encoded}`];
}

function initAuth() {
  const form = $("#auth-form");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const input = $("#auth-token");
    const token = input.value;
    if (!token.trim()) return;
    try {
      const response = await fetch("/api/runs?limit=1", {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!response.ok) throw new Error("The API token was not accepted");
      apiToken = token;
      input.value = "";
      $("#auth-status").textContent = "Connected";
      const view = location.hash.replace("#", "") || "runs";
      loaders[view]?.();
    } catch (error) {
      $("#auth-status").textContent = error.message;
    }
  });
}

async function describe(res) {
  try {
    const body = await res.json();
    return body.detail ? JSON.stringify(body.detail) : `${res.status} ${res.statusText}`;
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

/* ---------------------------------------------------------------- 辅助函数 */

const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );

const clip = (text, n = 220) => {
  const s = String(text ?? "");
  return s.length > n ? `${s.slice(0, n)}…` : s;
};

const money = (usd) => (usd >= 0.01 ? `$${usd.toFixed(3)}` : `$${(usd ?? 0).toFixed(4)}`);
const pct = (v) => `${Math.round((v ?? 0) * 100)}%`;

function ago(epochSeconds) {
  const secs = Math.max(0, Date.now() / 1000 - epochSeconds);
  if (secs < 60) return `${Math.round(secs)}s ago`;
  if (secs < 3600) return `${Math.round(secs / 60)}m ago`;
  if (secs < 86400) return `${Math.round(secs / 3600)}h ago`;
  return `${Math.round(secs / 86400)}d ago`;
}

let toastTimer;
function toast(message, tone = "info") {
  const el = $("#toast");
  el.textContent = message;
  el.dataset.tone = tone;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 4200);
}

function emptyState(title, hint) {
  return `<li class="empty"><strong>${esc(title)}</strong>${esc(hint)}</li>`;
}

/* -------------------------------------------------------------------- 主题 */

function initTheme() {
  const saved = localStorage.getItem("aca-theme");
  const system = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  applyTheme(saved || system);
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("aca-theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const button = $("#theme-toggle");
  button.setAttribute("aria-pressed", String(theme === "dark"));
  button.textContent = theme === "dark" ? "Light theme" : "Dark theme";
}

/* ------------------------------------------------------------------ 路由器 */

const loaders = {};

function initNav() {
  $$(".nav-item").forEach((button) => {
    button.addEventListener("click", () => show(button.dataset.view));
  });
  const initial = location.hash.replace("#", "") || "runs";
  show(loaders[initial] ? initial : "runs");
}

function show(view) {
  $$(".nav-item").forEach((b) => b.classList.toggle("is-active", b.dataset.view === view));
  $$(".view").forEach((s) => s.classList.toggle("is-active", s.dataset.view === view));
  location.hash = view;
  if (apiToken) loaders[view]?.();
}

/* -------------------------------------------------------------------- 运行 */

const live = {
  runId: null,
  socket: null,
  plan: [],
  startedAt: null,
  stats: { tools: 0, failures: 0, llm: 0, input: 0, output: 0, usd: 0, iterations: 0 },
};

function initComposer() {
  const form = $("#composer");
  const button = $("#run-btn");
  const error = $("#composer-error");

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const task = $("#task").value.trim();
    error.hidden = true;
    if (task.length < 8) {
      error.textContent = "Describe the task in a sentence or two - eight characters is not enough to plan from.";
      error.hidden = false;
      $("#task").focus();
      return;
    }

    button.disabled = true;
    button.classList.add("is-busy");
    try {
      const workspace = $("#workspace").value.trim() || null;
      const { id } = await api.post("/api/runs", { task, workspace, strategy: $("#strategy").value });
      $("#task").value = "";
      await loadRuns();
      attach(id, task);
      toast("Run started", "ok");
    } catch (err) {
      error.textContent = `Could not start the run: ${err.message}`;
      error.hidden = false;
      toast(err.message, "error");
    } finally {
      button.disabled = false;
      button.classList.remove("is-busy");
    }
  });
}

async function loadRuns() {
  const list = $("#run-list");
  try {
    const { runs } = await api.get("/api/runs?limit=30");
    if (!runs.length) {
      list.innerHTML = emptyState("No runs yet", "Describe a task above and the timeline will fill in as the agent works.");
      return;
    }
    list.innerHTML = runs
      .map(
        (run) => `
        <li>
          <button class="run-item ${run.id === live.runId ? "is-selected" : ""}" data-id="${esc(run.id)}" type="button">
            <span class="task">${esc(clip(run.task, 84))}</span>
            <span class="meta">${esc(run.status)} · ${esc(ago(run.created_at))}${
              run.duration_s ? ` · ${run.duration_s}s` : ""
            }</span>
          </button>
        </li>`,
      )
      .join("");
    $$(".run-item", list).forEach((button) =>
      button.addEventListener("click", () => attach(button.dataset.id)),
    );
  } catch (err) {
    list.innerHTML = emptyState("Could not reach the API", err.message);
  }
}

async function loadRollup() {
  try {
    const { rollup } = await api.get("/api/metrics");
    $("#rollup").innerHTML = [
      ["runs", rollup.runs],
      ["succeeded", pct(rollup.success_rate)],
      ["avg steps", rollup.avg_iterations],
      ["tool errors", pct(rollup.tool_failure_rate)],
      ["spend", money(rollup.total_usd)],
    ]
      .map(([label, value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`)
      .join("");
  } catch {
    $("#rollup").innerHTML = "";
  }
}

function resetLive(task) {
  live.plan = [];
  live.strategy = "legacy";
  $("#run-strategy").textContent = "";
  live.startedAt = Date.now();
  live.stats = { tools: 0, failures: 0, llm: 0, input: 0, output: 0, usd: 0, iterations: 0 };
  $("#timeline").innerHTML = "";
  $("#plan").innerHTML = emptyState("Starting", "Waiting for runtime events.");
  $("#plan-progress").textContent = "";
  $("#run-summary").textContent = task ? `Working on: ${task}` : "Nothing yet.";
  $("#run-summary").classList.remove("is-final");
  renderRunMetrics();
}

function attach(runId, task) {
  if (!apiToken) return toast("Enter the API token to connect", "error");
  if (live.socket) live.socket.close();
  live.runId = runId;
  resetLive(task);
  setStatus("queued");
  $$(".run-item").forEach((b) => b.classList.toggle("is-selected", b.dataset.id === runId));

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(
    `${proto}://${location.host}/ws/runs/${runId}`, websocketProtocols(apiToken),
  );
  live.socket = socket;

  socket.addEventListener("message", (message) => {
    const payload = JSON.parse(message.data);
    if (payload.type === "run.closed") {
      setStatus(payload.data.status);
      loadRuns();
      loadRollup();
      return;
    }
    if (payload.type === "error") {
      toast(payload.detail, "error");
      return;
    }
    handleEvent(payload);
  });

  socket.addEventListener("error", () => toast("Lost the connection to the run stream", "error"));
}

function setStatus(status) {
  const badge = $("#run-status");
  badge.dataset.status = status;
  badge.textContent = status;
}

/* -------------------------------------------------------------- 事件处理 */

const RENDERERS = {
  "run.started": (d) => ({
    kind: "plan",
    body: `Started in <code>${esc(d.workspace)}</code> with ${d.tools?.length ?? 0} tools on <code>${esc(d.model)}</code>.`,
  }),
  "memory.retrieval": (d) => ({
    kind: "info",
    body: `Grounding from ${esc(d.kind)}: ${d.hits} hit${d.hits === 1 ? "" : "s"}${
      d.sources?.length ? ` — ${esc(d.sources.slice(0, 3).join(", "))}` : ""
    }`,
  }),
  "strategy.switch_requested": (d) => ({ kind: "plan", body: `Planning requested (${esc(d.reason)}).` }),
  "strategy.switched": (d) => ({ kind: "plan", body: `Switched to ${esc(d.active_strategy)} (${esc(d.reason)}).` }),
  "plan.created": (d) => ({ kind: "plan", body: `Planned ${esc(d.steps.length)} steps.`, detail: d.steps.map((s, i) => `${i + 1}. ${s}`).join("\n") }),
  "plan.revised": (d) => ({ kind: "warn", body: `Revised the plan (revision ${esc(d.revision)}).`, detail: d.steps.join("\n") }),
  "step.started": (d) => ({ kind: "plan", body: `<strong>Step ${esc(d.iteration)}</strong> ${esc(d.step)}` }),
  "agent.thought": (d) => ({ kind: "info", body: esc(clip(d.text, 320)) }),
  "tool.called": (d) => ({
    kind: "tool",
    body: `Calling <code>${esc(d.tool)}</code>`,
    detail: JSON.stringify(d.arguments, null, 2),
  }),
  "tool.result": (d) => ({
    kind: d.ok ? "ok" : "error",
    body: `<code>${esc(d.tool)}</code> ${d.ok ? "returned" : "failed"} in ${d.duration_ms}ms`,
    detail: d.preview,
  }),
  "agent.observation": (d) => ({
    kind: d.step_satisfied ? "ok" : "warn",
    body: esc(d.summary),
    detail: d.concerns?.length ? `concerns:\n- ${d.concerns.join("\n- ")}` : "",
  }),
  "memory.write": (d) => ({ kind: "info", body: `Memory write accepted from ${esc(d.source ?? "tool")}.` }),
  "verification.recorded": (d) => ({
    kind: d.status === "passed" ? "ok" : "warn",
    body: `Check <code>${esc(d.check_id)}</code>: ${esc(d.status)} (exit ${esc(d.exit_code ?? "unknown")})`,
    detail: `evidence: ${d.evidence_id ?? "unknown"}\nsandbox: ${d.sandbox ?? "unknown"}\nfailure: ${d.failure_signature ?? "none"}\nfiles digest: ${d.files_digest ?? "unknown"}`,
  }),
  "completion.decided": (d) => ({
    kind: d.allowed ? "ok" : "warn",
    body: `Completion ${d.allowed ? "accepted" : "rejected"}: ${esc(d.status)}${d.rules?.length ? ` (${esc(d.rules.join(", "))})` : ""}`,
    detail: `reasons: ${(d.reasons ?? []).join("; ") || "none"}\nmissing checks: ${(d.missing_checks ?? []).join(", ") || "none"}\ninvalid checks: ${(d.invalid_checks ?? []).join(", ") || "none"}\nstale evidence: ${(d.stale_evidence ?? []).join(", ") || "none"}`,
  }),
  "risk.decision": (d) => ({
    kind: d.level === "deny" ? "error" : d.level === "approve" ? "warn" : "info",
    body: `Risk for <code>${esc(d.tool)}</code>: ${esc(d.level)}`,
    detail: `call: ${d.call_id ?? "unknown"}\nreasons: ${(d.reasons ?? []).join("; ") || "none"}`,
  }),
  "approval.requested": (d) => ({
    kind: "warn", body: `Approval requested for <code>${esc(d.tool)}</code>`,
    detail: `call: ${d.call_id ?? "unknown"}\nreasons: ${(d.reasons ?? []).join("; ") || "none"}`,
  }),
  "approval.resolved": (d) => ({
    kind: d.decision === "approved" ? "ok" : "warn",
    body: `Approval ${esc(d.decision)} for <code>${esc(d.tool)}</code>`,
    detail: `call: ${d.call_id ?? "unknown"}\nreason: ${d.reason ?? "none"}`,
  }),
  "sandbox.exec": (d) => ({
    kind: d.exit_code === 0 && !d.timed_out && !d.oom ? "info" : "warn",
    body: `Sandbox <code>${esc(d.backend)}</code>: exit ${esc(d.exit_code ?? "unknown")}, ${esc(d.duration_ms ?? "unknown")}ms`,
    detail: `timed out: ${Boolean(d.timed_out)}\noom: ${Boolean(d.oom)}\nblocked: ${d.blocked_reason ?? "none"}`,
  }),
  "context.budget": (d) => ({
    kind: "info", body: `Context budget for <code>${esc(d.phase)}</code>`,
    detail: JSON.stringify(d, null, 2),
  }),
  "memory.candidate": (d) => ({ kind: "info", body: `Memory candidate <code>${esc(d.candidate_id)}</code> extracted.` }),
  "memory.gate_decided": (d) => ({
    kind: d.decision === "reject" || d.decision === "review" ? "warn" : "info",
    body: `Memory Gate decided <strong>${esc(d.decision)}</strong> for <code>${esc(d.candidate_id)}</code>.`,
    detail: (d.reasons ?? []).join("; "),
  }),
  "memory.review_required": (d) => ({
    kind: "warn",
    body: `Memory candidate <code>${esc(d.candidate_id)}</code> requires review.`,
    detail: [d.summary, ...(d.reasons ?? [])].filter(Boolean).join("\n"),
  }),
  "memory.activated": (d) => ({ kind: "ok", body: `Memory <code>${esc(d.memory_id)}</code> activated.` }),
  "memory.rejected": (d) => ({ kind: "warn", body: `Memory <code>${esc(d.memory_id)}</code> rejected.`, detail: (d.reasons ?? []).join("; ") }),
  "memory.forgotten": (d) => ({ kind: "warn", body: `Memory <code>${esc(d.memory_id)}</code> forgotten.` }),
  "run.warning": (d) => ({ kind: "warn", body: esc(d.message) }),
  "run.finished": (d) => ({ kind: d.status === "succeeded" ? "ok" : "error", body: `Run ${esc(d.status)}.` }),
};

function handleEvent(event) {
  updateStats(event);
  updatePlan(event);

  if (event.type === "run.finished") {
    setStatus(event.data.status);
    const summary = $("#run-summary");
    summary.textContent = event.data.summary || "(no summary)";
    summary.classList.add("is-final");
    loadRuns();
    loadRollup();
  } else if (event.type === "plan.created" || event.type === "step.started") {
    setStatus("acting");
  }

  const render = RENDERERS[event.type];
  if (!render) return;
  const { kind, body, detail } = render(event.data);
  appendEvent(event, kind, body, detail);
}

function appendEvent(event, kind, body, detail) {
  const timeline = $("#timeline");
  const item = document.createElement("li");
  item.className = "event";
  item.dataset.kind = kind;
  const time = new Date(event.ts * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  item.innerHTML = `
    <div class="event-head">
      <span class="event-type">${esc(event.type)}</span>
      <span class="event-time">${esc(time)}</span>
    </div>
    <div class="event-body">${body}</div>
    ${detail ? `<details class="event-detail"><summary>details</summary>${esc(detail)}</details>` : ""}
  `;
  const pinned = timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight < 80;
  timeline.append(item);
  if (pinned) timeline.scrollTop = timeline.scrollHeight;
}

function updateStats(event) {
  const d = event.data;
  if (event.type === "tool.called") live.stats.tools += 1;
  if (event.type === "tool.result" && !d.ok) live.stats.failures += 1;
  if (event.type === "step.started") live.stats.iterations = d.iteration ?? live.stats.iterations;
  if (event.type === "llm.call") {
    live.stats.llm += 1;
    live.stats.input += d.input_tokens ?? 0;
    live.stats.output += d.output_tokens ?? 0;
    live.stats.usd += d.usd ?? 0;
  }
  renderRunMetrics();
}

function renderRunMetrics() {
  const s = live.stats;
  const elapsed = live.startedAt ? ((Date.now() - live.startedAt) / 1000).toFixed(1) : "0.0";
  $("#run-metrics").innerHTML = [
    ["iterations", s.iterations],
    ["tool calls", `${s.tools}${s.failures ? ` (${s.failures} failed)` : ""}`],
    ["model calls", s.llm],
    ["tokens in / out", `${s.input} / ${s.output}`],
    ["cost", money(s.usd)],
    ["elapsed", `${elapsed}s`],
  ]
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`)
    .join("");
}

function updatePlan(event) {
  if (event.type === "strategy.selected" || event.type === "strategy.switched") {
    const d = event.data;
    live.strategy = d.active_strategy;
    $("#run-strategy").textContent = d.requested_strategy + " · " + d.active_strategy + " · " + d.reason;
    renderPlan();
    return;
  }
  if (event.type === "plan.created" || event.type === "plan.revised") {
    live.revision = event.data.revision ?? 0;
    live.plan = event.data.steps.map((description) => ({ description, status: "pending" }));
  } else if (event.type === "step.started") {
    if (live.strategy !== "legacy") { renderPlan(); return; }
    const step = live.plan.find((s) => s.description === event.data.step);
    if (step) step.status = "active";
  } else if (event.type === "agent.observation" && event.data.step_satisfied) {
    const active = live.plan.find((s) => s.status === "active");
    if (active) active.status = "done";
  } else {
    return;
  }
  renderPlan();
}

const MARKS = { done: "✓", active: "▸", failed: "✕", pending: "" };

function renderPlan() {
  const list = $("#plan");
  if (live.strategy === "react") {
    $("#plan-progress").textContent = "Round " + (live.stats.iterations || 0);
    list.innerHTML = emptyState("ReAct", "Actions and verification appear in the timeline.");
    return;
  }
  if (!live.plan.length) {
    list.innerHTML = emptyState("Waiting for a plan", "The planner runs first; steps appear here.");
    return;
  }
  list.innerHTML = live.plan
    .map(
      (step, i) => `
      <li class="plan-step" data-status="${esc(step.status)}">
        <span class="step-mark">${MARKS[step.status] || i + 1}</span>
        <span>${esc(step.description)}</span>
      </li>`,
    )
    .join("");
  const done = live.plan.filter((s) => s.status === "done").length;
  $("#plan-progress").textContent = live.strategy === "plan_execute"
    ? "Route v" + live.revision
    : `${done}/${live.plan.length}`;
}

/* -------------------------------------------------------------------- 记忆 */

async function loadMemory(query) {
  const list = $("#memory-list");
  list.innerHTML = `<li>${'<div class="skeleton"></div>'.repeat(4)}</li>`;
  try {
    const status = $("#memory-status").value;
    if (status === "review" || status === "audit") {
      const reviewOnly = status === "review";
      const { events, project } = await api.get(
        `/api/memory/audit?review_only=${reviewOnly}&limit=100`,
      );
      const needle = (query ?? "").toLowerCase();
      const visible = needle
        ? events.filter((event) => JSON.stringify(event).toLowerCase().includes(needle))
        : events;
      $("#memory-stats").innerHTML = [
        [reviewOnly ? "reviews" : "audit events", visible.length],
        ["project", project],
      ]
        .map(([label, value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`)
        .join("");
      if (!visible.length) {
        list.innerHTML = emptyState(
          reviewOnly ? "No review entries" : "No memory audit events",
          "The view is scoped to the current project.",
        );
        return;
      }
      list.innerHTML = visible
        .map((event) => {
          const data = event.data ?? {};
          const body = data.summary || data.memory_id || data.candidate_id ||
            (data.reasons ?? []).join("; ") || "No additional details";
          return `
            <li class="memory-item">
              <span class="kind">${esc(event.type.replace("memory.", ""))}</span>
              <span class="body">${esc(body)}</span>
              <span class="score">${esc(event.run_id)}</span>
            </li>`;
        })
        .join("");
      return;
    }
    const url = `/api/memory?status=${encodeURIComponent(status)}${
      query ? `&q=${encodeURIComponent(query)}` : ""
    }`;
    const { memories, stats } = await api.get(url);
    $("#memory-stats").innerHTML = [
      ["stored (all projects)", stats.count],
      ["backend", stats.backend],
    ]
      .map(([label, value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`)
      .join("");

    if (!memories.length) {
      list.innerHTML = emptyState(
        query ? "Nothing matched" : "Memory is empty",
        query
          ? "Try a broader phrase, or add the fact by hand below."
          : "The agent writes here when it learns something worth reusing. You can also seed one yourself.",
      );
      return;
    }
    list.innerHTML = memories
      .map(
        (m) => `
        <li class="memory-item">
          <span class="kind">${esc(m.kind)}</span>
          <span class="body">${esc(m.text)}</span>
          ${m.score ? `<span class="score">${m.score.toFixed(2)}</span>` : ""}
          <button class="icon-btn" data-id="${esc(m.id)}" type="button" aria-label="Forget this memory">forget</button>
        </li>`,
      )
      .join("");
    $$(".icon-btn", list).forEach((button) =>
      button.addEventListener("click", async () => {
        await api.del(`/api/memory/${button.dataset.id}`);
        toast("Forgotten", "ok");
        loadMemory(query);
      }),
    );
  } catch (err) {
    list.innerHTML = emptyState("Could not load memory", err.message);
  }
}

function initMemoryForms() {
  const kind = $("#memory-kind");
  const stability = $("#memory-stability");
  const subject = $("#memory-subject");
  const sourcePath = $("#memory-source-path");
  const updateFields = () => {
    const isFact = kind.value === "fact";
    const isKeyed = ["preference", "project_config", "decision"].includes(kind.value);
    $("#memory-subject-field").hidden = !isKeyed;
    $("#memory-stability-field").hidden = !isFact;
    $("#memory-source-field").hidden = !isFact || stability.value !== "volatile";
    subject.required = isKeyed;
    stability.required = isFact;
    sourcePath.required = isFact && stability.value === "volatile";
  };
  kind.addEventListener("change", updateFields);
  stability.addEventListener("change", updateFields);
  updateFields();
  $("#memory-search").addEventListener("submit", (e) => {
    e.preventDefault();
    loadMemory($("#memory-q").value.trim());
  });
  $("#memory-add").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("#memory-text").value.trim();
    if (text.length < 8) return toast("Write a bit more - short memories are not useful later", "error");
    try {
      const body = { text, kind: kind.value };
      if (["preference", "project_config", "decision"].includes(kind.value)) {
        body.subject = subject.value.trim();
      }
      if (kind.value === "fact") {
        body.stability = stability.value;
        if (stability.value === "volatile") body.source_path = sourcePath.value.trim();
      }
      await api.post("/api/memory", body);
      $("#memory-text").value = "";
      $("#memory-status").value = "active";
      toast("Saved", "ok");
      loadMemory();
    } catch (err) {
      toast(err.message, "error");
    }
  });
}

/* ------------------------------------------------------------------ 知识库 */

async function loadKnowledge() {
  const docs = $("#doc-list");
  docs.innerHTML = `<li>${'<div class="skeleton"></div>'.repeat(5)}</li>`;
  try {
    const { documents, stats } = await api.get("/api/knowledge");
    $("#knowledge-stats").innerHTML = [
      ["documents", stats.documents],
      ["chunks", stats.chunks],
      ["backend", stats.backend],
    ]
      .map(([label, value]) => `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`)
      .join("");
    docs.innerHTML = documents.length
      ? documents
          .map(
            (doc) => `
        <li class="doc-item">
          <span class="src">${esc(doc.source)}</span>
          <span class="count">${doc.chunks}</span>
        </li>`,
          )
          .join("")
      : emptyState("Index is empty", "Point it at a repository above and the agent can cite it while it works.");
  } catch (err) {
    docs.innerHTML = emptyState("Could not load the index", err.message);
  }
}

function initKnowledgeForms() {
  $("#index-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const button = e.submitter;
    button.classList.add("is-busy");
    button.disabled = true;
    try {
      const report = await api.post("/api/knowledge/index", { path: $("#index-path").value.trim() });
      toast(`Indexed ${report.indexed} document(s) into ${report.chunks} chunks`, "ok");
      loadKnowledge();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      button.classList.remove("is-busy");
      button.disabled = false;
    }
  });

  $("#knowledge-search").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = $("#knowledge-q").value.trim();
    const target = $("#chunk-list");
    if (!query) return;
    target.innerHTML = '<div class="skeleton"></div><div class="skeleton"></div>';
    try {
      const { chunks } = await api.get(`/api/knowledge?q=${encodeURIComponent(query)}`);
      target.innerHTML = chunks.length
        ? chunks
            .map(
              (chunk) => `
          <article class="chunk">
            <header>
              <span class="cite">${esc(chunk.source)}${chunk.metadata?.lines ? `:${esc(chunk.metadata.lines)}` : ""}</span>
              <span>${chunk.score.toFixed(3)}</span>
            </header>
            <div class="score-bar"><span style="width:${Math.min(100, chunk.score * 100)}%"></span></div>
            <pre>${esc(chunk.text)}</pre>
          </article>`,
            )
            .join("")
        : `<div class="empty"><strong>Nothing passed the relevance floor</strong>That is deliberate - weak chunks are what make an agent invent APIs. Try different wording, or index more.</div>`;
    } catch (err) {
      target.innerHTML = `<div class="empty"><strong>Search failed</strong>${esc(err.message)}</div>`;
    }
  });
}

/* -------------------------------------------------------------------- 工具 */

async function loadTools() {
  const grid = $("#tool-grid");
  try {
    const { tools } = await api.get("/api/tools");
    grid.innerHTML = tools
      .map(
        (tool) => `
      <article class="tool-card">
        <h3>${esc(tool.name)}</h3>
        <p>${esc(tool.description)}</p>
        <div class="params">${tool.parameters.map((p) => `<code>${esc(p)}</code>`).join("")}</div>
      </article>`,
      )
      .join("");
  } catch (err) {
    grid.innerHTML = `<div class="empty"><strong>Could not load tools</strong>${esc(err.message)}</div>`;
  }
}

/* ---------------------------------------------------------------- 健康状态 */

async function loadHealth() {
  try {
    const health = await api.get("/api/health");
    $("#health").innerHTML = [
      ["model", health.model],
      ["memory", health.memory_backend],
      ["index", health.index_backend],
      ["api key", health.llm_configured ? "set" : "missing"],
    ]
      .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`)
      .join("");
    if (!health.llm_configured) {
      toast("No DEEPSEEK_API_KEY set — runs will use the scripted demo client", "error");
    }
  } catch {
    $("#health").innerHTML = "<div><dt>api</dt><dd>offline</dd></div>";
  }
}

/* -------------------------------------------------------------------- 启动 */

loaders.runs = () => {
  loadRuns();
  loadRollup();
};
loaders.memory = () => loadMemory();
loaders.knowledge = () => loadKnowledge();
loaders.tools = () => loadTools();

initTheme();
initAuth();
initNav();
initComposer();
initMemoryForms();
initKnowledgeForms();
loadHealth();
resetLive();
setInterval(() => {
  if (live.socket && live.socket.readyState === WebSocket.OPEN) renderRunMetrics();
}, 1000);
