const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../server/static/js/app.js"), "utf8");
const start = source.indexOf("const RENDERERS = {");
const end = source.indexOf("\n};", start);
assert.ok(start >= 0 && end > start);
const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const renderers = vm.runInNewContext(
  `${source.slice(start, end + 3)}\nRENDERERS`, { esc, clip: (value) => value },
);

for (const type of [
  "verification.recorded", "completion.decided", "risk.decision",
  "approval.requested", "approval.resolved", "sandbox.exec", "context.budget",
  "memory.candidate", "memory.gate_decided", "memory.review_required",
  "memory.activated", "memory.rejected", "memory.forgotten",
]) {
  assert.equal(typeof renderers[type], "function", type);
}

const verification = renderers["verification.recorded"]({
  check_id: "check-1", status: "failed", exit_code: 1,
  evidence_id: "evidence-1", failure_signature: "<script>alert(1)</script>",
});
assert.equal(verification.kind, "warn");
assert.match(verification.body, /check-1.*failed.*1/);
assert.match(verification.detail, /<script>alert\(1\)<\/script>/);
// appendEvent escapes detail before inserting it into innerHTML.
assert.doesNotMatch(esc(verification.detail), /<script>/);

const completion = renderers["completion.decided"]({
  allowed: false, status: "unverified", rules: ["G2"], reasons: ["missing check"],
  missing_checks: ["pytest"], invalid_checks: [], stale_evidence: [],
});
assert.equal(completion.kind, "warn");
assert.match(completion.body, /unverified.*G2/);
assert.match(completion.detail, /missing check.*pytest/s);

const risk = renderers["risk.decision"]({ tool: "write_file", level: "approve" });
assert.equal(risk.kind, "warn");
assert.match(risk.body, /write_file.*approve/);
assert.equal(renderers["approval.resolved"]({ decision: "approved" }).kind, "ok");
assert.equal(renderers["sandbox.exec"]({ backend: "docker", exit_code: 137, oom: true }).kind, "warn");
const ui = {};
const live = { plan: [], stats: {iterations: 3} };
const update = vm.runInNewContext(
  source.slice(source.indexOf("function updatePlan("), source.indexOf("\n}", source.indexOf("function renderPlan(")) + 2)
    + "\nupdatePlan",
  { live, esc, $: (id) => (ui[id] ||= {}), emptyState: title => title },
);
update({type: "strategy.selected", data: {requested_strategy: "react", active_strategy: "react", reason: "manual"}});
assert.equal(ui["#plan"].innerHTML, "ReAct");
assert.equal(ui["#plan-progress"].textContent, "Round 3");
update({type: "strategy.selected", data: {requested_strategy: "plan_execute", active_strategy: "plan_execute", reason: "manual"}});
update({type: "plan.revised", data: {steps: ["Inspect", "Change"], revision: 2}});
assert.equal(ui["#plan-progress"].textContent, "Route v2");
assert.match(ui["#plan"].innerHTML, /Inspect.*Change/s);
update({type: "strategy.switched", data: {requested_strategy: "auto", active_strategy: "plan_execute", reason: "R1"}});
assert.equal(ui["#run-strategy"].textContent, "auto · plan_execute · R1");
console.log("dashboard audit renderers passed");

assert.match(source, /\/api\/runs\?view=durable&limit=30/);
assert.match(source, /\/ws\/runs\/.*\?view=durable/);
const nodes = {};
let badge;
const state = { socket: { readyState: 1 } };
const history = [];
const showSnapshot = vm.runInNewContext(
  source.slice(source.indexOf("function showSnapshot("), source.indexOf("function setStatus("))
    + "\nshowSnapshot",
  {
    live: state, WebSocket: { OPEN: 1 }, esc, RENDERERS: renderers,
    setStatus: value => { badge = value; },
    appendEvent: ev => history.push(ev.type),
    $: id => (nodes[id] ||= { classList: { toggle() {} } }),
  },
);
const finished = { type: "run.finished", data: { status: "succeeded" }, seq: 1 };
showSnapshot({
  state: "awaiting_approval", status: "acting", live: false,
  task: "inspect", events: [finished, finished], resume: { readiness: "candidate" },
});
assert.equal(badge, "awaiting_approval");
assert.equal(state.streaming, false);
assert.deepEqual(history, ["run.finished", "run.finished"]);
assert.match(nodes["#run-metrics"].innerHTML, /offline snapshot.*cost.*unknown.*duration.*unknown/);
showSnapshot({ state: "terminal", status: "failed", live: false, resume: { readiness: "blocked" } });
assert.equal(badge, "failed");
assert.doesNotMatch(renderers["step.started"]({ iteration: "<script>" }).body, /<script>/);
console.log("durable snapshot dashboard passed");

async function testRecovery() {
  const live = { runId: "example" };
  const requests = [], refreshes = [], messages = [];
  let reject;
  const api = {
    post(url, payload) {
      requests.push([url, payload.checkpoint_id]);
      return new Promise((_, fail) => { reject = fail; });
    },
  };
  vm.runInNewContext(
    source.slice(source.indexOf("const resuming ="), source.indexOf("function initComposer()")),
    {
      live, api, $: id => (nodes[id] ||= {}),
      refreshRun: id => refreshes.push(id),
      toast: message => messages.push(message),
    },
  );
  const view = {
    id: "example", checkpoint_id: "first", state: "indeterminate",
    resume: { readiness: "candidate", reason: "interrupted" },
  };
  const button = nodes["#resume-run"];
  live.recovery({ ...view, state: "awaiting_approval" });
  assert.ok(nodes["#recovery"].hidden && button.hidden);
  live.recovery({ ...view, resume: { readiness: "blocked", reason: "deadline_exceeded" } });
  assert.ok(button.hidden && !button.onclick);
  assert.match(nodes["#recovery-note"].textContent, /deadline exceeded/);
  live.recovery(view);
  assert.ok(!button.hidden && !button.disabled);
  const first = button.onclick();
  live.recovery(view);
  await button.onclick();
  assert.ok(button.disabled);
  assert.deepEqual(requests, [["/api/runs/example/resume", "first"]]);
  live.recovery({ ...view, state: "terminal" });
  reject(Object.assign(new Error("checkpoint_changed"), { status: 409 }));
  await first;
  assert.deepEqual(refreshes, ["example"]);
  assert.match(messages[0], /checkpoint_changed/);
  assert.ok(button.hidden && !button.onclick);
  assert.equal(requests.length, 1);
  console.log("Explicit task recovery dashboard passed");
}
testRecovery().catch(err => { console.error(err); process.exitCode = 1; });
