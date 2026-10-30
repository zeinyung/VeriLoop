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
console.log("dashboard audit renderers passed");
