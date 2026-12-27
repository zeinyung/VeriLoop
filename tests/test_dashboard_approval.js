// Run with node tests/test_dashboard_approval.js. No DOM package required.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

class Element {
  children = [];
  value = "";
  textContent = "";
  set innerHTML(_) { throw new Error("Untrusted approval text must not be parsed as HTML"); }
  append(node) { this.children.push(node); }
  replaceChildren() { this.children = []; }
  addEventListener(event, fn) { this[event] = fn; }
  get text() { return this.textContent + this.children.map(node => node.text).join(""); }
}

async function test() {
  const src = fs.readFileSync(path.join(__dirname, "../server/static/js/approval.js"));
  const { approvalPanel, reviewModel } = await import("data:text/javascript;base64," + src.toString("base64"));
  global.document = { createElement: () => new Element() };
  const root = new Element();
  const controls = {};
  root.querySelector = id => controls[id.slice("#approval-".length)] ??= new Element();
  const posts = [], notices = [], refreshes = [];
  const view = id => ({ id: "r", state: "awaiting_approval", pending_approval_id: id, observed_at: 100 });
  const item = {
    id: "r:1", run_id: "r", tool: "write_file", workspace: "repo", expires_at: 160,
    args: { path: "requirements.txt" }, preview: { diff: "-old\n+<img onerror=fail>" },
    can_approve: true, risk: { reasons: ["manifest"] },
  };
  let finish;
  const api = {
    get: async url => {
      assert.equal(url, "/api/approvals/r%3A1");
      return item;
    },
    post(url, body) {
      posts.push([url, body]);
      return new Promise(resolve => { finish = resolve; });
    },
  };
  const panel = approvalPanel(root, api, id => refreshes.push(id), (...args) => notices.push(args));
  const { allow, deny, reason, body, actions, title, refresh, note } = controls;
  await panel.sync(view(item.id));
  assert.match(body.text, /requirements\.txt.*manifest.*<img onerror=fail>/s);
  assert.equal(allow.disabled, false);
  reason.value = "  ok  ";
  await panel.sync(view(item.id));
  const first = allow.click();
  await allow.click();
  await deny.click();
  assert.deepEqual(posts, [["/api/approvals/r%3A1", { approved: true, reason: "ok" }]]);
  finish({ next_approval: { id: "r:2" } });
  await first;
  assert.match(notices.at(-1)[1], /Another decision/);
  assert.deepEqual(refreshes, ["r"]);
  assert.equal(actions.hidden, true);

  const checklist = { ...item, id: "r:2", kind: "checklist_confirmation", preview: {},
    args: { criteria: { R1: "Coverage" }, checks: [{ requirement: "R1", command: ["pytest", "a b"] }] } };
  api.get = async () => checklist;
  await panel.sync(view(checklist.id));
  assert.equal(reason.value, "");
  assert.match(title.text, /Confirm acceptance/);
  assert.match(body.text, /Coverage.*\["pytest","a b"\]/s);
  assert.equal(reviewModel({ kind: "check_execution_approval", args: { argv: ["pytest"] } }).label,
    "Approve execution");
  reason.value = "missing checks";
  const next = deny.click();
  assert.deepEqual(posts.at(-1)[1], { approved: false, reason: "missing checks" });
  finish({ stale_calls: ["first"] });
  await next;
  assert.match(notices.at(-1)[1], /Not executed: first/);

  // A slow reply must never reinstate a superseded or resolved pause.
  let release;
  api.get = () => new Promise(resolve => { release = resolve; });
  const slow = panel.sync(view(item.id));
  api.get = async () => ({ ...item, id: "r:3", kind: "unknown_side_effect" });
  await panel.sync(view("r:3"));
  release(item);
  await slow;
  assert.match(note.text, /manually/);
  assert.equal(actions.hidden, true);
  await allow.click();
  await deny.click();
  assert.equal(posts.length, 2);
  await panel.sync({ state: "terminal" });
  assert.ok(root.hidden && !panel.pending && !body.text);

  api.get = async () => ({ ...item, review_issue: "redacted", can_approve: false });
  await panel.sync(view(item.id));
  assert.ok(allow.disabled && !deny.disabled);
  panel.offline();
  assert.ok(deny.disabled && !refresh.hidden);
  await refresh.click();
  assert.equal(refreshes.at(-1), "r");
  api.get = async () => item;
  await panel.sync(view(item.id));
  assert.equal(allow.disabled, false);
  await panel.sync({ ...view(item.id), observed_at: 161 });
  assert.ok(allow.disabled && !deny.disabled);
  assert.match(deny.text, /expired/);
  await allow.click();
  assert.equal(posts.length, 2);

  api.post = async () => { posts.push("lost"); throw new Error("offline"); };
  await deny.click();
  await deny.click();
  assert.equal(posts.length, 3);
  assert.match(notices.at(-1)[1], /without resubmitting/);
  assert.equal(refreshes.length, 4);
  await panel.sync(view(item.id));
  api.post = async () => { throw Object.assign(new Error(), { status: 409 }); };
  await allow.click();
  assert.match(notices.at(-1)[1], /already handled/);
  api.get = async () => { throw new Error("disconnected"); };
  await panel.sync(view(item.id));
  assert.ok(!refresh.hidden && actions.hidden);
  assert.equal(reviewModel({ ...item, preview: {} }).issue, "unavailable");
  console.log("Dashboard approval checks passed");
}
test().catch(err => { console.error(err); process.exitCode = 1; });
