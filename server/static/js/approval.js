// The current durable pause owns the card. Timeline events can be historical.
const issues = {
  redacted: "Some details were masked or shortened. Approval is disabled.",
  sensitive: "Sensitive file. Its contents are hidden and approval is disabled.",
  binary: "A text preview is unavailable. Approval is disabled.",
  too_large: "This change exceeds the review limit. Request a smaller change.",
  unavailable: "The full proposal is unavailable. Approval is disabled.",
  expired: "This approval expired. Close the request to let the run continue without approval.",
  manual_review: "Check the workspace and external effects manually. This operation will not be retried.",
};

export function reviewModel(item) {
  const { kind, tool, args = {}, preview = {} } = item;
  if (kind === "unknown_side_effect") {
    return { title: "Execution outcome unknown", manual: true, issue: "manual_review" };
  }
  const base = { title: "Approve tool call", label: "Approve once", issue: item.review_issue };
  if (kind === "checklist_confirmation") {
    return { ...base, title: "Confirm acceptance checks", label: "Confirm checklist",
      issue: base.issue || (!args.checks?.length && "unavailable") };
  }
  if (kind === "check_execution_approval") {
    return { ...base, title: "Run an acceptance check", label: "Approve execution",
      issue: base.issue || (!args.argv?.length && "unavailable") };
  }
  if (kind) return { title: "Unsupported request", manual: true, issue: "unavailable" };
  if (["write_file", "edit_file", "append_file"].includes(tool)) {
    return { ...base, title: preview.operation === "create" ? "Create file" : "Review file change",
      issue: base.issue || (typeof preview.diff !== "string" && "unavailable") };
  }
  if (["run_command", "run_python", "run_tests"].includes(tool)) {
    return { ...base, title: "Review command", label: "Approve execution",
      issue: base.issue || (!preview.sandbox && "unavailable") };
  }
  return { ...base, issue: "unavailable" };
}

function renderDetails(body, item) {
  // All strings here may originate in model output, repository files or tool arguments.
  const add = (parent, tag, text, style) => {
    const node = document.createElement(tag);
    node.textContent = text;
    if (style) node.className = style;
    parent.append(node);
    return node;
  };
  const { tool, workspace, args = {}, preview = {}, risk = {}, kind } = item;
  const fields = add(body, "dl", "", "review-fields");
  function field(label, value) {
    add(fields, "dt", label);
    add(fields, "dd", value);
  }
  field("Tool", tool);
  if (args.path) field("Target", args.path);
  field("Workspace", workspace);
  if (preview.sandbox) field("Sandbox", preview.sandbox);
  if (preview.timeout) field("Timeout", preview.timeout + " s");
  if (preview.timeout_cap) field("Timeout", "Up to " + preview.timeout_cap + " s, subject to task deadline");
  if (risk.reasons?.length) field("Risk", risk.reasons.join(" · "));
  if (item.reason) field("Reason", item.reason);

  if (kind === "checklist_confirmation") {
    add(body, "p", "Confirm what will be checked. Execution may require separate approval.");
    for (const [key, value] of Object.entries(args.criteria || {})) {
      add(body, "p", key + " · " + String(value));
    }
    for (const check of args.checks || []) {
      add(body, "strong", check.requirement);
      add(body, "p", check.coverage);
      if (check.command) add(body, "pre", JSON.stringify(check.command));
      if (check.review_required) add(body, "p", "Reviewer required");
    }
  } else if (typeof preview.diff === "string") {
    const diff = add(body, "pre", "", "review-diff");
    if (!preview.diff) diff.textContent = "No visible text changes";
    for (const line of preview.diff.split("\n")) {
      const style = line.startsWith("+") ? "added" : line.startsWith("-") ? "removed" : "";
      add(diff, "span", line + "\n", style);
    }
  } else if (args.argv || args.command || args.code) {
    add(body, "pre", args.argv ? JSON.stringify(args.argv) : args.command || args.code);
  }
  if (Object.keys(args).length) {
    const details = add(body, "details", "");
    add(details, "summary", "Parameters");
    add(details, "pre", JSON.stringify(args, null, 2));
  }
}

export function approvalPanel(root, api, refresh, notify) {
  const el = name => root.querySelector("#approval-" + name);
  const title = el("title"), body = el("body"), clock = el("clock"), note = el("note");
  const actions = el("actions"), reason = el("reason"), allow = el("allow"), deny = el("deny");
  const retry = el("refresh");
  const submitting = new Set();
  let current = null;

  function reset() {
    current = null;
    root.hidden = true;
    actions.hidden = retry.hidden = true;
    body.replaceChildren();
    clock.textContent = note.textContent = reason.value = "";
  }

  function tick() {
    if (!current?.item) return;
    const { item, model, skew, blocked } = current;
    const busy = submitting.has(item.id);
    const left = item.expires_at == null ? null : Math.ceil(item.expires_at - (Date.now() / 1000 + skew));
    const expired = left !== null && left <= 0 || model.issue === "expired";
    clock.textContent = expired ? "Expired" : left === null ? "" :
      Math.floor(left / 60) + ":" + String(left % 60).padStart(2, "0") + " left";
    const issue = expired && !model.manual ? "expired" : model.issue;
    allow.disabled = busy || blocked || !item.can_approve || Boolean(issue);
    deny.disabled = reason.disabled = busy || blocked;
    deny.textContent = expired ? "Close expired request" : "Reject";
    note.textContent = busy ? "Submitting decision…" : blocked ? "Status unavailable. Refresh before deciding." :
      issue ? issues[issue] || issues.unavailable : "";
  }

  function offline() {
    if (!current) return;
    current.blocked = true;
    retry.hidden = false;
    note.textContent = "Could not verify the current request.";
    tick();
  }

  async function sync(view) {
    const id = view.pending_approval_id;
    if (view.state !== "awaiting_approval" || !id) return reset();
    const skew = (view.observed_at ?? Date.now() / 1000) - Date.now() / 1000;
    if (current?.id === id && !current.blocked) {
      current.skew = skew;
      tick();
      return;
    }
    reset();
    const request = { id, skew, blocked: false };
    current = request;
    root.hidden = false;
    title.textContent = "Loading review…";
    try {
      const item = await api.get("/api/approvals/" + encodeURIComponent(id));
      if (current !== request) return;
      if (item.id !== id || item.run_id !== view.id) throw new Error("Approval changed");
      request.item = item;
      request.model = reviewModel(item);
      title.textContent = request.model.title;
      renderDetails(body, item);
      actions.hidden = request.model.manual === true;
      allow.textContent = request.model.label || "Approve";
      tick();
    } catch {
      if (current === request) {
        title.textContent = "Review unavailable";
        offline();
      }
    }
  }

  async function decide(approved) {
    tick();
    if (!current?.item || actions.hidden || (approved ? allow : deny).disabled) return;
    const { item } = current;
    submitting.add(item.id);
    tick();
    let message, tone;
    try {
      const result = await api.post("/api/approvals/" + encodeURIComponent(item.id),
        { approved, reason: reason.value.trim() });
      const stale = result.stale_calls || [];
      message = stale.length ? "Approval invalidated. Not executed: " + stale.join(", ") :
        (approved ? "Approval recorded." : "Request declined.") +
        (result.next_approval ? " Another decision is required." : "");
      tone = stale.length ? "error" : "ok";
    } catch (err) {
      message = [404, 409].includes(err.status) ? "Request changed or already handled. Refreshing." :
        "Decision not confirmed. Checking status without resubmitting.";
      tone = "error";
    } finally {
      submitting.delete(item.id);
    }
    if (current?.id === item.id) {
      current.blocked = true;
      actions.hidden = true;
      note.textContent = "Checking the latest run status…";
    }
    notify(item.run_id, message, tone);
    refresh(item.run_id);
  }

  allow.addEventListener("click", () => decide(true));
  deny.addEventListener("click", () => decide(false));
  retry.addEventListener("click", () => refresh(current?.item?.run_id));
  return { sync, reset, tick, offline, get pending() { return Boolean(current); } };
}
