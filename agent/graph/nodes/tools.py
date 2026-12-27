"""ToolNode 执行层及结果汇总，保留重复调用保护和完整的调用结果配对。"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.messages.tool import ToolCall as MessageToolCall
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from agent.context.archive import OutputArchive, OutputRef
from agent.context.budget import estimate_tokens
from agent.context.tokenizer import official_counter
from agent.errors import ToolError
from agent.graph.nodes.approval import (
    required_tool_call_id,
    submission_batch_error,
    submission_blocks_tools,
)
from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import record_tool_batch, terminal_reason
from agent.graph.replan_policy import recovery_scope
from agent.graph.state import AgentState, note
from agent.graph.strategy import CONTROL_TOOLS, control_name
from agent.graph.verification import (
    READ_EVIDENCE_TOOLS,
    collect_submission_candidate,
    exclusive_workspace,
    scan_submission_workspace,
    workspace_locked_tools,
)
from agent.graph.verification_progress import FILE_WRITES as _FILE_WRITES
from agent.graph.verification_progress import progress_from_tools
from agent.llm.deepseek_client import DeepSeekClient
from agent.observability.events import EventType
from agent.observability.tracing import redact
from agent.policy.approval import ApprovalRecord, check_authorization, stale
from agent.sandbox.docker import SandboxUnavailable
from agent.tool_failures import (
    EXECUTION_TOOLS,
    attempt_digest,
    guard_key,
    legacy_failure,
    make_failure,
)
from agent.tools.knowledge import SubmitArgs, submission_already_recorded
from agent.types import Recoverability, RecoveryWindow, ToolFailure, ToolResult
from agent.utils import fingerprint, truncate

MAX_REPEATED_CALL = 2
_INTENT_TOOLS = _FILE_WRITES | {
    "submit_result",
    "remember",
    "run_command",
    "run_python",
    "run_tests",
}


class ToolExecutionNode:
    """逐个调用标准 ToolNode，保证写文件、执行测试等有依赖的工具顺序执行。"""

    def __init__(self, deps: Deps) -> None:
        self.d = deps
        self.node = ToolNode(workspace_locked_tools(deps.tools, deps.ctx), handle_tool_errors=True)

    def _intent_path(self) -> Path:
        identity = f"{self.d.ctx.run_id}\0{self.d.ctx.workspace.root}"
        suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.d.settings.trace_dir / f"tool-intents-{suffix}.jsonl"

    def _records(self) -> tuple[list[dict], int]:
        """Only LF-terminated records are committed. Keep a torn tail until next append."""
        path = self._intent_path()
        if not path.exists():
            return [], 0
        records = []
        offset = 0
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    record = json.loads(line)
                    if (
                        not isinstance(record, dict)
                        or record.get("run_id") != self.d.ctx.run_id
                        or not all(record.get(k) for k in ("call_id", "key", "tool"))
                        or record.get("phase") not in ("pre", "post")
                    ):
                        raise ValueError
                    if record["phase"] == "post":
                        result = ToolResult.model_validate(record.get("result"))
                        if result.tool != record["tool"] or result.call_id != record["call_id"]:
                            raise ValueError
                    elif record["tool"] in _FILE_WRITES:
                        effect = record.get("effect")
                        if (
                            not isinstance(effect, dict)
                            or not {
                                "path",
                                "before_digest",
                                "before_length",
                                "expected_after_digest",
                                "expected_after_length",
                            }
                            <= effect.keys()
                        ):
                            raise ValueError
                except ValueError as exc:
                    raise OSError(f"corrupt tool intent at offset {offset}") from exc
                records.append(record)
                offset += len(line)
        return records, offset

    def _append_intent(self, record: dict[str, Any]) -> None:
        path = self._intent_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        _, offset = self._records()
        with path.open("ab") as stream:
            if stream.tell() != offset:
                stream.truncate(offset)
            stream.write((json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())

    def _intent_history(self, call: MessageToolCall) -> tuple[dict | None, dict | None]:
        base = self._intent_base(call)
        pre = post = None
        for record in self._records()[0]:
            if record["call_id"] != base["call_id"]:
                continue
            if any(record[k] != value for k, value in base.items()):
                raise OSError("call ID conflicts with a recorded operation")
            if record["phase"] == "pre" and pre is None:
                pre = record
            elif record["phase"] == "post" and pre is not None and post is None:
                post = record
            else:
                raise OSError("contradictory tool intent sequence")
        return pre, post

    def _chain_matches(
        self,
        call: MessageToolCall,
        state: AgentState,
        effect: dict,
        current: tuple[str | None, int | None],
    ) -> bool:
        # A later successful write may legitimately supersede this intermediate result.
        expected = (effect["expected_after_digest"], effect["expected_after_length"])
        message = state["messages"][-1]
        if not isinstance(message, AIMessage):
            return False
        target = self.d.ctx.workspace.resolve(effect["path"])
        for later in message.tool_calls[message.tool_calls.index(call) + 1 :]:
            if later["name"] not in _FILE_WRITES:
                if later["name"] in {"run_tests", "run_command", "run_python"}:
                    break
                continue
            pre, post = self._intent_history(later)
            if pre is None:
                continue
            change = pre["effect"]
            if self.d.ctx.workspace.resolve(change["path"]) != target:
                continue
            if post and not post["result"]["ok"]:
                continue
            if expected != (change["before_digest"], change["before_length"]):
                return False
            if not post and current == expected:
                return True
            expected = (change["expected_after_digest"], change["expected_after_length"])
        return expected == current

    def _before_write(self, call: MessageToolCall, effect: dict) -> None:
        # Called only after registry validation, inside the worker's workspace lease.
        pre, post = self._intent_history(call)
        if pre:
            previous = pre["effect"]
            previous["path"] = self.d.ctx.workspace.relative(
                self.d.ctx.workspace.resolve(previous["path"])
            )
        if post or (pre and pre["effect"] != effect):
            raise ToolError("file intent changed before publication", recoverability="stop")
        if not pre:
            self._append_intent({**self._intent_base(call), "phase": "pre", "effect": effect})

    def _can_replay_submission(self, message: AIMessage, state: AgentState) -> bool:
        if (
            state.get("submission_accepted", False)
            or state.get("finished", False)
            or state.get("submission") is not None
            or self.d.ctx.scratch.get("submitted") is None
            or self.d.ctx.scratch.get("submission_accepted")
            or len(message.tool_calls) != 1
            or message.tool_calls[0]["name"] != "submit_result"
        ):
            return False
        call = message.tool_calls[0]
        pre, post = self._intent_history(call)
        return post is not None or (
            pre is not None
            and submission_already_recorded(self.d.ctx, state.get("submission"), call["args"])
        )

    def _intent_base(self, call: MessageToolCall) -> dict[str, Any]:
        key = hashlib.sha256(fingerprint(call["name"], call["args"]).encode()).hexdigest()
        return {
            "run_id": self.d.ctx.run_id,
            "call_id": required_tool_call_id(call),
            "tool": call["name"],
            "key": key,
        }

    def _intent_phase(self, call: MessageToolCall) -> str:
        key = self._intent_base(call)["key"]
        return next((r["phase"] for r in reversed(self._records()[0]) if r["key"] == key), "none")

    def _can_retest(
        self, state: AgentState, window: RecoveryWindow, tool: str, results: list[ToolResult]
    ) -> bool:
        if (
            tool != "run_tests"
            or state.get("trusted_run", {}).get("progress_version") != 3
            or window.decision != "adjust"
            or window.exhausted
            or window.executions_remaining <= 0
            or any(r.tool == "run_tests" for r in results)
        ):
            return False
        # The watcher includes earlier writes in this batch. A version bump alone
        # cannot distinguish a real fix from restoring the failed snapshot.
        failure = state.get("open_failures", {}).get(window.baseline_attempt_digest, {})
        tested = failure.get("tested_digest")
        watcher = self.d.ctx.scratch.get("workspace_watcher")
        current = watcher.workspace_digest if watcher is not None else None
        return bool(tested and current and current != tested)

    def _context_token(self, call: MessageToolCall, state: AgentState) -> str:
        tool = call["name"]
        if tool in _FILE_WRITES:
            path = call["args"].get("path")
            try:
                before = (
                    self._file_state(self.d.ctx.workspace.resolve(path)) if path else (None, None)
                )
            except (OSError, ToolError, ValueError):
                before = (None, None)
            return f"file:{before[0]}:{before[1]}:{self._intent_phase(call)}"
        if tool in {
            "run_tests",
            "run_python",
            "run_command",
            "list_dir",
            "read_file",
            "find_files",
            "grep",
        }:
            return f"workspace:{state.get('workspace_version', 0)}"
        if tool in {"search_knowledge", "recall"}:
            return "knowledge"
        return "intent" if tool in {"remember", "submit_result"} else "default"

    @staticmethod
    def _file_state(target: Path) -> tuple[str | None, int | None]:
        if not target.exists():
            return None, None
        return hashlib.sha256(target.read_bytes()).hexdigest(), target.stat().st_size

    def _unstructured_failure(self, call: MessageToolCall, message: str) -> ToolFailure:
        if call["name"] not in self.d.tool_names:
            return make_failure(
                "unknown_tool",
                "change_approach",
                "tool_node",
                stable_fields={"tool": call["name"]},
                execution_attempted=False,
            )
        try:
            spec = self.d.registry.get(call["name"])
            spec.args_model(**call["args"])
        except ValidationError as exc:
            issues = [
                {"location": list(error["loc"]), "type": error["type"]} for error in exc.errors()
            ]
            return make_failure(
                "invalid_arguments",
                "change_arguments",
                "tool_node",
                stable_fields={"tool": call["name"], "issues": issues},
                execution_attempted=False,
            )
        return legacy_failure(message, tool=call["name"])

    def _submission_snapshot(self) -> dict[str, Any]:
        # The checkpointed call owns the arguments. Only log the original target.
        candidate = self.d.ctx.scratch["submitted"]
        return {
            "snapshot_digest": candidate["snapshot_digest"],
            "snapshot_version": candidate["snapshot_version"],
        }

    def _recover_intent(
        self,
        call: MessageToolCall,
        state: AgentState,
    ) -> tuple[ToolResult | None, bool]:
        """Return a recovered result, or whether an executable pre-record exists."""
        tool = call["name"]
        call_id = required_tool_call_id(call)
        if tool not in _INTENT_TOOLS:
            return None, False
        base = self._intent_base(call)
        pre, post = self._intent_history(call)
        if post is not None:
            if tool in _FILE_WRITES and pre is not None and post["result"]["ok"]:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = self._file_state(target)
                if not self._chain_matches(call, state, effect, current):
                    confirmation = interrupt(
                        {
                            "kind": "unknown_side_effect",
                            "call_id": call_id,
                            "tool": tool,
                            "reason": "file changed after recorded execution",
                        }
                    )
                    reason = (
                        "unknown_side_effect acknowledged; no automatic retry"
                        if isinstance(confirmation, dict)
                        and confirmation.get("acknowledged") is True
                        else "unknown_side_effect requires human confirmation"
                    )
                    return self._refused(
                        call, reason, error_type="unknown_side_effect", recoverability="stop"
                    ), False
            result = ToolResult.model_validate(post["result"])
            if ref := result.metadata.get("context_output"):
                OutputArchive(self.d.settings, self.d.ctx.run_id, estimate_tokens).read(
                    OutputRef.model_validate(ref)
                )
            if tool == "submit_result" and result.ok and "submitted" not in self.d.ctx.scratch:
                digest = post.get("snapshot_digest")
                version = post.get("snapshot_version")
                if not isinstance(digest, str) or not digest or type(version) is not int:
                    return self._refused(call, "original submission snapshot unavailable"), False
                self.d.ctx.scratch["submitted"] = {
                    **SubmitArgs.model_validate(call["args"]).model_dump(),
                    "snapshot_digest": digest,
                    "snapshot_version": version,
                }
            result.metadata = {**result.metadata, "execution_attempted": False, "replayed": True}
            return result, False
        if pre is not None:
            if tool in _FILE_WRITES:
                effect = pre["effect"]
                target = self.d.ctx.workspace.resolve(effect["path"])
                current = self._file_state(target)
                after = (effect["expected_after_digest"], effect["expected_after_length"])
                before = (effect["before_digest"], effect["before_length"])
                if current == after:
                    result = ToolResult(
                        call_id=call_id,
                        tool=tool,
                        ok=True,
                        content=f"{tool} already applied; recovered from intent log",
                        metadata={"execution_attempted": False, "replayed": True},
                    )
                    self._append_intent({**base, "phase": "post", "result": result.model_dump()})
                    return result, False
                if current == before:
                    return None, True
            elif tool == "submit_result" and submission_already_recorded(
                self.d.ctx,
                state.get("submission"),
                call["args"],
            ):
                result = ToolResult(
                    call_id=call_id,
                    tool=tool,
                    ok=True,
                    content="candidate already recorded; recovered from intent log",
                    metadata={"execution_attempted": False, "replayed": True},
                )
                self._append_intent(
                    {
                        **base,
                        "phase": "post",
                        "result": result.model_dump(),
                        **self._submission_snapshot(),
                    }
                )
                return result, False
            elif tool == "submit_result":
                return None, True  # only replaces a graph/scratch candidate
            confirmation = interrupt(
                {
                    "kind": "unknown_side_effect",
                    "call_id": call_id,
                    "tool": tool,
                    "reason": "execution started but no durable result was recorded",
                }
            )
            reason = (
                "unknown_side_effect acknowledged; no automatic retry"
                if isinstance(confirmation, dict) and confirmation.get("acknowledged") is True
                else "unknown_side_effect requires human confirmation"
            )
            result = self._refused(
                call, reason, error_type="unknown_side_effect", recoverability="stop"
            )
            self._append_intent({**base, "phase": "post", "result": result.model_dump()})
            return result, False
        return None, False  # new intents are written only after authorization

    def __call__(self, state: AgentState, runtime: Runtime | None = None) -> AgentState:
        if not self.d.ctx.run_id:
            # Direct graph/node callers predate run-scoped archives. State is the
            # authority; Agent.run already supplies the same identity to both.
            self.d.ctx.run_id = state["run_id"]
        self.d.ctx.scratch["context_sources"] = dict(state.get("context_sources", {}))
        message = state["messages"][-1]
        if not isinstance(message, AIMessage):
            raise TypeError("the tools node requires an AIMessage")
        reason = terminal_reason(state, self.d.settings, check_iterations=False)
        if reason is not None:
            return self._batch_refusal(
                message,
                reason,
                error_type="terminal_refusal",
                reason_code="run_already_terminal",
            )
        if submission_blocks_tools(state, self.d.ctx.scratch.get("submitted")):
            try:
                replay = self._can_replay_submission(message, state)
            except OSError as exc:
                return self._batch_refusal(
                    message,
                    f"submission intent log unavailable: {exc}",
                    error_type="intent_log_unavailable",
                    reason_code="submission_replay",
                )
            if not replay:
                return self._batch_refusal(
                    message,
                    "tool calls are closed for the submitted result",
                    error_type="submission_closed",
                    reason_code="submitted_result",
                )
        batch_error = submission_batch_error(
            message.tool_calls, planned_checks=bool(state.get("acceptance_criteria"))
        )
        if batch_error is not None:
            return self._batch_refusal(
                message,
                batch_error,
                error_type="invalid_tool_batch",
                reason_code="submission_order",
            )
        try:
            for item in message.tool_calls:
                self._intent_history(item)
        except OSError as exc:
            refused = self._batch_refusal(
                message, str(exc), error_type="intent_log_unavailable", reason_code="invalid_intent"
            )
            refused["program_stop_reason"] = str(exc)
            return refused
        blocked = ""
        attempts = dict(state.get("call_attempts", {}))
        messages: list[AnyMessage] = []
        results: list[ToolResult] = []
        text_count = estimate_tokens
        if (
            isinstance(self.d.llm, DeepSeekClient)
            and self.d.settings.context_counting == "official"
        ):
            text_count = official_counter(self.d.settings.context_tokenizer_dir).text_tokens
        archive = OutputArchive(self.d.settings, self.d.ctx.run_id, text_count)
        refusals = state.get("approval_refusals", {})
        window = state.get("recovery_window")
        if window is not None and not isinstance(window, RecoveryWindow):
            window = RecoveryWindow.model_validate(window)
        scope = recovery_scope(state)
        records = state.get("approval_batch", [])
        for position, call in enumerate(message.tool_calls):
            record = records[position] if position < len(records) else None
            call_id = required_tool_call_id(call)
            started = time.perf_counter()
            stored = False
            digest = attempt_digest(call["name"], call["args"])
            key = guard_key(scope, self._context_token(call, state), digest)
            attempts[key] = attempts.get(key, 0) + 1
            while len(attempts) > self.d.settings.max_call_attempt_scopes:
                attempts.pop(next(iter(attempts)))
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call_id,
                tool=call["name"],
                attempt_digest=digest,
            )
            if blocked:
                result = self._refused(call, blocked, recoverability="stop")
            elif call_id in refusals:
                result = self._refused(
                    call,
                    refusals[call_id],
                    error_type="approval_denied",
                    recoverability="stop",
                )
            elif call["name"] in CONTROL_TOOLS and (
                call["name"] not in self.d.tool_names
                or control_name(state, self.d.settings.max_iterations, before_act=False)
                != call["name"]
            ):
                self.d.bus.emit(
                    EventType.CONTROL_REVIEW,
                    phase=call["name"],
                    source="actor",
                    request_id=call_id,
                    decision="ineligible",
                    iteration=state["iterations"],
                )
                result = self._refused(call, "Request unavailable for this policy, step or budget")
            elif (
                window is not None
                and digest == window.baseline_attempt_digest
                and not window.allow_same_attempt
                and not self._can_retest(state, window, call["name"], results)
            ):
                result = self._refused(
                    call,
                    "The recovery decision requires a changed call or approach.",
                    error_type="recovery_constraint",
                    recoverability="change_arguments",
                )
            elif attempts[key] > MAX_REPEATED_CALL and call["name"] != "submit_result":
                error = (
                    f"You have already made this identical call to {call['name']} "
                    f"{attempts[key] - 1} times in this execution context. "
                    "Change the approach or explain what is blocking you."
                )
                self.d.bus.emit(EventType.WARNING, message=error)
                result = self._refused(
                    call,
                    error,
                    error_type="repeat_guard",
                    recoverability="change_approach",
                )
            else:
                try:
                    if call["name"] in _FILE_WRITES:
                        with exclusive_workspace(self.d.ctx):
                            recovered, logged = self._recover_intent(call, state)
                    else:
                        recovered, logged = self._recover_intent(call, state)
                    if recovered is None:
                        if records and len(records) != len(message.tool_calls):
                            raise stale("tool batch changed")
                        if call["name"] not in _FILE_WRITES | EXECUTION_TOOLS:
                            if record:
                                check_authorization(self.d.ctx, call, record)
                            if call["name"] in _INTENT_TOOLS and not logged:
                                self._append_intent(
                                    {**self._intent_base(call), "phase": "pre", "effect": None}
                                )
                                logged = True
                except ToolError as exc:
                    # Missing archives and other reconciliation failures must still
                    # stop recovery, not look like an ordinary refused operation.
                    if exc.error_type not in {"policy_denied", "approval_stale"}:
                        raise
                    recovered, logged = (
                        self._refused(
                            call,
                            str(exc),
                            error_type=exc.error_type,
                            recoverability=exc.recoverability,
                        ),
                        False,
                    )
                except (OSError, ValueError) as exc:
                    blocked = "Cannot reconcile tool intent: " + str(exc)
                    recovered, logged = (
                        self._refused(
                            call,
                            f"intent log unavailable: {exc}",
                            error_type="intent_log_unavailable",
                            recoverability="stop",
                            counts_toward_streak=False,
                        ),
                        False,
                    )
                if recovered is not None:
                    result = recovered
                else:
                    # 每个调用独立交给 ToolNode，绝不截掉模型返回的其余调用。
                    watcher = self.d.ctx.scratch.get("workspace_watcher")
                    before_digest = watcher.workspace_digest if watcher is not None else None
                    if call["name"] in _FILE_WRITES:

                        def before_write(
                            effect: dict,
                            active: MessageToolCall = call,
                            grant: ApprovalRecord | None = record,
                        ) -> None:
                            nonlocal logged
                            check_authorization(self.d.ctx, active, grant, effect=effect)
                            self._before_write(active, effect)
                            logged = True

                        self.d.ctx.before_file_write = before_write
                    elif call["name"] in EXECUTION_TOOLS:

                        def before_command(
                            active: MessageToolCall = call,
                            grant: ApprovalRecord | None = record,
                        ) -> None:
                            nonlocal logged, blocked
                            deadline = state.get("deadline_at")
                            if (
                                self.d.ctx.settings.sandbox == "docker"
                                and deadline is not None
                                and time.time() >= deadline
                            ):
                                raise ToolError(
                                    "task time budget exhausted before dispatch",
                                    recoverability="stop",
                                    execution_attempted=False,
                                )
                            check_authorization(
                                self.d.ctx,
                                active,
                                grant,
                                workspace_digest=lambda: (
                                    scan_submission_workspace(self.d.ctx).snapshot.workspace_digest
                                ),
                            )
                            try:
                                self._append_intent(
                                    {**self._intent_base(active), "phase": "pre", "effect": None}
                                )
                            except OSError as exc:
                                blocked = "Cannot persist command intent"
                                raise ToolError(
                                    blocked,
                                    error_type="intent_log_unavailable",
                                    recoverability="stop",
                                    execution_attempted=False,
                                ) from exc
                            logged = True

                        self.d.ctx.before_command = before_command
                    try:
                        output = self.node.invoke(
                            {"messages": [AIMessage(content="", tool_calls=[call])]},
                            runtime=runtime if runtime is not None else Runtime(),
                        )
                    finally:
                        self.d.ctx.before_file_write = None
                        self.d.ctx.before_command = None
                        watcher = self.d.ctx.scratch.get("workspace_watcher")
                        if watcher is not None:
                            change = watcher.scan(full=True)
                            if self.d.ctx.on_files_changed is not None:
                                self.d.ctx.on_files_changed(change)
                    tool_message = output["messages"][0]
                    artifact = tool_message.artifact
                    if isinstance(artifact, dict) and "ok" in artifact:
                        result = ToolResult.model_validate(
                            {
                                **artifact,
                                "call_id": call_id,
                                "tool": call["name"],
                            }
                        )
                    else:
                        content = str(tool_message.content)
                        result = ToolResult(
                            call_id=call_id,
                            tool=call["name"],
                            ok=tool_message.status != "error",
                            content=content if tool_message.status != "error" else "",
                            error=content if tool_message.status == "error" else None,
                            failure=(
                                self._unstructured_failure(call, content)
                                if tool_message.status == "error"
                                else None
                            ),
                        )
                    if result.failure and result.failure.error_type == "sandbox_unavailable":
                        raise SandboxUnavailable(result.error or "Docker sandbox unavailable")
                    if (
                        logged
                        and result.failure
                        and result.failure.error_type == "unknown_side_effect"
                    ):
                        # Preserve pre until the existing reconciliation interrupt is answered.
                        reconciled, logged = self._recover_intent(call, state)
                        assert reconciled is not None
                        result = reconciled
                    if result.ok and result.tool == "run_tests":
                        # pytest options such as --help can exit without running tests.
                        target = call["args"].get("target", "")
                        if isinstance(target, str) and not target.lstrip().startswith(("-", "@")):
                            result.metadata["self_test"] = True
                    if result.ok and result.tool in _FILE_WRITES | {"read_file"}:
                        ws = self.d.ctx.workspace
                        result.metadata["source_path"] = ws.relative(
                            ws.resolve(call["args"]["path"])
                        )
                    if result.ok and result.tool == "read_file":
                        # Ignore the display header and EOF notices. Hash actual numbered
                        # lines before archival, so page aliases and call IDs are immaterial.
                        _, _, body = result.content.partition("\n")
                        if any(line.partition("| ")[2].strip() for line in body.splitlines()):
                            ws = self.d.ctx.workspace
                            path = ws.relative(ws.resolve(call["args"]["path"]))
                            key = os.path.normcase(path) + "\0" + body
                            result.metadata["read_fingerprint"] = hashlib.sha256(
                                key.encode()
                            ).hexdigest()
                    if watcher is not None:
                        if result.ok and (
                            result.tool in _FILE_WRITES
                            or (
                                result.tool == "read_file"
                                and before_digest == watcher.workspace_digest
                            )
                        ):
                            result.metadata["source_file_digest"] = watcher.snapshot.digests.get(
                                result.metadata["source_path"]
                            )
                        result.metadata = {
                            "workspace_before": before_digest,
                            **result.metadata,
                            "workspace_version": watcher.workspace_version,
                            "workspace_digest": watcher.workspace_digest,
                        }
                    if logged:
                        try:
                            target = (
                                self._submission_snapshot()
                                if result.ok and call["name"] == "submit_result"
                                else {}
                            )
                            result = archive.store(result)
                            self._append_intent(
                                {
                                    **self._intent_base(call),
                                    **target,
                                    "phase": "post",
                                    "result": result.model_dump(mode="json"),
                                }
                            )
                            stored = True
                        except (OSError, ToolError) as exc:
                            blocked = f"Persistence failed after execution. Reconcile: {exc}"
                            result = self._refused(
                                call,
                                blocked,
                                error_type="intent_log_unavailable",
                                recoverability="stop",
                            )
                            result.metadata["execution_attempted"] = True
                            if result.failure:
                                result.failure.execution_attempted = True
            if result.failure and result.failure.error_type == "unknown_side_effect":
                blocked = "Unknown side effect; further tools are blocked"
            if not stored:
                result = archive.store(result)
            result.duration_ms = int((time.perf_counter() - started) * 1000)
            if result.metadata.get("context_output"):
                reference = result.metadata["context_output"]
                catalog = self.d.ctx.scratch.setdefault("context_sources", {})
                catalog[reference["source_id"]] = reference
            results.append(result)
            # 注册表会返回 ok=False；明确同步到 ToolMessage.status，避免把失败当成功。
            messages.append(
                ToolMessage(
                    content=result.truncated(),
                    name=result.tool,
                    tool_call_id=result.call_id,
                    status="success" if result.ok else "error",
                    artifact=result.model_dump(),
                )
            )
            self.d.bus.emit(
                EventType.TOOL_RESULT,
                call_id=result.call_id,
                tool_call_id=result.call_id,
                tool=result.tool,
                ok=result.ok,
                duration_ms=result.duration_ms,
                exit_code=result.metadata.get("exit_code"),
                evidence_id=result.metadata.get("evidence_id"),
                error_type=result.failure.error_type if result.failure else None,
                failure_digest=result.failure.failure_digest if result.failure else None,
                recoverability=result.failure.recoverability if result.failure else None,
                replayed=result.metadata.get("replayed", False),
                execution_attempted=result.metadata.get(
                    "execution_attempted",
                    result.failure.execution_attempted if result.failure else None,
                ),
                counts_toward_streak=(
                    result.failure.counts_toward_streak if result.failure else None
                ),
                preview=truncate(redact(result.content), 600) if result.ok else "",
            )
        updates = AgentState(
            messages=messages,
            last_results=results,
            approval_batch=[],
            context_sources=dict(self.d.ctx.scratch.get("context_sources", {})),
            call_attempts=attempts,
            seen_calls=state.get("seen_calls", {}),
        )
        if len(results) == 1 and results[0].ok and results[0].tool in CONTROL_TOOLS:
            call = message.tool_calls[0]
            request = {**call["args"], "source": "actor", "id": required_tool_call_id(call)}
            if results[0].tool == "request_plan":
                updates["upgrade_request"] = request
            else:
                updates["step_request"] = request
        if blocked:
            updates["program_stop_reason"] = blocked
        # The next node may start in a new process. Checkpoint effects with their results.
        if any(r.ok and r.tool == "submit_result" for r in results):
            updates.update(collect_submission_candidate(self.d.ctx, state, consume=False))
        proposed = self.d.ctx.scratch.pop("proposed_checks", None)
        if proposed is not None:
            from agent.checks import ProposedCheck

            updates["proposed_checks"] = [ProposedCheck.model_validate(item) for item in proposed]
        return updates

    def _batch_refusal(
        self,
        message: AIMessage,
        reason: str,
        *,
        error_type: str,
        reason_code: str,
    ) -> AgentState:
        """为已发出的每个调用生成失败结果，且不执行任何副作用。"""
        calls = list(message.tool_calls)
        results = [
            ToolResult(
                call_id=required_tool_call_id(call),
                tool=call["name"],
                ok=False,
                error=reason,
                failure=make_failure(
                    error_type,
                    "stop",
                    "tool_node",
                    stable_fields={"reason": reason_code},
                    execution_attempted=False,
                    counts_toward_streak=False,
                ),
            )
            for call in calls
        ]
        for call, result in zip(calls, results, strict=True):
            failure = result.failure
            assert failure is not None
            self.d.bus.emit(
                EventType.TOOL_CALLED,
                call_id=call["id"],
                tool=call["name"],
                attempt_digest=attempt_digest(call["name"], call["args"]),
            )
            self.d.bus.emit(
                EventType.TOOL_RESULT,
                call_id=result.call_id,
                tool_call_id=result.call_id,
                tool=result.tool,
                ok=False,
                duration_ms=0,
                exit_code=None,
                evidence_id=None,
                error_type=failure.error_type,
                failure_digest=failure.failure_digest,
                recoverability=failure.recoverability,
                execution_attempted=False,
                counts_toward_streak=False,
                preview="",
            )
        return AgentState(
            last_results=results,
            approval_batch=[],
            messages=[
                ToolMessage(
                    content=reason,
                    tool_call_id=result.call_id,
                    name=result.tool,
                    status="error",
                    artifact=result.model_dump(),
                )
                for result in results
            ],
        )

    @staticmethod
    def _refused(
        call: MessageToolCall,
        error: str,
        *,
        error_type: str = "execution_refused",
        recoverability: Recoverability = "change_approach",
        counts_toward_streak: bool = False,
    ) -> ToolResult:
        return ToolResult(
            call_id=required_tool_call_id(call),
            tool=call["name"],
            ok=False,
            error=error,
            failure=make_failure(
                error_type,
                recoverability,
                "tool_node",
                stable_fields={"tool": call["name"], "error_type": error_type},
                execution_attempted=False,
                counts_toward_streak=counts_toward_streak,
            ),
        )

    def collect_results(self, state: AgentState) -> AgentState:
        results = state.get("last_results", [])
        self.d.ctx.scratch.pop("submitted", None)
        if 0 < state.get("iterations", 0) <= state.get("tool_outcome_round", 0):
            return AgentState()
        if len(results) == 1 and results[0].tool in CONTROL_TOOLS:
            return AgentState(last_observation=None, tool_outcome_round=state["iterations"])
        updates = AgentState(
            **progress_from_tools(state, results),
            last_observation=None,
            history=note(
                state,
                "; ".join(
                    f"{r.tool} -> {'ok' if r.ok else 'error: ' + truncate(r.error or '', 120)}"
                    for r in results
                ),
            ),
        )
        updates["successful_reads"] = state.get("successful_reads", 0) + sum(
            result.ok and result.tool in READ_EVIDENCE_TOOLS for result in results
        )
        updates["successful_write_tool"] = state.get("successful_write_tool", False) or any(
            result.ok and result.tool in _FILE_WRITES for result in results
        )
        updates["code_tool_used"] = state.get("code_tool_used", False) or any(
            result.tool in {"run_command", "run_python", "run_tests", "remember"}
            for result in results
        )
        tracking = record_tool_batch(state, history_limit=self.d.settings.failure_history_limit)
        before = state.get("recovery_window")
        if before is not None and not isinstance(before, RecoveryWindow):
            before = RecoveryWindow.model_validate(before)
        after = tracking.get("recovery_window", before)
        if before is not None and after is None:
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="closed",
                recovery_epoch=before.recovery_epoch,
                reason="related tool succeeded",
            )
        elif after is not None and after.exhausted and not getattr(before, "exhausted", False):
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="exhausted",
                recovery_epoch=after.recovery_epoch,
                corrections_remaining=after.corrections_remaining,
                executions_remaining=after.executions_remaining,
            )
        elif (
            before is not None
            and after is not None
            and (
                after.corrections_remaining != before.corrections_remaining
                or after.executions_remaining != before.executions_remaining
            )
        ):
            self.d.bus.emit(
                EventType.RECOVERY_WINDOW,
                action="consumed",
                recovery_epoch=after.recovery_epoch,
                corrections_remaining=after.corrections_remaining,
                executions_remaining=after.executions_remaining,
            )
        updates.update(tracking)
        return updates
