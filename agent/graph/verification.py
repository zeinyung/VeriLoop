"""Trusted completion gate, workspace submission, and compatibility exports."""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt

from agent.checks import (
    CheckOutcome,
    ProposedCheck,
    ReviewRecord,
    ReviewVerdict,
    TaskContract,
    checks_digest,
)
from agent.errors import LLMError, SandboxViolation, StructuredOutputError, ToolError
from agent.graph.check_runner import (
    build_required_checks as build_required_checks,
)
from agent.graph.check_runner import (
    capture_protected_tests,
    run_check,
)
from agent.graph.protected_tests import ProtectedTests, is_pytest_command
from agent.graph.strategy import cursor_plan
from agent.graph.verification_progress import (
    normalize_failure_signature as normalize_failure_signature,
)
from agent.graph.verification_progress import (
    progress_from_gate,
)
from agent.graph.verification_types import (
    CheckSpec,
    CompletionDecision,
    VerificationKind,
    VerificationResult,
)
from agent.graph.verification_types import (
    ProgressSignal as ProgressSignal,
)
from agent.graph.verification_types import (
    RecoveryDecision as RecoveryDecision,
)
from agent.observability.events import EventType
from agent.policy.risk import RiskPolicy, classify_argv
from agent.sandbox.docker import SandboxUnavailable
from agent.tools.registry import ToolContext
from agent.types import RunStatus, Usage
from agent.workspace.protected import ProtectedPaths
from agent.workspace.watcher import WorkspaceChange, WorkspaceWatcher

if TYPE_CHECKING:
    from agent.graph.state import AgentState

log = logging.getLogger(__name__)

READ_EVIDENCE_TOOLS = frozenset({
    "list_dir", "read_file", "find_files", "grep", "search_knowledge", "recall",
})


def _set_descriptor_lock(descriptor: int, *, acquire: bool) -> None:
    """Apply the native advisory lock without importing Unix modules on Windows."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        operation = msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK
        msvcrt.locking(descriptor, operation, 1)
        return

    fcntl = importlib.import_module("fcntl")
    operation = (
        fcntl.LOCK_EX | fcntl.LOCK_NB
        if acquire
        else fcntl.LOCK_UN
    )
    fcntl.flock(descriptor, operation)


@contextmanager
def exclusive_workspace(ctx: ToolContext) -> Iterator[None]:
    """同一工作区的执行与验收共用操作系统排他锁；运行内允许同线程嵌套。"""
    root = os.path.normcase(str(ctx.workspace.root.resolve()))
    owner = (os.getpid(), threading.get_ident(), root)
    existing = ctx.scratch.get("workspace_lease")
    if isinstance(existing, tuple) and existing[:3] == owner:
        yield
        return
    directory = Path(tempfile.gettempdir()).resolve() / "aca-workspace-locks"
    if directory.is_relative_to(ctx.workspace.root):
        raise ToolError("workspace locks must be stored outside the workspace")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(root.encode()).hexdigest() + ".lock")
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    acquired = False
    try:
        if os.fstat(descriptor).st_size == 0:
            os.write(descriptor, b"\0")
        deadline = time.monotonic() + max(0, ctx.settings.step_timeout)
        while True:
            try:
                _set_descriptor_lock(descriptor, acquire=True)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise ToolError(f"cannot lock workspace: {exc}") from exc
                if time.monotonic() >= deadline:
                    raise ToolError("timed out waiting for workspace verification lock") from exc
                time.sleep(0.01)
        ctx.scratch["workspace_lease"] = (*owner, descriptor)
        yield
    finally:
        if ctx.scratch.get("workspace_lease") == (*owner, descriptor):
            ctx.scratch.pop("workspace_lease", None)
        if acquired:
            _set_descriptor_lock(descriptor, acquire=False)
        os.close(descriptor)


def scan_submission_workspace(ctx: ToolContext) -> WorkspaceChange:
    """提交和验收均全量扫描，不使用 index 或 mtime 代替交付内容。"""
    watcher = ctx.scratch.get("workspace_watcher")
    if watcher is None:
        watcher = WorkspaceWatcher(
            ctx.workspace.root,
            record_path=ctx.settings.trace_dir / f"{ctx.run_id}.submission.workspace.jsonl",
        )
        ctx.scratch["workspace_watcher"] = watcher
    change = watcher.scan(full=True)
    if ctx.on_files_changed is not None:
        ctx.on_files_changed(change)
    return change


def workspace_locked_tools(tools: list[BaseTool], ctx: ToolContext) -> list[BaseTool]:
    """在 ToolNode 实际工作线程里持锁，避免调用线程等待工作线程重入同一把锁。"""
    def wrap(function: Callable[..., Any]) -> Callable[..., Any]:
        def execute(*args: Any, **kwargs: Any) -> Any:
            with exclusive_workspace(ctx):
                return function(*args, **kwargs)

        return execute

    locked: list[BaseTool] = []
    for tool in tools:
        if not isinstance(tool, StructuredTool) or tool.func is None:
            raise ToolError(f"workspace tool must have a synchronous executor: {tool.name}")
        locked.append(tool.model_copy(update={"func": wrap(tool.func)}))
    return locked


def record_submission_candidate(
    ctx: ToolContext, *, summary: str, artifacts: list[str], confidence: float,
) -> str:
    """工具只登记候选；scratch 是工具到状态图的短暂转接，不是接受锁。"""
    with exclusive_workspace(ctx):
        if ctx.scratch.get("submission_accepted"):
            raise ToolError("result has already been accepted; do not submit it again")
        if ctx.scratch.get("submitted") is not None:
            raise ToolError("result has already been submitted and is awaiting gate verification")
        paths = ProtectedPaths(ctx.workspace.root)
        missing = [name for name in artifacts if not paths.require_protected(name).is_file()]
        if missing:
            raise ToolError("these artifacts do not exist in the workspace: " + ", ".join(missing))
        change = scan_submission_workspace(ctx)
        ctx.scratch["submitted"] = {
            "summary": summary, "artifacts": list(artifacts), "confidence": confidence,
            "snapshot_digest": change.snapshot.workspace_digest,
            "snapshot_version": change.workspace_version,
        }
        return "candidate recorded; acceptance is pending verification"


def collect_submission_candidate(
    ctx: ToolContext, state: AgentState, *, consume: bool = True,
) -> AgentState:
    """把本批工具登记的候选移入 state，保留拒绝时恢复计划游标所需的步骤 ID。"""
    from agent.graph.state import AgentState

    pending = ctx.scratch.get("submitted")
    if pending is None or ctx.scratch.get("submission_accepted"):
        return AgentState()
    if consume:
        ctx.scratch.pop("submitted")
    candidate = {**pending, "artifacts": list(pending["artifacts"])}
    plan = cursor_plan(state)
    candidate["step_id"] = plan.current.id if plan is not None and plan.current else None
    return AgentState(
        submission=candidate,
        submission_accepted=False,
        submission_revalidation_pending=False,
        artifacts=list(candidate["artifacts"]),
    )


class CompletionGate:
    """持有独立可信集合；只有此模块能把运行置为完成及成功。

    G9 在构造时冻结测试输入，执行前后复核，不能建立只读时使用 degraded 摘要核对。
    G6 将 submit_result 视为验收请求；检查改变工作区时，重定版并完整复核一次。
    """

    def __init__(
        self, ctx: ToolContext, checks: list[CheckSpec], *,
        task_meta: dict[str, object] | None = None,
        reviewer: Callable[
            [AgentState, list[ProposedCheck]], tuple[ReviewVerdict, Usage]
        ] | None = None,
        protected_snapshot: dict[str, object] | None = None,
        contract: TaskContract | None = None,
    ) -> None:
        self.ctx = ctx
        self.reviewer = reviewer
        self.contract = contract or TaskContract(delivery_kind="execute")
        self._confirmed_checks: list[ProposedCheck] = []
        self._confirmed_digest: str | None = None
        self._base_checks = tuple(
            check.model_copy(deep=True)
            for check in checks
            if check.source in {"repo_config", "task_meta"}
        )
        self._checks = self._base_checks
        if len({check.check_id for check in self._checks}) != len(self._checks):
            raise ToolError("duplicate required check ID")
        self.paths = ProtectedPaths(ctx.workspace.root)
        frozen = (
            protected_snapshot if protected_snapshot is not None
            else capture_protected_tests(ctx.workspace.root, list(self._base_checks), task_meta)
        )
        base = frozen.get("base")
        if (
            not isinstance(base, dict)
            or set(base) != {check.check_id for check in self._base_checks}
        ):
            raise ToolError("trusted protected test snapshot does not match required checks")
        self._protected = {
            check_id: ProtectedTests.from_snapshot(ctx.workspace.root, value)
            for check_id, value in base.items()
        }
        self._dynamic_protected_snapshot = frozen.get("dynamic")
        ProtectedTests.from_snapshot(ctx.workspace.root, self._dynamic_protected_snapshot)
        self._issued_commands: dict[str, tuple[str, tuple[str, ...]]] = {}

    def use_confirmed_checks(
        self, checks: list[ProposedCheck], digest: str | None,
    ) -> None:
        """Rebuild executable checks from checkpointed user confirmation."""
        if checks and digest != checks_digest(self.ctx.run_id, checks):
            raise ToolError("confirmed checklist digest differs from its content or run")
        self._confirmed_checks = list(checks)
        self._confirmed_digest = digest
        dynamic = [
            CheckSpec(
                check_id=f"confirmed_{digest[:16]}_{index}",
                name=check.requirement,
                tool="run_check",
                command_template=list(check.command),
                source="user_confirmed",
                coverage=[check.requirement, check.coverage],
            )
            for index, check in enumerate(checks)
            if check.command is not None
            and digest is not None
            and not any(prev.command == check.command for prev in checks[:index])
        ]
        self._checks = (*self._base_checks, *dynamic)
        self._protected = {
            key: value for key, value in self._protected.items()
            if key in {check.check_id for check in self._base_checks}
        }
        for check in dynamic:
            self._protected[check.check_id] = ProtectedTests.from_snapshot(
                self.ctx.workspace.root,
                self._dynamic_protected_snapshot if is_pytest_command(check.command_template)
                else ProtectedTests(self.ctx.workspace.root, []).snapshot(),
            )

    def _authorize_confirmed_check(self, check: CheckSpec) -> None:
        policy = RiskPolicy(
            timeout_threshold_s=self.ctx.settings.shell_timeout,
            disk_quota_bytes=self.ctx.settings.max_file_bytes,
            sensitive_files_masked=not bool(self.ctx.workspace.sensitive_files()),
        )
        risk = classify_argv(
            check.command_template, self.ctx.workspace.root, policy,
            sandbox=self.ctx.settings.sandbox,
        )
        if risk.level == "deny":
            raise ToolError("check execution denied: " + "; ".join(risk.reasons))
        if risk.level != "approve":
            return
        call_id = check.check_id
        approval_id = f"{self.ctx.run_id}:{call_id}"
        response = interrupt({
            "kind": "check_execution_approval", "call_id": call_id,
            "tool": "run_check", "args": {"argv": check.command_template},
            "preview": {
                "sandbox": self.ctx.settings.sandbox,
                "timeout_cap": max(self.ctx.settings.shell_timeout, 120),
            },
            "risk": {"level": risk.level, "reasons": list(risk.reasons)},
            "expires_at": time.time() + self.ctx.settings.approval_timeout_s,
        })
        if (
            not isinstance(response, dict)
            or response.get("approved") is not True
            or response.get("approval_id") != approval_id
            or not isinstance(response.get("expires_at"), (int, float))
            or time.time() >= response["expires_at"]
        ):
            raise ToolError("check execution approval denied, expired, or mismatched")

    def _check_intent_path(self) -> Path:
        suffix = hashlib.sha256(self.ctx.run_id.encode("utf-8")).hexdigest()
        return self.ctx.settings.trace_dir / f"check-intents-{suffix}.jsonl"

    def _check_intent(self, key: str) -> tuple[bool, VerificationResult | None]:
        path = self._check_intent_path()
        if not path.exists():
            return False, None
        started = False
        completed = None
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record.get("key") != key:
                        continue
                    if record.get("phase") == "pre":
                        started, completed = True, None
                    elif record.get("phase") == "post":
                        completed = VerificationResult.model_validate(record["evidence"])
        except (OSError, ValueError, KeyError) as exc:
            raise ToolError(f"cannot recover check execution intent: {exc}") from exc
        return started, completed

    def _append_check_intent(self, record: dict[str, object]) -> None:
        path = self._check_intent_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            raise ToolError(f"cannot persist check execution intent: {exc}") from exc

    def _run_confirmed_check(
        self, check: CheckSpec, state: AgentState, timeout: float,
    ) -> tuple[VerificationResult, bool]:
        candidate = state.get("submission")
        if candidate is None:
            raise ToolError("confirmed check requires a submitted candidate")
        key = hashlib.sha256(
            json.dumps(
                [
                    self.ctx.run_id,
                    check.check_id,
                    check.command_template,
                    candidate.get("snapshot_digest"),
                    candidate.get("snapshot_version"),
                    *([state.get("iterations")] if self.ctx.settings.sandbox == "docker" else []),
                ],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        started, completed = self._check_intent(key)
        if completed is not None:
            if completed.check_id != check.check_id or not self._matches(check, completed):
                raise ToolError("recorded check does not match the confirmed command")
            return completed, True
        docker = self.ctx.settings.sandbox == "docker"

        def uncertain() -> None:
            if docker:
                interrupt(
                    {
                        "kind": "unknown_side_effect",
                        "call_id": check.check_id,
                        "tool": "run_check",
                        "reason": "Docker check outcome unknown; no retry",
                    }
                )
            raise ToolError("check execution has an uncertain prior outcome; no automatic retry")

        def before_dispatch() -> None:
            if check.source == "user_confirmed":
                self._authorize_confirmed_check(check)
            deadline = state.get("deadline_at")
            if docker and deadline is not None and time.time() >= deadline:
                raise ToolError("check list exceeded the remaining task time")
            self._append_check_intent({"key": key, "phase": "pre"})

        if started:
            uncertain()
        if not docker:
            before_dispatch()
        try:
            item = run_check(
                check,
                self.ctx,
                workspace_version=state["workspace_version"],
                files_digest=state["workspace_digest"],
                protected_tests=self._protected[check.check_id],
                timeout=timeout,
                before_dispatch=before_dispatch if docker else None,
            )
        except ToolError as exc:
            if exc.error_type == "unknown_side_effect":
                uncertain()
            raise
        self._append_check_intent(
            {
                "key": key,
                "phase": "post",
                "evidence": item.model_dump(mode="json"),
            }
        )
        return item, False

    @property
    def required_checks(self) -> list[CheckSpec]:
        return [check.model_copy(deep=True) for check in self._checks]

    def _matches(self, check: CheckSpec, result: VerificationResult) -> bool:
        """只允许模板原 argv 或 run_check 追加的固定 pytest 报告选项。"""
        if result.id in self._issued_commands:
            return (check.check_id, tuple(result.command)) == self._issued_commands[result.id]
        command = list(result.command)
        report_options = [arg for arg in command if arg.startswith("--junitxml=")]
        if result.kind is VerificationKind.TESTS and len(report_options) == 1:
            report_option = report_options[0]
            report_value = report_option.split("=", 1)[1]
            if result.sandbox == "docker":
                posix_report = PurePosixPath(report_value)
                if (
                    posix_report.parent != PurePosixPath("/tmp")
                    or not posix_report.name.startswith("aca-check-")
                ):
                    return False
            else:
                host_report = Path(report_value)
                if not host_report.is_absolute() or host_report.is_relative_to(self.paths.root):
                    return False
            extra = ["-p", "no:cacheprovider", report_option, "-o", "junit_family=xunit1"]
            for position in range(len(command) - len(extra) + 1):
                if command[position : position + len(extra)] == extra:
                    command[position : position + len(extra)] = []
                    break
            else:
                return False
        protected = self._protected.get(check.check_id)
        if result.sandbox == "docker" and protected and protected.applicable:
            return command == protected.docker_command(check.command_template)
        return command == check.command_template

    def _latest(self, state: AgentState, check: CheckSpec) -> VerificationResult | None:
        return next(
            (
                item
                for item in reversed(state.get("evidence", []))
                if item.check_id == check.check_id
            ),
            None,
        )

    def _passed(self, state: AgentState, check: CheckSpec) -> bool:
        item = self._latest(state, check)
        candidate = state.get("submission")
        return bool(
            item
            and not item.agent_initiated
            and self._matches(check, item)
            and not self._g9_issues(check, item)
            and item.status == "passed"
            and item.exit_code == 0
            and item.executed_count > 0
            and item.workspace_version == state.get("workspace_version", 0)
            and state.get("evidence_version", 0) == state.get("workspace_version", 0)
            and (candidate is None or (
                item.files_digest == candidate.get("snapshot_digest")
                and item.workspace_version == candidate.get("snapshot_version")
            ))
        )

    def _g9_issues(
        self, check: CheckSpec, item: VerificationResult | None,
    ) -> list[str]:
        protected = self._protected[check.check_id]
        issues = protected.issues(strict=item is not None and item.isolation == "degraded")
        if protected.applicable and item is not None:
            issues.extend(item.protection_issues)
            if item.isolation == "not_applicable" or item.id not in self._issued_commands:
                issues.append("protected tests need harness isolation evidence")
        return list(dict.fromkeys(issues))

    @staticmethod
    def _read_only_delivery(state: AgentState) -> bool:
        """A completed read with an unchanged start snapshot needs no code command."""
        return bool(
            state.get("initial_workspace_files") is not None
            and state.get("initial_workspace_files") == state.get("workspace_files")
            and state.get("successful_reads", 0) > 0
            and not state.get("successful_write_tool", False)
            and not state.get("code_tool_used", False)
            and not state.get("artifacts")
        )

    def _review_needed(self) -> bool:
        return any(check.command is None or check.review_required
                   for check in self._confirmed_checks)

    def _review_passed(self, state: AgentState) -> bool:
        record = state.get("review")
        submission = state.get("submission")
        if not isinstance(record, ReviewRecord) or submission is None:
            return False
        verdict = record.verdict
        return bool(
            record.checklist_digest == self._confirmed_digest
            and record.workspace_digest == state.get("workspace_digest")
            and record.submission_digest == submission.get("snapshot_digest")
            and verdict.task_covered
            and len(verdict.items) == len(self._confirmed_checks)
            and all(
                item.requirement == check.requirement
                and item.passed
                and item.gap not in ("violation", "insufficient_evidence")
                and item.evidence.strip()
                for item, check in zip(verdict.items, self._confirmed_checks, strict=True)
            )
        )

    def _checklist_outcomes(self, state: AgentState) -> list[CheckOutcome]:
        """Report each confirmed requirement from the gate's current evidence."""
        record = state.get("review")
        submission = state.get("submission")
        review_valid = (
            isinstance(record, ReviewRecord)
            and record.checklist_digest == self._confirmed_digest
            and record.workspace_digest == state.get("workspace_digest")
            and submission is not None
            and record.submission_digest == submission["snapshot_digest"]
            and len(record.verdict.items) == len(self._confirmed_checks)
        )
        outcomes: list[CheckOutcome] = []
        for index, proposal in enumerate(self._confirmed_checks):
            command_status: Literal["passed", "failed", "not_run"] | None = None
            exit_code = None
            evidence_id = None
            if proposal.command is not None and self._confirmed_digest is not None:
                first = next(
                    i for i, c in enumerate(self._confirmed_checks) if c.command == proposal.command
                )
                check_id = f"confirmed_{self._confirmed_digest[:16]}_{first}"
                check = next(item for item in self._checks if item.check_id == check_id)
                evidence = self._latest(state, check)
                command_status = (
                    "passed" if self._passed(state, check)
                    else "failed" if evidence is not None else "not_run"
                )
                if evidence is not None:
                    exit_code = evidence.exit_code
                    evidence_id = evidence.id
            review_status: Literal["passed", "failed", "not_run"] | None = None
            review_evidence = None
            if proposal.command is None or proposal.review_required:
                review_status = "not_run"
                if review_valid and isinstance(record, ReviewRecord):
                    item = record.verdict.items[index]
                    review_evidence = item.evidence
                    review_status = (
                        "passed"
                        if record.verdict.task_covered
                        and item.requirement == proposal.requirement
                        and item.passed
                        and item.gap not in ("violation", "insufficient_evidence")
                        and item.evidence.strip()
                        else "failed"
                    )
            outcomes.append(CheckOutcome(
                requirement=proposal.requirement,
                command=proposal.command,
                coverage=proposal.coverage,
                command_status=command_status,
                exit_code=exit_code,
                evidence_id=evidence_id,
                review_status=review_status,
                review_evidence=review_evidence,
                unmet=(command_status not in (None, "passed")
                       or review_status not in (None, "passed")),
            ))
        return outcomes

    def decide(self, state: AgentState) -> CompletionDecision:
        """忽略计划声明和 state 中被改写的检查集合，逐条判定当前证据。"""
        required = [check for check in self._checks if check.required]
        passed = [check for check in required if self._passed(state, check)]
        missing = [check.check_id for check in required if check not in passed]
        invalid = [
            check.check_id
            for check in required
            if self._g9_issues(check, self._latest(state, check)) or (
                (item := self._latest(state, check)) is not None
                and (item.status == "invalid" or item.agent_initiated
                     or not self._matches(check, item))
            )
        ]
        reasons: list[str] = []
        if (
            state.get("error") or state.get("program_stop_reason")
            or state.get("status") in (RunStatus.ABORTED, RunStatus.FAILED)
            or any(not result.ok for result in state.get("last_results", []))
        ):
            reasons.append("G1: run stopped or tool batch failed")
        read_only = self.contract.delivery_kind == "read_only"
        if read_only and not self._read_only_delivery(state):
            reasons.append("G2: read-only delivery needs a successful read and unchanged workspace")
        if (
            state.get("acceptance_criteria")
            and state.get("submission")
            and (
                not self._confirmed_checks
                or state.get("proposed_checks") != self._confirmed_checks
                or state.get("proposal_feedback")
            )
        ):
            reasons.append("G2: current acceptance proposal is not confirmed")
        if not required and not read_only:
            reasons.append("G2: no trusted required checks declared")
        if missing:
            reasons.append(
                "G2/G4/G5: missing, failed, invalid or stale checks: " + ", ".join(missing)
            )
        review_missing = self._review_needed() and not self._review_passed(state)
        if review_missing:
            reasons.append("G2: known checklist evidence gap needs a passing independent review")
        for check in required:
            issues = self._g9_issues(check, self._latest(state, check))
            if issues:
                reasons.append(f"G9: {check.check_id}: " + "; ".join(issues))
        if state.get("submission") is None:
            reasons.append("G6: a successful submit_result candidate is required")
        for artifact in state.get("artifacts", []):
            try:
                path = self.paths.require_protected(artifact)
                if not path.is_file():
                    raise ToolError(f"artifact is not a regular file: {artifact}")
            except (SandboxViolation, ToolError, OSError) as exc:
                reasons.append(f"G8: {exc}")
        allowed, partial = not reasons, bool(passed and (missing or review_missing))
        return CompletionDecision(
            allowed=allowed,
            status=("unverified" if not required else "verified") if allowed
            else "executed_only" if partial else "unverified",
            reasons=reasons,
            evidence_ids=[
                item.id
                for check in passed
                if (item := self._latest(state, check)) is not None
            ],
            missing_checks=missing,
            unexecuted_submission_checks=[
                check.check_id for check in required
                if state.get("submission") and self._latest(state, check) is None
            ],
            invalid_checks=invalid,
        )

    def evaluate(
        self, state: AgentState, *, execute: bool = False, final: bool = False
    ) -> AgentState:
        """唯一公开验收入口；候选、检查和接受前复核始终处于同一排他锁内。"""
        return self.finalize_verified_snapshot(state, execute=execute, final=final)

    def finalize_verified_snapshot(
        self, state: AgentState, *, execute: bool = False, final: bool = False,
    ) -> AgentState:
        """按当前候选版本验收；检查造成变化时经 checkpoint 重验一次。"""
        from agent.graph.state import AgentState

        with exclusive_workspace(self.ctx):
            current = AgentState(**state)
            current.update(collect_submission_candidate(self.ctx, state))
            candidate = current.get("submission")
            initial = scan_submission_workspace(self.ctx)

            def snapshot_issues(change: WorkspaceChange) -> list[str]:
                if candidate is None:
                    return []
                if (candidate.get("snapshot_digest") != change.snapshot.workspace_digest
                        or candidate.get("snapshot_version") != change.workspace_version):
                    return ["G6: candidate snapshot differs from the protected workspace"]
                return []

            issues = snapshot_issues(initial)
            batch_results = list(current.get("last_results", []))
            updates = self._evaluate_checks(current, execute=execute and not issues)
            current.update(updates)
            # 清空返回通道不等于忘掉本批失败；接受前 G1 仍须检查原始工具结果。
            current["last_results"] = batch_results
            # 此处再次全量读取，不能把检查开始时的版本当作接受时版本。
            latest = scan_submission_workspace(self.ctx)
            current["workspace_version"] = latest.workspace_version
            current["workspace_digest"] = latest.snapshot.workspace_digest
            current["workspace_files"] = dict(latest.snapshot.digests)
            if (
                candidate is not None
                and execute
                and not final
                and not issues
                and not current.get("submission_revalidation_pending", False)
                and snapshot_issues(latest)
            ):
                retargeted = {
                    **candidate,
                    "requested_snapshot_digest": candidate.get(
                        "requested_snapshot_digest", candidate["snapshot_digest"]
                    ),
                    "requested_snapshot_version": candidate.get(
                        "requested_snapshot_version", candidate["snapshot_version"]
                    ),
                    "snapshot_digest": latest.snapshot.workspace_digest,
                    "snapshot_version": latest.workspace_version,
                }
                log.info(
                    "run %s revalidating submission workspace version %s as %s",
                    self.ctx.run_id,
                    candidate["snapshot_version"],
                    latest.workspace_version,
                )
                updates.update(AgentState(
                    submission=retargeted,
                    submission_revalidation_pending=True,
                    review=None,
                    completion=None,
                    last_results=batch_results,
                    workspace_version=latest.workspace_version,
                    workspace_digest=latest.snapshot.workspace_digest,
                    workspace_files=dict(latest.snapshot.digests),
                ))
                return updates
            progress = progress_from_gate(
                state,
                evidence=current.get("evidence", []),
                workspace_version=latest.workspace_version,
                workspace_digest=latest.snapshot.workspace_digest,
                results=batch_results,
            )
            current.update(progress)
            updates.update(progress)
            issues.extend(snapshot_issues(latest))
            decision = self.decide(current)
            if issues:
                decision = decision.model_copy(update={
                    "allowed": False,
                    "status": "executed_only" if decision.evidence_ids and
                              decision.missing_checks else "unverified",
                    "reasons": [*decision.reasons, *dict.fromkeys(issues)],
                })
            stale_evidence = [
                {"check_id": check.check_id, "evidence_id": item.id}
                for check in self._checks if check.required
                if (item := self._latest(current, check)) is not None
                and item.status == "passed"
                and (
                    item.workspace_version != latest.workspace_version
                    or current.get("evidence_version", 0) != latest.workspace_version
                    or (candidate is not None and (
                        item.files_digest != candidate.get("snapshot_digest")
                        or item.workspace_version != candidate.get("snapshot_version")
                    ))
                )
            ]
            if self.ctx.events is not None:
                self.ctx.events.emit(
                    EventType.COMPLETION_DECIDED,
                    source="submission" if candidate is not None else "gate",
                    status=decision.status, allowed=decision.allowed,
                    rules=sorted({rule for reason in decision.reasons
                                  for rule in reason.partition(":")[0].split("/")
                                  if rule in {"G1", "G2", "G4", "G5", "G6", "G7", "G8", "G9"}}),
                    missing_checks=decision.missing_checks, invalid_checks=decision.invalid_checks,
                    stale_evidence=stale_evidence,
                    planner_only_checks=decision.planner_only_checks,
                    evidence_ids=decision.evidence_ids, workspace_version=latest.workspace_version,
                    phase="accepted" if decision.allowed else "rejected",
                    snapshot_digest=candidate.get("snapshot_digest") if candidate else None,
                    workspace_digest=latest.snapshot.workspace_digest,
                    reasons=decision.reasons,
                )
            updates.update(AgentState(
                workspace_version=latest.workspace_version,
                workspace_digest=latest.snapshot.workspace_digest,
                workspace_files=dict(latest.snapshot.digests),
                checklist_results=self._checklist_outcomes(current),
                completion=decision, finished=False, submission_accepted=False,
                submission_revalidation_pending=False,
            ))
            if issues and candidate is not None:
                updates["program_stop_reason"] = (
                    "submission workspace changed from target version "
                    f"{candidate['snapshot_version']} to {latest.workspace_version} "
                    "outside the allowed revalidation"
                )
            if decision.allowed:
                updates.update(AgentState(finished=True, status=RunStatus.SUCCEEDED))
                if candidate is not None:
                    accepted = {**candidate, "artifacts": list(candidate["artifacts"])}
                    self.ctx.scratch["submitted"] = accepted
                    self.ctx.scratch["submission_accepted"] = True
                    updates.update(AgentState(submission=accepted, submission_accepted=True))
            elif candidate is not None:
                if not self.ctx.scratch.get("submission_accepted"):
                    self.ctx.scratch.pop("submitted", None)
                updates.update(
                    AgentState(
                        submission=None,
                        artifacts=[],
                        rejected_submission_version=latest.workspace_version,
                    )
                )
                updates["messages"] = [
                    *updates.get("messages", []),
                    HumanMessage(content="Candidate rejected; it may be corrected and resubmitted. "
                                 + "; ".join(decision.reasons)),
                ]
            if final and not decision.allowed:
                updates["status"] = (
                    RunStatus.ABORTED if current.get("status") is RunStatus.ABORTED
                    else RunStatus.FAILED
                )
                updates["error"] = current.get("error") or (
                    f"{decision.status}: missing_checks={json.dumps(decision.missing_checks)}; "
                    f"invalid_checks={json.dumps(decision.invalid_checks)}; "
                    f"reasons={'; '.join(decision.reasons)}"
                )
            return updates

    def _evaluate_checks(self, state: AgentState, *, execute: bool = False) -> AgentState:
        """在全量复核后运行检查并更新门控状态；不给模型完成权。"""
        from agent.graph.state import AgentState

        def refresh() -> AgentState:
            change = scan_submission_workspace(self.ctx)
            return AgentState(
                workspace_version=change.workspace_version,
                workspace_digest=change.snapshot.workspace_digest,
                workspace_files=dict(change.snapshot.digests),
            )

        current = AgentState(**{**state, **refresh()})
        current["evidence"] = list(state.get("evidence", []))
        current["required_checks"] = self.required_checks
        feedback: list[str] = []
        if execute:
            # A re-submission can have the same files but must get a fresh model verdict.
            current["review"] = None
            for check in self._checks:
                if not check.required or self._passed(current, check):
                    continue
                try:
                    timeout = float(max(self.ctx.settings.shell_timeout, 120))
                    deadline = current.get("deadline_at")
                    if deadline is not None:
                        remaining = deadline - time.time()
                        if remaining < 1:
                            raise ToolError("check list exceeded the remaining task time")
                        timeout = min(timeout, remaining)
                    if check.source == "user_confirmed" or self.ctx.settings.sandbox == "docker":
                        item, recovered = self._run_confirmed_check(check, current, timeout)
                    else:
                        item = run_check(
                            check,
                            self.ctx,
                            workspace_version=current["workspace_version"],
                            files_digest=current["workspace_digest"],
                            protected_tests=self._protected[check.check_id],
                            timeout=timeout,
                        )
                        recovered = False
                except SandboxUnavailable:
                    raise
                except ToolError as exc:
                    feedback.append(f"{check.check_id}: invalid execution: {exc}")
                    log.warning("required check %s could not run: %s", check.check_id, exc)
                else:
                    self._issued_commands[item.id] = (check.check_id, tuple(item.command))
                    current["evidence"].append(item)
                    current["evidence_version"] = item.workspace_version
                    if recovered:
                        feedback.append(
                            f"{check.check_id}: recovered {item.status}, exit {item.exit_code}"
                        )
                    else:
                        output = self.ctx.scratch["check_outputs"][item.id]
                        feedback.append(
                            f"{check.check_id}: {item.status}, exit {item.exit_code}\n"
                            + (output.stdout + "\n" + output.stderr)[-3000:]
                        )
                current.update(refresh())
            if (
                self._review_needed()
                and (
                    not current.get("acceptance_criteria") or any(c.required for c in self._checks)
                )
                and all(self._passed(current, check) for check in self._checks if check.required)
            ):
                candidate = current.get("submission")
                if candidate is not None and self.reviewer is not None:
                    try:
                        deadline = current.get("deadline_at")
                        if deadline is not None and time.time() >= deadline:
                            raise ToolError("review exceeded the remaining task time")
                        verdict, usage = self.reviewer(current, self._confirmed_checks)
                        if deadline is not None and time.time() >= deadline:
                            raise ToolError("review exceeded the remaining task time")
                        from agent.graph.state import merge_usage

                        current["usage"] = merge_usage(current, usage)
                        current["review"] = ReviewRecord(
                            checklist_digest=self._confirmed_digest or "",
                            workspace_digest=current["workspace_digest"],
                            submission_digest=candidate["snapshot_digest"],
                            verdict=verdict,
                        )
                        feedback.append(
                            "Independent review: " + (
                                "passed" if self._review_passed(current)
                                else "inconclusive or failed"
                            ) + f"; {verdict.reason}"
                        )
                        feedback.extend(
                            f"{item.requirement} ({item.gap or 'failed'}): {item.evidence[:500]}"
                            for item in verdict.items
                            if not item.passed or item.gap
                        )
                    except (LLMError, StructuredOutputError, ToolError) as exc:
                        feedback.append(f"Independent review unavailable: {exc}")
        decision = self.decide(current)
        updates = AgentState(
            workspace_version=current["workspace_version"],
            workspace_digest=current["workspace_digest"],
            workspace_files=current["workspace_files"],
            required_checks=self.required_checks,
            evidence=current["evidence"],
            evidence_version=current.get("evidence_version", 0),
            review=current.get("review"),
            usage=current.get("usage", Usage()),
            completion=decision,
            last_results=[],
            finished=False,
            submission_accepted=False,
        )
        if feedback:
            updates["messages"] = [
                HumanMessage(content="Required checks (harness):\n" + "\n".join(feedback))
            ]
        return updates
