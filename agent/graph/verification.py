"""检查声明、运行证据及完成结论的数据契约。

检查执行入口只接受程序持有的 CheckSpec，并从实际进程与 JUnit 报告产生证据。
完成门在每次判定前全量复核文件版本。覆盖信息只作指标，不作为完成条件。
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from agent.checks import CheckOutcome, ProposedCheck, ReviewRecord, ReviewVerdict, checks_digest
from agent.errors import LLMError, SandboxViolation, StructuredOutputError, ToolError
from agent.graph.protected_tests import ProtectedTests, discover_test_inputs, is_pytest_command
from agent.observability.events import EventType
from agent.policy.risk import RiskPolicy, classify_argv
from agent.tools.registry import ToolContext
from agent.tools.shell import _execute_result
from agent.types import Observation, RunStatus, StepStatus, ToolResult, Usage, new_id
from agent.workspace.protected import ProtectedPaths
from agent.workspace.watcher import WorkspaceChange, WorkspaceWatcher

if TYPE_CHECKING:
    from agent.graph.state import AgentState
    from agent.memory.runtime import MemoryRuntime

log = logging.getLogger(__name__)

READ_EVIDENCE_TOOLS = frozenset({
    "list_dir", "read_file", "find_files", "grep", "search_knowledge", "recall",
})


def _set_descriptor_lock(descriptor: int, *, acquire: bool) -> None:
    """Apply the native advisory lock without importing Unix modules on Windows."""
    if os.name == "nt":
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


def collect_submission_candidate(ctx: ToolContext, state: AgentState) -> AgentState:
    """把本批工具登记的候选移入 state，保留拒绝时恢复计划游标所需的步骤 ID。"""
    from agent.graph.state import AgentState

    pending = ctx.scratch.get("submitted")
    if pending is None or ctx.scratch.get("submission_accepted"):
        return AgentState()
    candidate = {**ctx.scratch.pop("submitted"), "artifacts": list(pending["artifacts"])}
    plan = state.get("plan")
    candidate["step_id"] = plan.current.id if plan is not None and plan.current else None
    return AgentState(
        submission=candidate,
        submission_accepted=False,
        artifacts=list(candidate["artifacts"]),
    )


class CheckSpec(BaseModel):
    """由 harness 持有的检查声明；planner 来源只作提示，不进入完成门。"""

    check_id: str = Field(min_length=1)
    name: str
    tool: str
    command_template: list[str] = Field(min_length=1)
    source: Literal["repo_config", "task_meta", "planner", "user_confirmed"]
    required: bool = True
    protected_inputs: list[str] = Field(default_factory=list)
    coverage: list[str] = Field(default_factory=list)


class VerificationKind(str, Enum):
    TESTS = "tests"
    LINT = "lint"
    TYPECHECK = "typecheck"
    RUNTIME = "runtime"
    COMMAND = "command"


class VerificationResult(BaseModel):
    """实际执行的一份证据；status 必须由执行结果解析器明确给出。"""

    id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    kind: VerificationKind
    command: list[str] = Field(min_length=1)
    exit_code: int
    status: Literal["passed", "failed", "invalid"]
    collected_count: int = Field(default=0, ge=0)
    executed_count: int = Field(default=0, ge=0)
    passed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    failure_signature: str = ""
    collected_tests: list[str] = Field(default_factory=list)
    passed_tests: list[str] = Field(default_factory=list)
    failed_tests: list[str] = Field(default_factory=list)
    covered_files: list[str] = Field(default_factory=list)
    coverage_evidence: Literal["runtime", "declared", "none"] = "none"
    agent_initiated: bool = True
    output_digest: str = ""
    files_digest: str = ""
    workspace_version: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    sandbox: str = "local"
    isolation: Literal["readonly", "degraded", "not_applicable"] = "not_applicable"
    protection_issues: list[str] = Field(default_factory=list)
    protection_notes: list[str] = Field(default_factory=list)
    produced_at: float = Field(ge=0, allow_inf_nan=False)


class ProgressSignal(BaseModel):
    """进展观测数据；不在模型中计算指纹、无进展或振荡。"""

    new_diagnostic_evidence: bool = False
    completed_step: bool = False
    newly_passing_tests: int = Field(default=0, ge=0)
    repeated_failure_signature: bool = False
    oscillating_changes: bool = False
    read_only_progress: bool = False


_TIMESTAMP_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{2}:\d{2}:\d{2}(?:\.\d+)?)\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
    r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b"
)
_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]{6,}\b")
_RANDOM_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_PID_RE = re.compile(r"\b(?:pid|process)\s*(?:=|:)?\s*\d+\b", re.IGNORECASE)
_DURATION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?|s|sec|seconds?)\b",
    re.IGNORECASE,
)
_WINDOWS_PATH_RE = re.compile(r"(?i)(?<![\w])(?:[A-Z]:\\[^\r\n\t\"']+)")
_POSIX_PATH_RE = re.compile(r"(?<![\w])/(?:[^/\s:\"']+/)+[^/\s:\"']+")
_EXCEPTION_RE = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception|Failure))\b")
_PYTHON_FRAME_RE = re.compile(r"File\s+[\"']([^\"']+)[\"'],\s+line\s+(\d+)")
_PYTEST_FRAME_RE = re.compile(r"(?m)(?:^|\s)([\w./\\-]+\.py):(\d+)(?::|\s|$)")


def _stable_fragment(text: str) -> str:
    """移除不稳定值；结构化字段在调用此函数前单独提取。"""
    value = _TIMESTAMP_RE.sub("<timestamp>", text)
    value = _UUID_RE.sub("<uuid>", value)
    value = _ADDRESS_RE.sub("<address>", value)
    value = _RANDOM_HEX_RE.sub("<hex>", value)
    value = _PID_RE.sub("pid=<pid>", value)
    value = _DURATION_RE.sub("<duration>", value)
    value = _WINDOWS_PATH_RE.sub("<path>", value)
    value = _POSIX_PATH_RE.sub("<path>", value)
    return " ".join(value.split())


def _application_frame(text: str) -> str:
    frames = [*_PYTHON_FRAME_RE.findall(text), *_PYTEST_FRAME_RE.findall(text)]
    candidates: list[str] = []
    for path, line in frames:
        normalized = path.replace("\\", "/")
        lowered = normalized.lower()
        if any(part in lowered for part in ("/site-packages/", "/_pytest/", "/python")):
            continue
        filename = normalized.rsplit("/", 1)[-1]
        if filename:
            candidates.append(f"{filename}:{line}")
    return candidates[-1] if candidates else ""


def _failure_components(text: str, failed_tests: list[str]) -> dict[str, object]:
    exceptions = _EXCEPTION_RE.findall(text)
    assertion = ""
    for line in reversed(text.splitlines()):
        if re.search(r"(?:^|\s)(?:E\s+)?(?:assert\b|AssertionError\b)", line):
            assertion = _stable_fragment(line)[:120]
            break
    components: dict[str, object] = {
        "exception": exceptions[-1] if exceptions else "",
        "failed_tests": sorted(dict.fromkeys(failed_tests)),
        "frame": _application_frame(text),
        "assertion": assertion,
    }
    if not any(components.values()):
        stable_lines = [_stable_fragment(line) for line in text.splitlines() if line.strip()]
        components["detail"] = (stable_lines[-1] if stable_lines else "unknown failure")[:120]
    return components


def normalize_failure_signature(text: str, *, failed_tests: list[str] | None = None) -> str:
    """将失败输出压缩为稳定事实后取摘要，避免路径/时间等噪声拆散同一错误。"""
    components = _failure_components(text, failed_tests or [])
    payload = json.dumps(components, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _diagnostic_signature(text: str) -> str:
    """只把带异常类型或应用定位的内容视为诊断，普通 ls/cat 输出不算。"""
    components = _failure_components(text, [])
    if not components.get("exception") and not components.get("frame"):
        return ""
    payload = json.dumps(components, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def progress_from_observation(
    state: AgentState,
    observation: Observation,
    results: list[ToolResult],
) -> AgentState:
    """用本轮真实 Observer/工具事实产生新信号；每次调用都从空信号开始。"""
    from agent.graph.state import AgentState

    diagnostics = list(state.get("diagnostic_signatures", []))
    known = set(diagnostics)
    new_diagnostic = False
    read_only_progress = False
    for result in results:
        text = result.content if result.ok else (result.error or "")
        signature = _diagnostic_signature(text)
        if not signature or signature in known:
            continue
        known.add(signature)
        diagnostics.append(signature)
        new_diagnostic = True
        if result.ok and result.metadata.get("mutating") is False:
            read_only_progress = True
    return AgentState(
        progress=ProgressSignal(
            new_diagnostic_evidence=new_diagnostic,
            completed_step=observation.step_satisfied and all(result.ok for result in results),
            read_only_progress=read_only_progress,
        ),
        diagnostic_signatures=diagnostics,
    )


def progress_from_gate(
    state: AgentState,
    *,
    evidence: list[VerificationResult],
    workspace_version: int,
    workspace_digest: str,
    results: list[ToolResult],
) -> AgentState:
    """合并 gate 新证据、测试集合差分与内容回环；所有游标均只前进一次。"""
    from agent.graph.state import AgentState

    signal = state.get("progress", ProgressSignal()).model_copy(deep=True)
    consumed = list(state.get("progress_evidence_ids", []))
    consumed_set = set(consumed)
    diagnostics = list(state.get("diagnostic_signatures", []))
    diagnostic_set = set(diagnostics)
    snapshots = {
        key: {
            "collected": list(value.get("collected", [])),
            "passed": list(value.get("passed", [])),
        }
        for key, value in state.get("progress_test_snapshots", {}).items()
    }
    for item in evidence:
        if item.id in consumed_set:
            continue
        consumed_set.add(item.id)
        consumed.append(item.id)
        if item.failure_signature:
            if item.failure_signature in diagnostic_set:
                if item.status == "failed":
                    signal.repeated_failure_signature = True
            else:
                diagnostic_set.add(item.failure_signature)
                diagnostics.append(item.failure_signature)
                signal.new_diagnostic_evidence = True
        if item.kind is not VerificationKind.TESTS or not item.collected_tests:
            continue
        collected = sorted(dict.fromkeys(item.collected_tests))
        passed = sorted(dict.fromkeys(item.passed_tests))
        previous = snapshots.get(item.check_id)
        if previous is not None and previous["collected"] == collected:
            signal.newly_passing_tests += len(set(passed) - set(previous["passed"]))
        snapshots[item.check_id] = {"collected": collected, "passed": passed}

    history = list(state.get("digest_history", []))
    appended_digest = bool(workspace_digest and (not history or history[-1] != workspace_digest))
    if appended_digest:
        history.append(workspace_digest)
    signal.oscillating_changes = bool(
        appended_digest
        and signal.newly_passing_tests == 0
        and len(history) >= 3
        and history[-3]
        and history[-3] == history[-1]
        and history[-3] != history[-2]
    )

    iteration = state.get("iterations", 0)
    fresh_round = iteration > state.get("progress_round", 0)
    observation = state.get("last_observation")
    step_id = observation.step_id if observation is not None else None
    same_step = step_id == state.get("progress_step_id")
    changed = workspace_version > state.get("workspace_version", 0)
    previous_change = state.get("files_changed_since_step", False) if same_step else False
    files_changed = previous_change or changed
    positive = bool(
        signal.new_diagnostic_evidence
        or signal.completed_step
        or signal.newly_passing_tests > 0
        or signal.read_only_progress
    )
    return AgentState(
        progress=signal,
        progress_evidence_ids=consumed,
        diagnostic_signatures=diagnostics,
        progress_test_snapshots=snapshots,
        digest_history=history,
        progress_round=iteration if fresh_round else state.get("progress_round", 0),
        progress_step_id=step_id,
        files_changed_since_step=files_changed,
        step_progress_version=state.get("step_progress_version", 0) + int(fresh_round and positive),
        last_success_tool_seq=state.get("last_success_tool_seq", 0)
        + (sum(1 for result in results if result.ok) if fresh_round else 0),
    )


class RecoveryDecision(str, Enum):
    CONTINUE = "continue"
    RETRY = "retry"
    ADJUST = "adjust"
    REPLAN = "replan"
    GIVE_UP = "give_up"  # 只供程序化终止条件使用，裁决模型不得自行产出。


class CompletionDecision(BaseModel):
    """完成门的结构化结论；模型自身不作完成判定。"""

    allowed: bool
    status: Literal["verified", "executed_only", "unverified"]
    reasons: list[str]
    evidence_ids: list[str]
    missing_checks: list[str] = Field(default_factory=list)
    planner_only_checks: list[str] = Field(default_factory=list)
    invalid_checks: list[str] = Field(default_factory=list)


def run_check(
    spec: CheckSpec,
    ctx: ToolContext,
    *,
    workspace_version: int,
    files_digest: str,
    protected_tests: ProtectedTests | None = None,
    timeout: float | None = None,
) -> VerificationResult:
    """执行可信模板，并记录 G9 隔离事实；启动基线只能由调用方提前冻结。"""
    if protected_tests is not None and protected_tests.applicable:
        with protected_tests.execution(spec.command_template, ctx) as protected:
            actual = spec.model_copy(update={"command_template": protected.command})
            result = _run_check(
                actual, protected.context or ctx, workspace_version=workspace_version,
                files_digest=files_digest, timeout=timeout,
            )
        result.isolation = protected.isolation
        result.protection_issues = protected.issues
        result.protection_notes = protected.notes
        if protected.issues:
            result.status = "invalid"
            result.failure_signature = normalize_failure_signature(
                "G9: " + "; ".join(protected.issues)
            )
    else:
        result = _run_check(spec, ctx, workspace_version=workspace_version,
                            files_digest=files_digest, timeout=timeout)
    if ctx.events is not None:
        # 原有 Windows trace 调用方可能按系统编码读取；诊断标签用 ASCII，
        # 证据及验收报告仍保留中文原文，不改事件总线/TraceWriter 的编码契约。
        trace_notes = {
            "degraded 无法阻止运行中删除后恢复":
                "degraded cannot prevent delete-and-restore during execution",
            "验收标准被改动": "acceptance criteria modified",
        }
        ctx.events.emit(
            EventType.VERIFICATION_RECORDED, source="harness", check_id=spec.check_id,
            evidence_id=result.id, status=result.status, isolation=result.isolation,
            exit_code=result.exit_code, failure_signature=result.failure_signature,
            output_digest=result.output_digest, files_digest=result.files_digest,
            workspace_version=result.workspace_version, duration_ms=result.duration_ms,
            agent_initiated=result.agent_initiated, sandbox=result.sandbox,
            failed_tests=result.failed_tests,
            protection_issues=result.protection_issues,
            protection_notes=[trace_notes.get(note, note) for note in result.protection_notes],
        )
    return result


def _run_check(
    spec: CheckSpec, ctx: ToolContext, *, workspace_version: int, files_digest: str,
    timeout: float | None = None,
) -> VerificationResult:
    """执行程序提供的检查模板；不注册为 Agent 工具，也不接收自拼命令结果。

    版本及摘要由调用方提供，本入口不判定完成或证据新鲜度。pytest 报告在工作区外
    创建；Docker 从容器临时目录读取，其它后端从主机临时目录读取。
    """
    command = list(spec.command_template)
    is_pytest = is_pytest_command(command)
    report_text = ""
    passed: set[str] = set()
    failed: set[str] = set()
    skipped: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="aca-check-") as directory:
        report = Path(directory).resolve() / "pytest.xml"
        report_path = (
            f"/tmp/{Path(directory).name}.xml"
            if ctx.settings.sandbox == "docker" else str(report)
        )
        if report.is_relative_to(ctx.workspace.root.resolve()):
            raise ToolError("harness reports must be stored outside the workspace")
        if is_pytest:
            if any(arg.split("=", 1)[0] in {"--junitxml", "--junit-xml"} for arg in command):
                raise ToolError("the harness owns the pytest JUnit report path")
            # 在 '--' 之前追加；不得把 harness 选项当作测试文件名。
            position = command.index("--") if "--" in command else len(command)
            command[position:position] = [
                "-p",
                "no:cacheprovider",
                "--junitxml=" + report_path,
                "-o",
                "junit_family=xunit1",
            ]
        execution = _execute_result(
            command, ctx, timeout if timeout is not None else max(ctx.settings.shell_timeout, 120)
        )
        if execution.exit_code is None:
            raise ToolError(execution.blocked_reason or "check process has no exit code")
        if is_pytest:
            try:
                if execution.backend == "docker":
                    if execution.timed_out:
                        raise ValueError("pytest timed out before its report could be read")
                    fetched = _execute_result(["cat", report_path], ctx, 10)
                    if fetched.exit_code != 0:
                        raise ValueError("container pytest report is unavailable")
                    report_text = fetched.stdout
                else:
                    report_text = report.read_text(encoding="utf-8")
                passed, failed, skipped = _parse_pytest_report(report_text)
            except (OSError, ET.ParseError, ValueError) as exc:
                log.warning("check %s has no usable pytest report: %s", spec.check_id, exc)

    executed = len(passed | failed)
    status: Literal["passed", "failed", "invalid"]
    if execution.timed_out or execution.exit_code == 1:
        status = "failed"
    elif execution.exit_code == 0 and (not is_pytest or executed > 0):
        status = "passed"
    else:
        status = "invalid" if is_pytest else "failed"
    result = VerificationResult(
        id=new_id("evidence"),
        check_id=spec.check_id,
        kind=VerificationKind.TESTS if is_pytest else VerificationKind.COMMAND,
        command=command,
        exit_code=execution.exit_code,
        status=status,
        collected_count=len(passed | failed | skipped) if is_pytest else 1,
        executed_count=executed if is_pytest else 1,
        passed_count=len(passed) if is_pytest else int(status == "passed"),
        failed_count=len(failed) if is_pytest else int(status == "failed"),
        skipped_count=len(skipped),
        failure_signature=(
            normalize_failure_signature(
                "\n".join([execution.stdout, execution.stderr, report_text]),
                failed_tests=sorted(failed),
            )
            if status != "passed"
            else ""
        ),
        collected_tests=sorted(passed | failed | skipped),
        passed_tests=sorted(passed),
        failed_tests=sorted(failed),
        agent_initiated=False,
        output_digest=hashlib.sha256(
            json.dumps(
                [execution.stdout, execution.stderr, report_text],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest(),
        files_digest=files_digest,
        workspace_version=workspace_version,
        duration_ms=execution.duration_ms,
        sandbox=execution.backend,
        produced_at=time.time(),
    )
    ctx.scratch.setdefault("check_outputs", {})[result.id] = execution
    return result


def _parse_pytest_report(report_text: str) -> tuple[set[str], set[str], set[str]]:
    """按 testcase 事实计数；跳过/xfail 不算执行，收集错误不冒充已收集用例。"""
    root = ET.fromstring(report_text)
    if root.tag not in {"testsuites", "testsuite"}:
        raise ValueError("not a JUnit test suite")
    outcomes: dict[str, int] = {}
    for case in root.iter("testcase"):
        if any(
            child.get("message") in {"collection failure", "collection skipped"} for child in case
        ):
            continue
        name = case.get("name")
        if not name:
            raise ValueError("JUnit testcase has no name")
        filename = case.get("file", "").replace("\\", "/")
        classname = case.get("classname", "")
        module = filename.removesuffix(".py").replace("/", ".").replace("\\", ".")
        classes = classname.removeprefix(module).strip(".") if filename else classname
        node_id = "::".join(part for part in [filename, *classes.split("."), name] if part)
        outcome = (
            2
            if case.find("failure") is not None or case.find("error") is not None
            else (1 if case.find("skipped") is not None else 0)
        )
        # 同一用例可能同时有 call failure 与 teardown error，只计一次。
        outcomes[node_id] = max(outcomes.get(node_id, 0), outcome)
    return (
        {name for name, value in outcomes.items() if value == 0},
        {name for name, value in outcomes.items() if value == 2},
        {name for name, value in outcomes.items() if value == 1},
    )


def build_required_checks(
    root: Path,
    task_checks: list[CheckSpec] | None = None,
    *,
    include_repo_pytest: bool = False,
    python_executable: str = sys.executable,
) -> list[CheckSpec]:
    """从可信调用方输入生成集合；固定评测可显式要求仓库 pytest。

    普通运行不自动要求全量 pytest；任务检查不能覆盖同 ID 的固定评测检查。
    """
    checks: dict[str, CheckSpec] = {}
    pytest_config = False
    project = root / "pyproject.toml"
    if include_repo_pytest and project.is_file():
        with project.open("rb") as stream:
            pytest_config = "pytest" in tomllib.load(stream).get("tool", {})
    if include_repo_pytest and (
        (root / "tests").is_dir() or any(root.glob("test_*.py")) or pytest_config
    ):
        checks["required_unit_tests"] = CheckSpec(
            check_id="required_unit_tests",
            name="Repository pytest",
            tool="run_tests",
            command_template=[python_executable, "-m", "pytest", "-q"],
            source="repo_config",
            protected_inputs=discover_test_inputs(root),
        )
    for check in task_checks or []:
        if check.source == "planner":
            continue
        value = check.model_copy(deep=True, update={"source": "task_meta"})
        if value.check_id in checks:
            raise ToolError(
                f"task checks cannot replace repository/duplicate check {value.check_id}"
            )
        checks[value.check_id] = value
    return list(checks.values())


def capture_protected_tests(
    root: Path, checks: list[CheckSpec], task_meta: dict[str, object] | None = None,
) -> dict[str, object]:
    """Freeze all task-start test inputs before the first graph invocation."""
    metadata = dict(task_meta or {})
    baseline = metadata.get("baseline_dir")
    if baseline is not None and not isinstance(baseline, (str, Path)):
        raise ToolError("task baseline_dir must be a path")
    allow_edits = metadata.get("allow_test_edits", False)
    if not isinstance(allow_edits, bool):
        raise ToolError("task allow_test_edits must be boolean")
    initial_inputs = discover_test_inputs(root)
    protected = {
        check.check_id: ProtectedTests(
            root,
            check.protected_inputs or (
                initial_inputs if is_pytest_command(check.command_template) else []
            ),
            baseline_dir=Path(baseline) if baseline is not None else None,
            allow_test_edits=allow_edits,
        ).snapshot()
        for check in checks if check.source in {"repo_config", "task_meta"}
    }
    return {
        "base": protected,
        "dynamic": ProtectedTests(
            root, initial_inputs,
            baseline_dir=Path(baseline) if baseline is not None else None,
            allow_test_edits=allow_edits,
        ).snapshot(),
    }


class CompletionGate:
    """持有独立可信集合；只有此模块能把运行置为完成及成功。

    G9 在构造时冻结测试输入，执行前后复核，不能建立只读时使用 degraded 摘要核对。
    G6 绑定 submit_result 的候选快照；排他验收与接受前复核通过后才接受。
    """

    def __init__(
        self, ctx: ToolContext, checks: list[CheckSpec], *,
        task_meta: dict[str, object] | None = None,
        memory_runtime: MemoryRuntime | None = None,
        reviewer: Callable[
            [AgentState, list[ProposedCheck]], tuple[ReviewVerdict, Usage]
        ] | None = None,
        protected_snapshot: dict[str, object] | None = None,
    ) -> None:
        self.ctx = ctx
        self.memory_runtime = memory_runtime
        self.reviewer = reviewer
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
            if check.command is not None and digest is not None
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
        key = hashlib.sha256(json.dumps([
            self.ctx.run_id, check.check_id, check.command_template,
            candidate.get("snapshot_digest"), candidate.get("snapshot_version"),
        ], ensure_ascii=False).encode("utf-8")).hexdigest()
        started, completed = self._check_intent(key)
        if completed is not None:
            if completed.check_id != check.check_id or not self._matches(check, completed):
                raise ToolError("recorded check does not match the confirmed command")
            return completed, True
        if started:
            raise ToolError("check execution has an uncertain prior outcome; no automatic retry")
        self._authorize_confirmed_check(check)
        self._append_check_intent({"key": key, "phase": "pre"})
        item = run_check(
            check, self.ctx,
            workspace_version=state["workspace_version"],
            files_digest=state["workspace_digest"],
            protected_tests=self._protected[check.check_id],
            timeout=timeout,
        )
        self._append_check_intent({
            "key": key, "phase": "post", "evidence": item.model_dump(mode="json"),
        })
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
        plan = state.get("plan")
        return bool(
            state.get("initial_workspace_files") is not None
            and state.get("initial_workspace_files") == state.get("workspace_files")
            and state.get("successful_reads", 0) > 0
            and not state.get("successful_write_tool", False)
            and not state.get("code_tool_used", False)
            and not state.get("artifacts")
            and plan is not None
            and plan.verification_intent == "read_only"
            and plan.steps
            and all(step.expected_tool in READ_EVIDENCE_TOOLS | {"submit_result"}
                    for step in plan.steps)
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
                and item.passed and item.evidence.strip()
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
                check_id = f"confirmed_{self._confirmed_digest[:16]}_{index}"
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
                        "passed" if record.verdict.task_covered
                        and item.requirement == proposal.requirement
                        and item.passed and item.evidence.strip()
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
        plan = state.get("plan")
        if (
            plan is None
            or not plan.steps
            or not plan.complete
            or state.get("error")
            or any(not result.ok for result in state.get("last_results", []))
        ):
            reasons.append("G1: the plan is incomplete or the run was aborted")
        read_only = not required and self._read_only_delivery(state)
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
            status=("unverified" if read_only else "verified") if allowed
            else "executed_only" if partial else "unverified",
            reasons=reasons,
            evidence_ids=[
                item.id
                for check in passed
                if (item := self._latest(state, check)) is not None
            ],
            missing_checks=missing,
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
        """绑定候选提交时的内容；拒绝不持久占用候选或接受锁。"""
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
            if self.memory_runtime is not None:
                from agent.graph.state import merge_usage

                # 自动提取只落 inbox：失败保留事件范围，且绝不改变任务结果。
                try:
                    runtime = self.memory_runtime.process(
                        current.get("memory_event_ids", [])
                    )
                except Exception as exc:  # noqa: BLE001 - 记忆失败不能拖垮完成门
                    log.warning("memory capture failed: %s", exc)
                    if self.ctx.events is not None:
                        self.ctx.events.emit(
                            EventType.WARNING,
                            message=f"memory_capture_failed: {type(exc).__name__}: {exc}",
                        )
                else:
                    current["memory_event_ids"] = list(runtime.processed_event_ids)
                    current["usage"] = merge_usage(current, runtime.usage)
                    updates["memory_event_ids"] = list(runtime.processed_event_ids)
                    updates["usage"] = current["usage"]
                    if self.ctx.events is not None:
                        self.ctx.events.emit(
                            EventType.MEMORY_CAPTURE_RECORDED,
                            status=runtime.status,
                            job_id=runtime.job_id,
                            candidates=runtime.candidates,
                            watermark_advanced=runtime.advanced,
                            detail=runtime.detail[:200],
                        )
            updates.update(AgentState(
                workspace_version=latest.workspace_version,
                workspace_digest=latest.snapshot.workspace_digest,
                workspace_files=dict(latest.snapshot.digests),
                checklist_results=self._checklist_outcomes(current),
                completion=decision, finished=False, submission_accepted=False,
            ))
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
                updates.update(AgentState(submission=None, artifacts=[]))
                plan = current.get("plan")
                if plan is not None:
                    restored = plan.model_copy(deep=True)
                    for step in restored.steps:
                        if step.id == candidate.get("step_id") and step.status is StepStatus.DONE:
                            step.status = StepStatus.PENDING
                            step.notes = "candidate rejected; correct and resubmit"
                    updates["plan"] = restored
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
                    if check.source == "user_confirmed":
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
            if self._review_needed() and all(
                self._passed(current, check) for check in self._checks if check.required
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
