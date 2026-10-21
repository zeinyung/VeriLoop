"""检查声明、运行证据及完成结论的数据契约。

检查执行入口只接受程序持有的 CheckSpec，并从实际进程与 JUnit 报告产生证据。
完成门在每次判定前全量复核文件版本。覆盖信息只作指标，不作为完成条件。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from agent.errors import SandboxViolation, ToolError
from agent.tools.registry import ToolContext
from agent.tools.shell import _execute_result
from agent.types import RunStatus, new_id
from agent.workspace.protected import ProtectedPaths

if TYPE_CHECKING:
    from agent.graph.state import AgentState

log = logging.getLogger(__name__)


class CheckSpec(BaseModel):
    """由 harness 持有的检查声明；planner 来源只作提示，不进入完成门。"""

    check_id: str = Field(min_length=1)
    name: str
    tool: str
    command_template: list[str] = Field(min_length=1)
    source: Literal["repo_config", "task_meta", "planner"]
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
    failed_tests: list[str] = Field(default_factory=list)
    covered_files: list[str] = Field(default_factory=list)
    coverage_evidence: Literal["runtime", "declared", "none"] = "none"
    agent_initiated: bool = True
    output_digest: str = ""
    files_digest: str = ""
    workspace_version: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    sandbox: str = "local"
    produced_at: float = Field(ge=0, allow_inf_nan=False)


class ProgressSignal(BaseModel):
    """进展观测数据；不在模型中计算指纹、无进展或振荡。"""

    new_diagnostic_evidence: bool = False
    completed_step: bool = False
    newly_passing_tests: int = Field(default=0, ge=0)
    repeated_failure_signature: bool = False
    oscillating_changes: bool = False
    read_only_progress: bool = False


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
) -> VerificationResult:
    """执行程序提供的检查模板；不注册为 Agent 工具，也不接收自拼命令结果。

    版本及摘要由调用方提供，本入口不判定完成或证据新鲜度。pytest 报告在工作区外
    创建并读取后清理；其它命令只按实际进程退出码记录 command 类检查。
    """
    command = list(spec.command_template)
    executable = Path(command[0]).name.lower()
    is_pytest = executable in {"pytest", "pytest.exe"} or (
        re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?", executable) is not None
        and command[1:3] == ["-m", "pytest"]
    )
    report_text = ""
    passed: set[str] = set()
    failed: set[str] = set()
    skipped: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="aca-check-") as directory:
        report = Path(directory).resolve() / "pytest.xml"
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
                "--junitxml=" + str(report),
                "-o",
                "junit_family=xunit1",
            ]
        execution = _execute_result(command, ctx, max(ctx.settings.shell_timeout, 120))
        if execution.exit_code is None:
            raise ToolError(execution.blocked_reason or "check process has no exit code")
        if is_pytest:
            try:
                report_text = report.read_text(encoding="utf-8")
                passed, failed, skipped = _parse_pytest_report(report_text)
            except (OSError, ET.ParseError, ValueError) as exc:
                log.warning("check %s has no usable pytest report: %s", spec.check_id, exc)

    executed = len(passed | failed)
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
) -> list[CheckSpec]:
    """从仓库 pytest 入口和调用方任务元数据生成集合；不读取模型计划。

    仓库存在 tests/、根目录测试文件或 pyproject 的 pytest 配置时，使用固定 pytest
    argv；任务检查是显式传入的可信输入，不能覆盖或放宽同 ID 的仓库检查。
    """
    pytest_config = False
    project = root / "pyproject.toml"
    if project.is_file():
        with project.open("rb") as stream:
            pytest_config = "pytest" in tomllib.load(stream).get("tool", {})
    checks: dict[str, CheckSpec] = {}
    if (root / "tests").is_dir() or any(root.glob("test_*.py")) or pytest_config:
        checks["required_unit_tests"] = CheckSpec(
            check_id="required_unit_tests",
            name="Repository pytest",
            tool="run_tests",
            command_template=[sys.executable, "-m", "pytest", "-q"],
            source="repo_config",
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


class CompletionGate:
    """持有独立可信集合；只有此模块能把运行置为完成及成功。

    当前落实 G1/G2/G4/G5/G6/G7/G8。G6 读取现有 submit_result 的实际成功调用；
    G9 只读测试快照和候选提交协议分别留给 P1-4/P1-5，不声称已具备这些能力。
    """

    def __init__(self, ctx: ToolContext, checks: list[CheckSpec]) -> None:
        self.ctx = ctx
        self._checks = tuple(
            check.model_copy(deep=True)
            for check in checks
            if check.source in {"repo_config", "task_meta"}
        )
        if len({check.check_id for check in self._checks}) != len(self._checks):
            raise ToolError("duplicate required check ID")
        self.paths = ProtectedPaths(ctx.workspace.root)

    @property
    def required_checks(self) -> list[CheckSpec]:
        return [check.model_copy(deep=True) for check in self._checks]

    def _matches(self, check: CheckSpec, result: VerificationResult) -> bool:
        """只允许模板原 argv 或 run_check 追加的固定 pytest 报告选项。"""
        command = list(result.command)
        report_options = [arg for arg in command if arg.startswith("--junitxml=")]
        if result.kind is VerificationKind.TESTS and len(report_options) == 1:
            report_option = report_options[0]
            report = Path(report_option.split("=", 1)[1])
            if not report.is_absolute() or report.is_relative_to(self.paths.root):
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
        return bool(
            item
            and not item.agent_initiated
            and self._matches(check, item)
            and item.status == "passed"
            and item.exit_code == 0
            and item.executed_count > 0
            and item.workspace_version == state.get("workspace_version", 0)
            and state.get("evidence_version", 0) == state.get("workspace_version", 0)
        )

    def decide(self, state: AgentState) -> CompletionDecision:
        """忽略计划声明和 state 中被改写的检查集合，逐条判定当前证据。"""
        required = [check for check in self._checks if check.required]
        passed = [check for check in required if self._passed(state, check)]
        missing = [check.check_id for check in required if check not in passed]
        invalid = [
            check.check_id
            for check in required
            if (item := self._latest(state, check)) is not None
            and (item.status == "invalid" or item.agent_initiated or not self._matches(check, item))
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
        if not required:
            reasons.append("G2: no trusted required checks declared")
        if missing:
            reasons.append(
                "G2/G4/G5: missing, failed, invalid or stale checks: " + ", ".join(missing)
            )
        needs_submission = bool(
            plan
            and any(
                step.expected_tool == "submit_result" or "submit_result" in step.description.lower()
                for step in plan.steps
            )
        )
        submitted = bool(self.ctx.scratch.get("submitted"))
        if needs_submission and not submitted:
            reasons.append("G6: the plan requires an actual successful submit_result call")
        for artifact in state.get("artifacts", []):
            try:
                path = self.paths.require_protected(artifact)
                if not path.is_file():
                    raise ToolError(f"artifact is not a regular file: {artifact}")
            except (SandboxViolation, ToolError, OSError) as exc:
                reasons.append(f"G8: {exc}")
        allowed, partial = not reasons, bool(passed and missing)
        return CompletionDecision(
            allowed=allowed,
            status="verified" if allowed else "executed_only" if partial else "unverified",
            reasons=reasons,
            evidence_ids=[self._latest(state, check).id for check in passed],
            missing_checks=missing,
            invalid_checks=invalid,
        )

    def evaluate(
        self, state: AgentState, *, execute: bool = False, final: bool = False
    ) -> AgentState:
        """在全量复核后运行检查并更新门控状态；不给模型完成权。"""
        from agent.graph.state import AgentState

        watcher = self.ctx.scratch["workspace_watcher"]

        def refresh() -> AgentState:
            change = watcher.scan(full=True)
            if self.ctx.on_files_changed is not None:
                self.ctx.on_files_changed(change)
            return AgentState(
                workspace_version=change.workspace_version,
                workspace_digest=change.snapshot.workspace_digest,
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
                    item = run_check(
                        check,
                        self.ctx,
                        workspace_version=current["workspace_version"],
                        files_digest=current["workspace_digest"],
                    )
                except ToolError as exc:
                    feedback.append(f"{check.check_id}: invalid execution: {exc}")
                    log.warning("required check %s could not run: %s", check.check_id, exc)
                else:
                    current["evidence"].append(item)
                    current["evidence_version"] = item.workspace_version
                    output = self.ctx.scratch["check_outputs"][item.id]
                    feedback.append(
                        f"{check.check_id}: {item.status}, exit {item.exit_code}\n"
                        + (output.stdout + "\n" + output.stderr)[-3000:]
                    )
                current.update(refresh())
        decision = self.decide(current)
        updates = AgentState(
            workspace_version=current["workspace_version"],
            workspace_digest=current["workspace_digest"],
            required_checks=self.required_checks,
            evidence=current["evidence"],
            evidence_version=current.get("evidence_version", 0),
            completion=decision,
            last_results=[],
            finished=False,
            submission_accepted=False,
        )
        if feedback:
            updates["messages"] = [
                HumanMessage(content="Required checks (harness):\n" + "\n".join(feedback))
            ]
        if decision.allowed:
            updates.update(finished=True, status=RunStatus.SUCCEEDED)
            updates["submission_accepted"] = any(
                result.tool == "submit_result" and result.ok
                for result in state.get("last_results", [])
            ) or state.get("submission_accepted", False)
        elif final:
            updates["status"] = (
                RunStatus.ABORTED if state.get("status") is RunStatus.ABORTED else RunStatus.FAILED
            )
            updates["error"] = state.get("error") or (
                f"{decision.status}: missing_checks={json.dumps(decision.missing_checks)}; "
                f"invalid_checks={json.dumps(decision.invalid_checks)}; "
                f"reasons={'; '.join(decision.reasons)}"
            )
        return updates
