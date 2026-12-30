"""Execute trusted checks and derive evidence from process and JUnit results."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

from agent.errors import ToolError
from agent.graph.protected_tests import ProtectedTests, discover_test_inputs, is_pytest_command
from agent.graph.verification_progress import normalize_failure_signature
from agent.graph.verification_types import CheckSpec, VerificationKind, VerificationResult
from agent.observability.events import EventType
from agent.sandbox.docker import SandboxUnavailable
from agent.tools.registry import ToolContext
from agent.tools.shell import _execute_result
from agent.types import new_id

log = logging.getLogger(__name__)


def run_check(
    spec: CheckSpec,
    ctx: ToolContext,
    *,
    workspace_version: int,
    files_digest: str,
    protected_tests: ProtectedTests | None = None,
    timeout: float | None = None,
    before_dispatch: Callable[[], None] | None = None,
) -> VerificationResult:
    """执行可信模板，并记录 G9 隔离事实；启动基线只能由调用方提前冻结。"""
    if protected_tests is not None and protected_tests.applicable:
        with protected_tests.execution(spec.command_template, ctx) as protected:
            actual = spec.model_copy(update={"command_template": protected.command})
            result = _run_check(
                actual,
                protected.context or ctx,
                workspace_version=workspace_version,
                files_digest=files_digest,
                timeout=timeout,
                snapshot_name=protected.snapshot_name,
                before_dispatch=before_dispatch,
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
        result = _run_check(
            spec,
            ctx,
            workspace_version=workspace_version,
            files_digest=files_digest,
            timeout=timeout,
            before_dispatch=before_dispatch,
        )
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
    timeout: float | None = None, snapshot_name: str = "",
    before_dispatch: Callable[[], None] | None = None,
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
            command,
            replace(ctx, before_command=before_dispatch) if before_dispatch else ctx,
            timeout if timeout is not None else max(ctx.settings.shell_timeout, 120),
        )
        if execution.backend == "docker" and (execution.exit_code is None or execution.timed_out):
            raise ToolError("Docker check outcome unknown", error_type="unknown_side_effect")
        if execution.exit_code is None:
            raise ToolError(execution.blocked_reason or "check process has no exit code")
        if is_pytest:
            try:
                if execution.backend == "docker":
                    # /tmp belongs to the original instance; never replace it for readback.
                    fetched = _execute_result(["cat", report_path], ctx, 10, allow_rebuild=False)
                    if fetched.exit_code != 0:
                        raise ValueError("container pytest report is unavailable")
                    report_text = fetched.stdout
                else:
                    report_text = report.read_text(encoding="utf-8")
                passed, failed, skipped = _parse_pytest_report(report_text, snapshot_name)
            except (OSError, ET.ParseError, ValueError, SandboxUnavailable) as exc:
                log.warning("check %s has no usable pytest report: %s", spec.check_id, exc)

    executed = len(passed | failed)
    status: Literal["passed", "failed", "invalid"]
    if execution.timed_out or execution.exit_code == 1:
        status = "failed"
    elif execution.exit_code == 0 and (not is_pytest or executed > 0):
        status = "passed"
    else:
        status = "invalid" if is_pytest else "failed"
    diagnostic = "\n".join([execution.stdout, execution.stderr, report_text])
    if snapshot_name:
        # Windows tracebacks may include a relative path to the temporary test copy.
        diagnostic = diagnostic.replace(snapshot_name, "<snapshot>")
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
                diagnostic, failed_tests=sorted(failed),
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


def _parse_pytest_report(
    report_text: str, snapshot_name: str = "",
) -> tuple[set[str], set[str], set[str]]:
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
        # JUnit may report the temporary copy relative to pytest's root or by absolute path.
        # Only strip this execution's snapshot, keeping package paths and test selectors.
        if snapshot_name:
            parts = filename.split("/")
            if snapshot_name in parts:
                filename = "/".join(parts[parts.index(snapshot_name) + 1 :])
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
