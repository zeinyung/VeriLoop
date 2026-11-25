"""真实 pytest 退出码、harness 报告及原始执行结果的验收。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agent.errors import ToolError
from agent.graph import check_runner, verification
from agent.graph.verification import CheckSpec, VerificationKind, VerificationResult, run_check
from agent.tools import registry, shell
from agent.tools.registry import ToolContext
from agent.types import ExecutionResult, ToolCall
from agent.workspace.watcher import WorkspaceWatcher


def spec(*arguments: str) -> CheckSpec:
    return CheckSpec(
        check_id="required_unit_tests",
        name="项目测试",
        tool="run_tests",
        command_template=[sys.executable, "-m", "pytest", "-q", *arguments],
        source="repo_config",
        protected_inputs=["test_app.py"],
    )


def run(ctx: ToolContext, check: CheckSpec) -> VerificationResult:
    # 此处显式传入测试元数据；真实版本/摘要的运行装配在 P1-3。
    return run_check(check, ctx, workspace_version=7, files_digest="a" * 64)


@pytest.mark.parametrize(
    ("exit_code", "status", "source", "conftest", "arguments"),
    [
        (0, "passed", "def test_ok():\n    assert True\n", "", []),
        (1, "failed", "def test_bad():\n    assert False\n", "", []),
        (2, "invalid", "def test_broken(:\n", "", []),
        (
            3,
            "invalid",
            "def test_ok(): pass\n",
            "def pytest_sessionstart(session):\n    raise RuntimeError('internal error')\n",
            [],
        ),
        (4, "invalid", "def test_ok(): pass\n", "", ["--aca-unknown-option"]),
        (5, "invalid", "value = 1\n", "", []),
    ],
)
def test_real_pytest_exit_codes(
    ctx: ToolContext,
    exit_code: int,
    status: str,
    source: str,
    conftest: str,
    arguments: list[str],
) -> None:
    ctx.workspace.write("test_app.py", source)
    if conftest:
        ctx.workspace.write("conftest.py", conftest)
    result = run(ctx, spec("test_app.py", *arguments))
    assert result.exit_code == exit_code
    assert result.status == status
    assert result.kind is VerificationKind.TESTS
    assert result.agent_initiated is False
    if exit_code in {0, 1}:
        assert result.collected_count == result.executed_count == 1
        assert result.passed_count == int(exit_code == 0)
        assert result.failed_count == int(exit_code == 1)
    if exit_code == 1:
        assert result.failed_tests == ["test_app.py::test_bad"]
    if exit_code in {2, 5}:
        assert result.collected_count == result.executed_count == 0


@pytest.mark.parametrize(
    "source",
    [
        "import pytest\n@pytest.mark.skip(reason='skip')\ndef test_skip(): pass\n",
        "import pytest\n@pytest.mark.xfail(reason='expected')\ndef test_x(): assert False\n",
        "import pytest\npytest.skip('module skip', allow_module_level=True)\n",
    ],
)
def test_real_skipped_or_xfailed_tests_cannot_pass(ctx: ToolContext, source: str) -> None:
    ctx.workspace.write("test_app.py", source)
    result = run(ctx, spec("test_app.py"))
    assert result.status == "invalid"
    assert result.executed_count == result.passed_count == 0


def test_real_collect_only_exit_zero_is_invalid(ctx: ToolContext) -> None:
    ctx.workspace.write("test_app.py", "def test_ok(): assert True\n")
    result = run(ctx, spec("--collect-only", "test_app.py"))
    assert result.exit_code == 0
    assert result.status == "invalid"
    assert result.executed_count == 0


def test_real_mixed_counts_and_class_node_ids(ctx: ToolContext) -> None:
    ctx.workspace.write(
        "tests/test_app.py",
        """
import pytest

class TestApp:
    def test_ok(self):
        assert True

    def test_bad(self):
        assert False

    @pytest.mark.skip(reason="skip")
    def test_skip(self):
        pass
""",
    )
    result = run(ctx, spec("tests/test_app.py"))
    assert (result.collected_count, result.executed_count) == (3, 2)
    assert (result.passed_count, result.failed_count, result.skipped_count) == (1, 1, 1)
    assert result.failed_tests == ["tests/test_app.py::TestApp::test_bad"]


def test_real_call_and_teardown_failure_count_once(ctx: ToolContext) -> None:
    ctx.workspace.write(
        "test_app.py",
        """
import pytest

@pytest.fixture
def resource():
    yield
    raise RuntimeError("teardown failed")

def test_bad(resource):
    assert False
""",
    )
    result = run(ctx, spec("test_app.py"))
    assert result.status == "failed"
    assert result.collected_count == result.executed_count == result.failed_count == 1
    assert result.failed_tests == ["test_app.py::test_bad"]


def test_report_is_external_cleaned_and_does_not_change_watcher(ctx: ToolContext) -> None:
    ctx.workspace.write("test_app.py", "def test_ok(): assert True\n")
    watcher = WorkspaceWatcher(
        ctx.workspace.root, record_path=ctx.settings.trace_dir / "scan.jsonl"
    )
    original = spec("test_app.py")
    before = original.model_dump()
    result = run_check(
        original,
        ctx,
        workspace_version=watcher.workspace_version,
        files_digest=watcher.workspace_digest,
    )
    report = Path(
        next(arg.split("=", 1)[1] for arg in result.command if arg.startswith("--junitxml="))
    )
    assert not report.is_relative_to(ctx.workspace.root)
    assert not report.exists()
    assert not report.parent.exists()
    assert "no:cacheprovider" in result.command
    assert watcher.scan(full=True).workspace_version == 0
    assert result.files_digest == watcher.workspace_digest
    assert result.workspace_version == 0
    assert len(result.output_digest) == 64
    assert result.produced_at > 0
    assert result.sandbox == "local"
    assert original.model_dump() == before
    assert result.covered_files == []
    assert result.coverage_evidence == "none"


def test_pytest_flags_precede_end_of_options(ctx: ToolContext) -> None:
    ctx.workspace.write("test_app.py", "def test_ok(): pass\n")
    result = run(ctx, spec("--", "test_app.py"))
    assert result.status == "passed"
    assert result.command.index("--") > result.command.index("no:cacheprovider")


@pytest.mark.parametrize("option", ["--junitxml=report.xml", "--junit-xml=report.xml"])
def test_template_cannot_redirect_harness_report(ctx: ToolContext, option: str) -> None:
    with pytest.raises(ToolError, match="harness owns"):
        run(ctx, spec(option))
    assert not (ctx.workspace.root / "report.xml").exists()


def test_temp_directory_inside_workspace_is_rejected(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verification.tempfile, "tempdir", str(ctx.workspace.root))
    with pytest.raises(ToolError, match="outside the workspace"):
        run(ctx, spec())


@pytest.mark.parametrize(
    "report_text",
    [
        None,
        "not xml",
        "<output>100 passed</output>",
        "<testsuite><testcase/></testsuite>",
        "<testsuite/>",
    ],
)
def test_fake_missing_malformed_or_empty_report_cannot_pass(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    report_text: str | None,
) -> None:
    def fake_execute(argv: list[str], _ctx: ToolContext, _timeout: float) -> ExecutionResult:
        if report_text is not None:
            report = Path(
                next(arg.split("=", 1)[1] for arg in argv if arg.startswith("--junitxml="))
            )
            report.write_text(report_text, encoding="utf-8")
        return ExecutionResult(exit_code=0, stdout="100 tests passed", stderr="")

    monkeypatch.setattr(check_runner, "_execute_result", fake_execute)
    result = run(ctx, spec())
    assert result.status == "invalid"
    assert result.executed_count == 0


def test_real_structured_execution_retains_full_streams_and_nonzero(ctx: ToolContext) -> None:
    result = shell._execute_result(
        [
            sys.executable,
            "-c",
            "import sys; print('x' * 13000); print('problem', file=sys.stderr); sys.exit(2)",
        ],
        ctx,
        20,
    )
    assert result.exit_code == 2
    assert result.stdout.strip() == "x" * 13000
    assert result.stderr.strip() == "problem"
    assert result.timed_out is False
    assert result.backend == "local"
    assert result.duration_ms >= 0


def test_real_timeout_retains_partial_output_and_reaps_process(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_popen = subprocess.Popen
    processes: list[subprocess.Popen[str]] = []

    def record_process(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(shell.subprocess, "Popen", record_process)
    result = shell._execute_result(
        [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(5)"],
        ctx,
        0.5,
    )
    assert result.timed_out is True
    assert result.exit_code is not None and result.exit_code != 0
    assert "started" in result.stdout
    assert result.exit_code == processes[0].returncode
    assert processes[0].poll() is not None


def test_fake_timeout_never_becomes_passed(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_execute(_argv: list[str], _ctx: ToolContext, _timeout: float) -> ExecutionResult:
        return ExecutionResult(exit_code=-9, stdout="", stderr="", timed_out=True)

    monkeypatch.setattr(check_runner, "_execute_result", fake_execute)
    result = run(ctx, spec())
    assert result.status == "failed"
    assert result.exit_code == -9


def test_missing_executable_preserves_none_exit_code(ctx: ToolContext) -> None:
    command = [str(ctx.workspace.root / "missing-executable")]
    execution = shell._execute_result(command, ctx, 10)
    assert execution.exit_code is None
    assert execution.blocked_reason
    check = spec()
    check.command_template = command
    with pytest.raises(ToolError):
        run(ctx, check)


def test_trusted_nonpytest_template_executes_as_command(ctx: ToolContext) -> None:
    check = spec()
    check.tool = "run_command"
    check.command_template = [sys.executable, "-c", "assert 2 + 2 == 4"]
    result = run(ctx, check)
    assert result.status == "passed"
    assert result.kind is VerificationKind.COMMAND
    assert result.executed_count == 1
    assert result.agent_initiated is False


def test_agent_commands_are_exploration_not_harness_evidence(ctx: ToolContext) -> None:
    result = registry.invoke(
        ToolCall(
            name="run_python",
            arguments={"code": "print('100 tests passed')"},
        ),
        ctx,
    )
    assert result.ok
    assert isinstance(result.content, str)
    assert "100 tests passed" in result.content
    assert not isinstance(result, VerificationResult)
    assert "evidence" not in ctx.scratch
    assert "run_check" not in registry


def test_pytest_metacharacters_are_not_run_by_a_shell(ctx: ToolContext) -> None:
    ctx.workspace.write("test_app.py", "def test_bad(): assert False\n")
    result = run(ctx, spec("test_app.py", "||", "true"))
    assert result.status == "invalid"
    assert result.exit_code == 4


def test_template_uses_actual_pytest_parser_regardless_of_tool_label(ctx: ToolContext) -> None:
    ctx.workspace.write("test_app.py", "def test_bad(): assert False\n")
    check = spec("test_app.py")
    check.tool = "run_command"
    result = run(ctx, check)
    assert result.status == "failed"
    assert result.kind is VerificationKind.TESTS
    assert result.agent_initiated is False
