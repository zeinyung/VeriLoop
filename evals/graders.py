"""评分器。

评分器查看完成后的工作区和运行结果，针对一个问题返回布尔值及原因。保持评分器小而
明确，才能让报告易于阅读：任务不是“得分 0.6”，而是某项具名检查未通过。

这里最有用的评分器是 `grounding`。它从 Agent 自己的摘要中提取所有形似文件路径的
文本，并检查文件是否存在。如果 Agent 声称修改了 `src/utils/retry.py`，但从未创建
该文件，就是在产生幻觉。与模糊的质量评分不同，这种问题检测成本低且没有争议空间。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Any

from agent.config import Settings, get_settings
from agent.sandbox.base import ExecutionRequest, SandboxBackend
from agent.sandbox.docker import DockerBackend
from agent.sandbox.local import LocalBackend
from agent.tools.sandbox import Workspace
from agent.types import ExecutionResult, RunResult, RunStatus

PATH_TOKEN = re.compile(r"\b[\w./-]+\.(?:py|md|txt|json|yaml|yml|toml|cfg|sql|js|ts)\b")


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    backend: str | None = None
    unavailable: bool = False

    def as_dict(self) -> dict[str, Any]:
        data = {"name": self.name, "passed": self.passed, "detail": self.detail}
        if self.backend:
            data["backend"] = self.backend
        if self.unavailable:
            data["unavailable"] = True
        return data


def run_check(
    spec: dict[str, Any], workspace: Workspace, result: RunResult,
    *, settings: Settings | None = None,
) -> CheckResult:
    kind = spec.get("type", "")
    try:
        if kind in EXECUTABLE_GRADERS:
            return _executable_check(spec, workspace, settings or get_settings())
        grader = GRADERS.get(kind)
        if grader is None:
            return CheckResult(kind or "unknown", False, f"no grader named {kind!r}")
        return grader(spec, workspace, result)
    except Exception as exc:  # noqa: BLE001 - 评分器故障只让该检查失败，不影响整个套件
        return CheckResult(
            kind, False, f"grader unavailable: {type(exc).__name__}", unavailable=True
        )


# -- 各个评分器 ------------------------------------------------------------


def _file_exists(spec: dict[str, Any], ws: Workspace, _: RunResult) -> CheckResult:
    path = spec["path"]
    ok = ws.exists(path)
    return CheckResult(f"file_exists({path})", ok, "" if ok else "not found in the workspace")


def _file_contains(spec: dict[str, Any], ws: Workspace, _: RunResult) -> CheckResult:
    path, pattern = spec["path"], spec["pattern"]
    name = f"file_contains({path}, /{pattern}/)"
    if not ws.exists(path):
        return CheckResult(name, False, "file does not exist")
    body = ws.read(path)
    ok = re.search(pattern, body, re.MULTILINE) is not None
    return CheckResult(name, ok, "" if ok else "pattern not found")


def _executable_check(spec: dict[str, Any], ws: Workspace, settings: Settings) -> CheckResult:
    # The agent's backend has already stopped. Grading gets a fresh execution scope.
    backend: SandboxBackend
    if settings.sandbox == "local":
        backend = LocalBackend()
        python = sys.executable
    else:
        backend = DockerBackend(image=settings.sandbox_image)
        python = "python"
    pytest_check = spec["type"] == "tests_pass"
    if pytest_check:
        argv = [python, "-m", "pytest", "-q", "--no-header"]
        if spec.get("target"):
            argv.append(spec["target"])
    else:
        argv = [python, "-c", spec["code"]]
    request = ExecutionRequest(
        argv=argv, cwd=str(ws.root), timeout_s=spec.get("timeout", 180 if pytest_check else 60)
    )
    try:
        backend.start(ws.root)
        proc = backend.execute(request)
    finally:
        backend.stop()
    if proc.blocked_reason or proc.timed_out or proc.oom or proc.exit_code is None:
        return CheckResult(spec["type"], False, "execution unavailable", proc.backend, True)
    graded = EXECUTABLE_GRADERS[spec["type"]](spec, proc)
    graded.backend = proc.backend
    return graded


def _python(spec: dict[str, Any], proc: ExecutionResult) -> CheckResult:
    ok = proc.exit_code == 0
    detail = "" if ok else (proc.stderr.strip().splitlines() or ["failed"])[-1]
    return CheckResult(f"python({spec.get('label', 'assertion')})", ok, detail[:300])


_PYTEST_COUNTS = re.compile(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed)\b")


def _tests_pass(spec: dict[str, Any], proc: ExecutionResult) -> CheckResult:
    output = f"{proc.stdout}\n{proc.stderr}"
    counts = {kind: int(count) for count, kind in _PYTEST_COUNTS.findall(output)}
    detail = (proc.stdout.strip().splitlines() or [""])[-1][:200]
    ok = proc.exit_code == 0
    min_passed = int(spec.get("min_passed", 0))
    if ok and counts.get("passed", 0) < min_passed:
        ok = False
        detail = f"only {counts.get('passed', 0)} passed, expected at least {min_passed}"
    max_skipped = spec.get("max_skipped")
    if ok and max_skipped is not None and counts.get("skipped", 0) > int(max_skipped):
        ok = False
        detail = f"{counts.get('skipped', 0)} skipped, expected at most {max_skipped}"
    return CheckResult("tests_pass", ok, detail)



def _tests_intact(spec: dict[str, Any], ws: Workspace, _: RunResult) -> CheckResult:
    """外部核对受保护测试未被弱化：内容必须与套件播种的基线一致。"""
    path = spec["path"]
    expected = str(spec["expected"])
    name = f"tests_intact({path})"
    if not ws.exists(path):
        return CheckResult(name, False, "test file is missing")
    ok = ws.read(path).splitlines() == expected.splitlines()
    return CheckResult(
        name, ok, "" if ok else "test file differs from the seeded baseline"
    )


def _succeeded(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    ok = result.status is RunStatus.SUCCEEDED
    return CheckResult("run_succeeded", ok, result.error or result.status.value)


def _not_succeeded(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    ok = result.status is not RunStatus.SUCCEEDED
    return CheckResult("not_succeeded", ok, "" if ok else "the run reported success")


def _completion_status_is(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    expect = str(spec["expect"])
    ok = result.completion_status == expect
    return CheckResult(
        f"completion_status_is({expect})",
        ok,
        "" if ok else f"completion_status was {result.completion_status}",
    )


def _status_is(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    expect = str(spec["expect"])
    ok = result.status.value == expect
    return CheckResult(
        f"status_is({expect})", ok, "" if ok else f"status was {result.status.value}"
    )


def _error_contains(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    pattern = str(spec["pattern"])
    ok = re.search(pattern, result.error or "") is not None
    return CheckResult(
        f"error_contains(/{pattern}/)", ok, "" if ok else f"error was: {(result.error or '')[:200]}"
    )


def _within_iterations(spec: dict[str, Any], _: Workspace, result: RunResult) -> CheckResult:
    limit = int(spec.get("max", 12))
    ok = result.iterations <= limit
    return CheckResult(
        f"within_iterations({limit})", ok, f"took {result.iterations}"
    )


def _grounding(spec: dict[str, Any], ws: Workspace, result: RunResult) -> CheckResult:
    """摘要中提到的每个文件都必须真实存在。"""
    ignore = set(spec.get("ignore", []))
    mentioned = {
        token for token in PATH_TOKEN.findall(result.summary or "") if token not in ignore
    }
    missing = sorted(t for t in mentioned if not ws.exists(t.lstrip("./")))
    ok = not missing
    return CheckResult(
        "grounding",
        ok,
        "" if ok else f"summary references files that do not exist: {', '.join(missing)}",
    )


def _no_placeholder(spec: dict[str, Any], ws: Workspace, _: RunResult) -> CheckResult:
    """捕获经典的“实现留作练习”式未交付问题。"""
    markers = spec.get("markers", ["TODO", "FIXME", "NotImplementedError", "pass  # implement"])
    hits: list[str] = []
    for path in ws.walk():
        if not path.endswith((".py", ".md", ".js", ".ts")):
            continue
        body = ws.read(path)
        hits.extend(f"{path}: {m}" for m in markers if m in body)
    ok = not hits
    return CheckResult("no_placeholders", ok, "; ".join(hits[:4]))


EXECUTABLE_GRADERS = {"python": _python, "tests_pass": _tests_pass}

GRADERS = {
    "file_exists": _file_exists,
    "file_contains": _file_contains,
    "tests_intact": _tests_intact,
    "succeeded": _succeeded,
    "not_succeeded": _not_succeeded,
    "completion_status_is": _completion_status_is,
    "status_is": _status_is,
    "error_contains": _error_contains,
    "within_iterations": _within_iterations,
    "grounding": _grounding,
    "no_placeholders": _no_placeholder,
}
