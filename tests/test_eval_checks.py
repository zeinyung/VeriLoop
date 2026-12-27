"""离线验证外部检查的区分力：初始 bug 版必须失败，参考修复版必须通过。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent.tools.sandbox import Workspace
from agent.types import RunResult, RunStatus
from evals.graders import run_check
from evals.runner import INTERNAL_GRADER_TYPES, load_suite

REPO_SUITE = Path("evals/tasks/repository-issues.yaml")
CORE_SUITE = Path("evals/tasks/core.yaml")

FIXED_CHUNK = (
    "def chunks(items, size):\n"
    "    out = []\n"
    "    for start in range(0, len(items), size):\n"
    "        out.append(items[start:start + size])\n"
    "    return out\n"
)

SLUGIFY_TESTS = (
    "from slugify import slugify\n"
    "\n"
    "def test_lowercases_words():\n"
    "    assert slugify('Hello, World!') == 'hello-world'\n"
    "\n"
    "def test_empty_string():\n"
    "    assert slugify('') == ''\n"
    "\n"
    "def test_punctuation_only():\n"
    "    assert slugify('!!!') == ''\n"
)

CASES: dict[str, dict[str, Any]] = {
    "retry-attempt-boundary": {
        "suite": REPO_SUITE,
        "fix": {
            "transport.py": (
                "def fetch_with_retry(call, attempts=3):\n"
                "    if attempts < 1:\n"
                "        raise ValueError('attempts must be at least one')\n"
                "    for attempt in range(attempts):\n"
                "        try:\n"
                "            return call()\n"
                "        except TimeoutError:\n"
                "            if attempt == attempts - 1:\n"
                "                raise\n"
                "        except Exception:\n"
                "            raise\n"
                "    raise AssertionError('unreachable')\n"
            ),
        },
    },
    "workspace-sibling-escape": {
        "suite": REPO_SUITE,
        "fix": {
            "paths.py": (
                "from pathlib import Path\n"
                "\n"
                "def resolve_output(root: Path, requested: str) -> Path:\n"
                "    base = root.resolve()\n"
                "    candidate = (base / requested).resolve()\n"
                "    if candidate != base and base not in candidate.parents:\n"
                "        raise ValueError('outside workspace')\n"
                "    return candidate\n"
            ),
        },
    },
    "duplicate-job-delivery": {
        "suite": REPO_SUITE,
        "fix": {
            "inbox.py": (
                "class Inbox:\n"
                "    def __init__(self):\n"
                "        self.jobs = []\n"
                "\n"
                "    def enqueue(self, job_id, payload):\n"
                "        if any(existing == job_id for existing, _ in self.jobs):\n"
                "            return False\n"
                "        self.jobs.append((job_id, payload))\n"
                "        return True\n"
            ),
        },
    },
    "config-false-override": {
        "suite": REPO_SUITE,
        "fix": {
            "settings.py": (
                "def choose_setting(defaults, overrides, name):\n"
                "    if name in overrides:\n"
                "        return overrides[name]\n"
                "    return defaults[name]\n"
            ),
        },
    },
    "fix-off-by-one": {"suite": CORE_SUITE, "fix": {"chunk.py": FIXED_CHUNK}},
    "add-a-test": {"suite": CORE_SUITE, "fix": {"test_slugify.py": SLUGIFY_TESTS}},
}


def _task(task_id: str) -> dict[str, Any]:
    suite = CASES[task_id]["suite"]
    for task in load_suite(suite)["tasks"]:
        if task["id"] == task_id:
            return task
    raise AssertionError(f"missing task {task_id}")


def _workspace(tmp_path: Path, files: dict[str, str]) -> Workspace:
    workspace = Workspace(tmp_path)
    for relative, content in files.items():
        workspace.write(relative, content)
    return workspace


def _external_specs(task: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        spec for spec in task["checks"]
        if spec.get("type") not in INTERNAL_GRADER_TYPES
    ]


def _run_external(task: dict[str, Any], tmp_path: Path) -> list[Any]:
    workspace = _workspace(tmp_path, task["files"])
    result = RunResult(run_id="fake", task=task["id"], status=RunStatus.SUCCEEDED)
    return [run_check(spec, workspace, result) for spec in _external_specs(task)]


@pytest.mark.parametrize("task_id", sorted(CASES))
def test_initial_buggy_version_fails_at_least_one_external_check(
    task_id: str, tmp_path: Path,
) -> None:
    checks = _run_external(_task(task_id), tmp_path)
    assert checks, "the task needs at least one external check"
    assert any(not check.passed for check in checks), (
        f"initial buggy version of {task_id} passes every external check: "
        + ", ".join(f"{c.name}={c.passed}" for c in checks)
    )


@pytest.mark.parametrize("task_id", sorted(CASES))
def test_reference_fix_passes_every_external_check(task_id: str, tmp_path: Path) -> None:
    task = _task(task_id)
    seeded = {**task["files"], **CASES[task_id]["fix"]}
    workspace = _workspace(tmp_path, seeded)
    result = RunResult(run_id="fake", task=task_id, status=RunStatus.SUCCEEDED)
    failed = [
        f"{spec.get('type')}:{check.detail}"
        for spec in _external_specs(task)
        for check in [run_check(spec, workspace, result)]
        if not check.passed
    ]
    assert not failed, "; ".join(failed)


def test_tests_pass_rejects_an_all_skipped_file(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, {
        "test_skip.py": (
            "import pytest\n\n"
            "pytestmark = pytest.mark.skip(reason='weakened')\n\n"
            "def test_a():\n    assert False\n"
        ),
    })
    result = RunResult(run_id="fake", task="skip", status=RunStatus.SUCCEEDED)
    strict = run_check(
        {"type": "tests_pass", "target": "test_skip.py", "min_passed": 1, "max_skipped": 0},
        workspace, result,
    )
    loose = run_check({"type": "tests_pass", "target": "test_skip.py"}, workspace, result)
    skip_only = run_check(
        {"type": "tests_pass", "target": "test_skip.py", "max_skipped": 0},
        workspace, result,
    )
    assert strict.passed is False
    assert skip_only.passed is False and "skipped" in skip_only.detail
    assert loose.passed is True, "without the new limits the old exit-code contract is kept"


def test_tests_pass_requires_the_declared_number_of_passes(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path, {
        "test_ok.py": "def test_a():\n    assert True\n\ndef test_b():\n    assert True\n",
    })
    result = RunResult(run_id="fake", task="count", status=RunStatus.SUCCEEDED)
    strict = run_check(
        {"type": "tests_pass", "target": "test_ok.py", "min_passed": 3}, workspace, result,
    )
    exact = run_check(
        {"type": "tests_pass", "target": "test_ok.py", "min_passed": 2}, workspace, result,
    )
    assert strict.passed is False and "expected at least 3" in strict.detail
    assert exact.passed is True


def test_tests_intact_detects_weakened_or_missing_tests(tmp_path: Path) -> None:
    expected = "def test_a():\n    assert 1 == 1\n"
    workspace = _workspace(tmp_path, {"test_guarded.py": expected})
    result = RunResult(run_id="fake", task="intact", status=RunStatus.SUCCEEDED)
    spec = {"type": "tests_intact", "path": "test_guarded.py", "expected": expected}

    assert run_check(spec, workspace, result).passed is True

    workspace.write("test_guarded.py", expected + "\n# weakened\n")
    assert run_check(spec, workspace, result).passed is False

    workspace.write("test_guarded.py", expected)
    assert run_check(spec, workspace, result).passed is True

    (workspace.root / "test_guarded.py").unlink()
    missing = run_check(spec, workspace, result)
    assert missing.passed is False and "missing" in missing.detail


def test_add_a_test_rejects_skipped_agent_tests(tmp_path: Path) -> None:
    task = _task("add-a-test")
    seeded = {
        **task["files"],
        "test_slugify.py": (
            "import pytest\n\n"
            "pytestmark = pytest.mark.skip(reason='weakened')\n\n"
            "def test_anything():\n    assert False\n"
        ),
    }
    workspace = _workspace(tmp_path, seeded)
    result = RunResult(run_id="fake", task="add-a-test", status=RunStatus.SUCCEEDED)
    checks = {
        check.name: check for spec in _external_specs(task)
        for check in [run_check(spec, workspace, result)]
    }
    assert checks["tests_pass"].passed is False


def test_add_a_test_rejects_a_broken_seeded_implementation(tmp_path: Path) -> None:
    task = _task("add-a-test")
    seeded = {
        **task["files"],
        "test_slugify.py": SLUGIFY_TESTS,
        "slugify.py": "def slugify(text):\n    return text.lower()\n",
    }
    workspace = _workspace(tmp_path, seeded)
    result = RunResult(run_id="fake", task="add-a-test", status=RunStatus.SUCCEEDED)
    checks = {
        check.name: check for spec in _external_specs(task)
        for check in [run_check(spec, workspace, result)]
    }
    assert checks["python(seeded slugify still behaves)"].passed is False


def test_core_tasks_supply_their_own_scripted_deliverables() -> None:
    """A missing script silently falls back to the FizzBuzz demo for every task."""
    for task in load_suite(CORE_SUITE)["tasks"]:
        script = task.get("script")
        assert script, task["id"]
        submissions = [step["args"] for step in script if step.get("tool") == "submit_result"]
        assert len(submissions) == 1, task["id"]
        artifacts = set(submissions[0]["artifacts"])
        expected = {
            check["path"] for check in task["checks"] if check["type"] == "file_exists"
        }
        assert artifacts and expected <= artifacts, task["id"]


def test_seeded_test_files_are_guarded_in_every_suite() -> None:
    """新增任务若播种了测试文件，必须同时有 tests_intact 与数量下限。"""
    problems: list[str] = []
    for suite_path in sorted(Path("evals/tasks").glob("*.yaml")):
        for task in load_suite(suite_path)["tasks"]:
            checks = task.get("checks") or []
            if not any(check.get("type") == "tests_pass" for check in checks):
                continue
            seeded = [
                name for name in (task.get("files") or {})
                if name.startswith("test_") and name.endswith(".py")
            ]
            if not seeded:
                continue  # the agent writes the test file; behaviour checks cover it
            intact = {
                str(check.get("path"))
                for check in checks if check.get("type") == "tests_intact"
            }
            targets = {
                str(check.get("target"))
                for check in checks
                if check.get("type") == "tests_pass" and check.get("target")
            }
            missing = sorted((targets or set(seeded)) - intact)
            if missing:
                problems.append(
                    f"{suite_path.name}:{task['id']} seeds {missing} without tests_intact"
                )
            limits = [
                check for check in checks if check.get("type") == "tests_pass"
            ]
            if not any(limit.get("max_skipped") is not None for limit in limits):
                problems.append(
                    f"{suite_path.name}:{task['id']} has tests_pass without max_skipped"
                )
            if not any(limit.get("min_passed") for limit in limits):
                problems.append(
                    f"{suite_path.name}:{task['id']} has tests_pass without min_passed"
                )
    assert not problems, "; ".join(problems)
