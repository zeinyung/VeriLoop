"""离线验证外部解决率与 Agent 自身完成状态相互独立。"""

from evals.graders import CheckResult
from evals.runner import Report, TaskOutcome, _external_resolution


def _outcome(name: str, *, passed: bool, external: bool | None, completion: str) -> TaskOutcome:
    return TaskOutcome(
        id=name,
        prompt=name,
        passed=passed,
        checks=[],
        iterations=1,
        duration_s=0,
        usd=0,
        status="succeeded" if passed else "failed",
        summary="",
        workspace="",
        completion_status=completion,
        external_resolved=external,
    )


def test_external_checks_ignore_run_status_and_grounding() -> None:
    specs = [
        {"type": "succeeded"},
        {"type": "tests_pass"},
        {"type": "python"},
        {"type": "grounding"},
    ]
    checks = [
        CheckResult("run_succeeded", False),
        CheckResult("tests_pass", True),
        CheckResult("python(extra)", True),
        CheckResult("grounding", False),
    ]
    assert _external_resolution(specs, checks) is True
    checks[2] = CheckResult("python(extra)", False)
    assert _external_resolution(specs, checks) is False
    assert _external_resolution([{"type": "succeeded"}], checks[:1]) is None
    assert _external_resolution([{"type": "unknown"}], [CheckResult("unknown", False)]) is False


def test_tests_intact_counts_as_an_external_check() -> None:
    """新增的外部 grader 必须计入 external_resolved，而不是被内部集合放行。"""
    specs = [{"type": "tests_intact"}, {"type": "tests_pass"}]
    checks = [CheckResult("tests_intact(test_x.py)", True), CheckResult("tests_pass", True)]
    assert _external_resolution(specs, checks) is True
    checks[0] = CheckResult("tests_intact(test_x.py)", False)
    assert _external_resolution(specs, checks) is False
    assert _external_resolution([{"type": "tests_intact"}], checks[:1]) is False



def test_report_separates_completion_from_external_resolution() -> None:
    report = Report(suite="fake-offline", started_at="2026-10-24T00:00:00Z", model="fake")
    report.outcomes = [
        _outcome("verified", passed=True, external=True, completion="verified"),
        _outcome("fixed-without-evidence", passed=False, external=True, completion="unverified"),
        _outcome("not-fixed", passed=False, external=False, completion="unverified"),
        _outcome("no-external-grader", passed=False, external=None, completion="unverified"),
    ]
    assert report.completion_rate == 0.25
    assert report.external_resolved_rate == 0.6667
    assert report.as_dict()["external_judged"] == 3
    assert report.completion_cells["verified+resolved"] == 1
    assert report.completion_cells["unverified+resolved"] == 1
    assert report.completion_cells["unverified+not_resolved"] == 1
    assert sum(report.completion_cells.values()) == 3


def test_false_success_requires_a_failed_independent_verdict() -> None:
    report = Report(suite="fake", started_at="offline", model="fake")
    report.outcomes = [
        _outcome("read", passed=True, external=True, completion="unverified"),
        _outcome("bad", passed=True, external=False, completion="verified"),
        _outcome("unknown", passed=True, external=None, completion="unverified"),
        _outcome("rejected", passed=False, external=False, completion="unverified"),
    ]
    assert report.false_success_rate == 0.5
    assert report.as_dict()["judged_successes"] == 2
    assert report.as_dict()["false_successes"] == 1
    report.outcomes = report.outcomes[2:]
    assert report.false_success_rate is None
    assert "false success rate: **n/a**" in report.as_markdown()
    assert _external_resolution(
        [{"type": "python"}], [CheckResult("python", False, unavailable=True)]
    ) is None


def test_no_external_grader_is_not_reported_as_zero_success() -> None:
    report = Report(suite="fake-offline", started_at="2026-10-24T00:00:00Z", model="fake")
    report.outcomes.append(
        _outcome("status-only", passed=True, external=None, completion="verified")
    )
    assert report.external_resolved_rate is None
    assert "external resolved rate: **n/a** (0/1 judged)" in report.as_markdown()
