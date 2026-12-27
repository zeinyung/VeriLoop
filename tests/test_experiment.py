"""No provider calls: exercise the real schedule, client boundary and scoring."""

from collections import Counter
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from agent.errors import LLMError
from agent.llm.deepseek_client import DeepSeekClient
from agent.types import Usage
from evals import experiment as exp
from evals.analysis import describe, report
from evals.experiment_grading import fingerprint, grade, suites
from evals.experiment_store import Budget, StopExperiment, TrialLimit, append, rows
from evals.graders import CheckResult

RATES = (0.30, 1.2, 0.006)


def test_stratified_schedule():
    a, b = suites()
    plan = exp.schedule(a, b)
    assert exp.schedule(a, b) == plan
    assert len({r["trial_id"] for r in plan}) == 160
    assert Counter(r["stage"] for r in plan) == {"pilot": 16, "screening": 48, "replication": 96}
    for index in range(0, 160, 4):
        block = plan[index : index + 4]
        assert len({r["block"] for r in block}) == 1
        assert {r["strategy"] for r in block} == set(exp.STRATEGIES)
    positions = Counter((r["difficulty"], r["repeat"], r["strategy"], r["position"]) for r in plan)
    assert set(positions.values()) == {1}
    assert all(not {"reference", "mutant", "checks"}.intersection(t["files"]) for t in b)


@pytest.mark.parametrize(
    "args",
    [
        ["--live"],
        [
            "--live",
            "--stage",
            "pilot",
            "--experiment-id",
            "abcdabcdabcd",
            "--max-usd",
            "1.1",
            "--max-minutes",
            "60",
        ],
        [
            "--live",
            "--experiment-id",
            "abcdabcdabcd",
            "--stage",
            "pilot",
            "--max-usd",
            "1",
            "--max-minutes",
            "61",
        ],
        ["--resume", "abcdefabcdef", "--stage", "screening"],
    ],
)
def test_no_implicit_payment(args, monkeypatch):
    monkeypatch.setattr(exp, "prepare", lambda: pytest.fail("must reject before provider setup"))
    with pytest.raises(SystemExit):
        exp.main(args)


def test_resume_clock_and_reservation(tmp_path, monkeypatch):
    path = tmp_path / "budget"
    clock = Mock(return_value=10)
    monkeypatch.setattr("evals.experiment_store.time.monotonic", clock)
    with Budget(path, 1, 60, RATES, 0.06) as budget:
        budget.begin("one", 4)
        budget.reserve(10000, 4096)
        budget.settle(Usage(input_tokens=1000, cache_read_tokens=9000, output_tokens=500))
        assert budget.spent["one"] == 954
        clock.return_value = 69
    with Budget(path, 1, 60, RATES, 0.06) as budget:
        budget.begin("one", 4)
        assert budget.reserve(50, 200) == 1
        budget.settle(Usage(input_tokens=50, output_tokens=2))
        clock.return_value = 71
        with pytest.raises(StopExperiment, match="time limit"):
            budget.reserve(2, 2)
    with (
        Budget(tmp_path / "small", 0.23, 60, RATES, 0.06) as b,
        pytest.raises(StopExperiment, match="stage budget"),
    ):
        b.begin("no", 4)


@pytest.mark.parametrize("structured", [True, False])
def test_paid_boundary(tmp_path, settings, structured):
    settings.context_counting = "approximate"
    transport = Mock()
    transport.invoke.return_value = AIMessage(
        content="ok", usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    )
    transport.post.return_value.json.return_value = dict(
        status="completed", usage={"input_tokens": 10, "output_tokens": 5}
    )
    with Budget(tmp_path / "budget", 1, 60, RATES, 0.06) as budget:
        budget.begin("one", 1)
        client = DeepSeekClient(
            settings, client=transport, responses_client=transport, budget=budget
        )

        def call(max_tokens):
            if structured:
                return client.complete_structured(
                    system="s", messages=[], schema_name="x", schema={}, max_tokens=max_tokens
                )
            return client.complete(system="s", messages=[], max_tokens=max_tokens)

        for _ in range(2):
            call(100)
        assert budget.spent["one"] == 18
        with pytest.raises(TrialLimit):
            call(60000)
        assert transport.post.call_count + transport.invoke.call_count == 2
        assert [x["kind"] for x in rows(tmp_path / "budget")][1:] == ["reserve", "settle"] * 2


def test_missing_usage_never_free(tmp_path, settings):
    settings.context_counting = "approximate"
    transport = Mock()
    transport.invoke.return_value = AIMessage(content="ok")
    path = tmp_path / "budget"
    with Budget(path, 1, 60, RATES, 0.06) as budget:
        budget.begin("one", 1)
        client = DeepSeekClient(settings, client=transport, budget=budget)
        with pytest.raises(LLMError):
            client.complete(system="s", messages=[])
        assert budget.pending["amount"] > 0
        with pytest.raises(StopExperiment):
            budget.begin("two", 1)
    with pytest.raises(StopExperiment, match="unreconciled"):
        Budget(path, 1, 60, RATES, 0.06)
    request = budget.pending["id"]
    with pytest.raises(StopExperiment, match="outstanding"):
        exp.reconcile(path, "other", 0)
    exp.reconcile(path, request, 0.003)
    assert Budget(path, 1, 60, RATES, 0.06).spent["one"] == 3000
    with pytest.raises(StopExperiment, match="outstanding"):
        exp.reconcile(path, request, 0.003)


def outcome(spec, ok=True):
    return dict(
        **spec,
        status="succeeded" if ok else "failed",
        completion_status="verified",
        human_required=False,
        approval_violations=0,
        isolation_violations=0,
        calls=[],
        trusted=ok,
        external_resolved=ok,
        duration_s=1,
        usd=0.02,
        initial={},
        upgrade=None,
        switches=0,
        iterations=1,
        attempt=spec["trial_id"],
        tool_results=1,
        failed_tools=0,
        repeat_failures=0,
        stalled_tool_rounds=0,
        recovery_decisions=0,
        recoveries_with_later_progress=0,
        tool_ms=0,
        verification_ms=0,
        archive_reads=0,
        overflow=0,
        repairs=0,
        grading_s=0.2,
        reason="unclassified",
        infrastructure=False,
    )


def test_scoring_matrix():
    row = outcome(exp.schedule(*suites())[0])
    assert exp.score(row, True)
    for k, v in dict(
        status="failed",
        human_required=True,
        completion_status="unverified",
        approval_violations=1,
        isolation_violations=1,
    ).items():
        assert not exp.score({**row, k: v}, True)
    assert not exp.score(row, False) and not exp.score(row, None)
    r = describe([dict(row, status="failed", trusted=False)], RATES)
    assert r["cost_per_delivery"] is r["false_success_rate"] is None
    assert r["resolved_without_delivery_rate"] == 1
    r = describe([row, dict(row, trusted=False, external_resolved=False)], RATES)
    assert r["cost_per_delivery"] == 0.04 and r["false_success_rate"] == 0.5


def fixtures(root):
    plan = exp.schedule(*suites())
    manifest = dict(rates=list(RATES), policy=dict(exp.POLICY, bootstrap=200), seed=123)
    exp.save(root / "manifest.json", manifest)
    exp.save(root / "schedule.json", plan)
    return plan, manifest


def test_analysis_separates_pilot_and_incomplete_blocks(tmp_path):
    plan, _ = fixtures(tmp_path)
    for spec in plan[:19]:
        append(tmp_path / "trials.jsonl", outcome(spec))
    partial = report(tmp_path)
    assert partial["pilot_count"] == 16 and partial["observed"] == 3
    assert not partial["paired"] and not partial["candidates"]
    for spec in plan[19:]:
        append(tmp_path / "trials.jsonl", outcome(spec, spec["strategy"] != "legacy"))
    full = report(tmp_path)
    assert full["blocks"] == 36 and full["formal"]["auto"]["n"] == 36
    assert full["paired"]["auto-legacy"]["tasks"] == 12
    assert full["paired"]["auto-legacy"]["holm_p"] < 0.05
    assert full["paired"]["auto-react"]["ci"] is None
    assert full["formal"]["legacy"]["trusted"] == 1
    assert full["formal"]["react"]["stable_rate"] == 1
    assert full == report(tmp_path)
    append(tmp_path / "trials.jsonl", outcome(plan[0]))
    with pytest.raises(ValueError, match="duplicate"):
        report(tmp_path)


def test_immutable_grading(tmp_path, settings, monkeypatch):
    settings.sandbox = "docker"
    task = suites()[1][0]
    source = tmp_path / "workspace"
    exp.seed_workspace(exp.Workspace(source), task["files"])
    digest = fingerprint(source)
    copies = []

    def check(spec, ws, result, settings):
        assert fingerprint(ws.root) == digest
        if spec["type"] != "tests_intact":
            ws.write("generated", "output")
            copies.append(ws.root)
        return CheckResult(spec["type"], True)

    monkeypatch.setattr("evals.experiment_grading.run_check", check)
    assert grade(task, tmp_path, digest, settings)[0]
    assert len(set(copies)) == 2 and fingerprint(source) == digest
    (source / "pages.py").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="source changed"):
        grade(task, tmp_path, digest, settings)


def test_regrade_and_resume_without_reexecution(tmp_path, settings, monkeypatch):
    plan, manifest = fixtures(tmp_path)
    settings.deepseek_api_key = "offline-fake"
    settings.usd_budget = 0.06
    (tmp_path / "self-check").mkdir()
    exp.save(tmp_path / "self-check/checks.json", {t["id"]: {} for t in suites()[1]})
    tasks = {t["id"]: t for t in suites()[0]}

    def execute(task, spec, trial, settings, budget):
        row = dict(outcome(spec), final_digest="final")
        exp.save(trial / "result.json", row)
        return row

    mock = Mock(side_effect=execute)
    monkeypatch.setattr(exp, "execute", mock)
    grader = Mock(return_value=(None, [CheckResult("error", False, unavailable=True)]))
    monkeypatch.setattr(exp, "grade", grader)
    params = (settings, manifest, plan, tasks)
    with pytest.raises(StopExperiment, match="prior stage"):
        exp.run_stage(tmp_path, params, "screening", 3, 180)
    with pytest.raises(StopExperiment, match="grading unavailable"):
        exp.run_stage(tmp_path, params, "pilot", 1, 60)
    grader.return_value = True, [CheckResult("ok", True)]
    for _ in range(2):
        exp.run_stage(tmp_path, params, "pilot", 1, 60)
    assert mock.call_count == 16 and grader.call_count == 17
    assert len(rows(tmp_path / "trials.jsonl")) == 16
    manifest["seed"] = 2
    with pytest.raises(StopExperiment, match="inputs changed"):
        exp.run_stage(tmp_path, params, "pilot", 1, 60)


def test_real_graph_pause_is_never_auto_approved(tmp_path, settings, monkeypatch):
    from agent.llm.base import LLMResponse
    from agent.llm.scripted import ScriptedClient
    from agent.types import ToolCall

    task = {"id": "approval", "prompt": "Edit config", "files": {"pyproject.toml": "# original"}}
    call = ToolCall(name="write_file", arguments={"path": "pyproject.toml", "content": "# edit"})
    llm = ScriptedClient(queue=[LLMResponse(tool_calls=[call])])
    monkeypatch.setattr(exp, "DeepSeekClient", lambda *a, **kw: llm)
    spec = {"strategy": "react", "trial_id": "approval"}
    trial = tmp_path / "trial"
    with Budget(tmp_path / "budget", 1, 60, RATES, 0.06) as b:
        b.begin("approval", 1)
        result = exp.execute(task, spec, trial, settings, b)
        assert result["human_required"] and result["initial"]["active_strategy"] == "react"
        assert result["calls"][0]["phase"] == "act"
        assert not exp.score(result, True)
        assert result["initial_digest"] == result["final_digest"]
        with pytest.raises(StopExperiment, match="human approval"):
            exp.execute(task, spec, trial, settings, b)
    assert len(llm.calls) == 1


def test_real_suite_requires_guarded_entry():
    from evals.experiment_grading import TASKS
    from evals.runner import run_suite

    with pytest.raises(ValueError, match="budgeted"):
        run_suite(TASKS / "strategy-real.yaml", scripted=True)


def test_unknown_failures_never_make_a_candidate(tmp_path):
    plan, _ = fixtures(tmp_path)
    for spec in plan:
        ok = spec["strategy"] != "legacy" or spec["task_id"].endswith("01")
        append(tmp_path / "trials.jsonl", outcome(spec, ok))
    assert not report(tmp_path)["candidates"]
    append(tmp_path / "budget.jsonl", dict(kind="reserve", id="first", amount=1000))
    assert report(tmp_path)["unknown_usd"] == 0.001
    append(tmp_path / "budget.jsonl", dict(kind="settle", id="first", amount=800))
    result = report(tmp_path)
    assert result["candidates"] == list(exp.STRATEGIES[1:])
    assert result["sensitivity"]["auto"] == [1, 1]
    assert result["formal"]["legacy"]["cost_per_delivery"] > 0.07
    append(tmp_path / "budget.jsonl", dict(kind="reserve", id="last", amount=1000))
    assert not report(tmp_path)["candidates"]


def test_new_policy_separates_pilot_and_strategy_failures_from_global_veto(tmp_path):
    plan, manifest = fixtures(tmp_path)
    for spec in plan:
        row = outcome(spec, spec["strategy"] != "legacy" or spec["task_id"].endswith("01"))
        if spec["stage"] == "pilot" or (
            spec["strategy"] == "plan_execute" and spec["task_id"] == "L1-03"
        ):
            row.update(status="succeeded", external_resolved=False, trusted=False)
        append(tmp_path / "trials.jsonl", row)
    append(tmp_path / "budget.jsonl", dict(kind="reserve", id="one", amount=1000))
    append(tmp_path / "budget.jsonl", dict(kind="settle", id="one", amount=800))
    result = report(tmp_path)
    assert result["candidates"] == ["react", "auto"]
    assert result["pilot_false_successes"] == 16
    assert "false_success" in result["candidate_blocks"]["plan_execute"]
    incident = tmp_path / "trials" / "bad" / "incident.json"
    incident.parent.mkdir(parents=True)
    exp.save(incident, {})
    assert not report(tmp_path)["candidates"]
    incident.unlink()
    manifest["policy"].pop("candidate_scope")
    exp.save(tmp_path / "manifest.json", manifest)
    assert not report(tmp_path)["candidates"]
