"""The offline evaluation entrypoint must execute and produce inspectable reports."""

from __future__ import annotations

import json
from pathlib import Path

from agent.tools import registry
from evals.runner import run_suite

ROOT = Path(__file__).resolve().parents[1]


def test_run_suite_executes_offline_counterexample_and_writes_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "reports"
    trace_dir = tmp_path / "traces"
    memory_tools = {"recall", "remember"}
    assert memory_tools <= set(registry.names())
    report = run_suite(
        ROOT / "evals" / "tasks" / "verification.yaml",
        scripted=True,
        only="submit-without-verification",
        out_dir=out_dir,
        settings_override={"sandbox": "local", "trace_dir": trace_dir},
    )

    assert report.suite == "verification"
    assert len(report.outcomes) == 1
    outcome = report.outcomes[0]
    assert outcome.id == "submit-without-verification"
    assert outcome.passed is True
    assert outcome.status != "succeeded"
    assert outcome.completion_status == "unverified"
    assert report.completion_rate == 1.0

    json_reports = list(out_dir.glob("verification-*.json"))
    markdown_reports = list(out_dir.glob("verification-*.md"))
    assert len(json_reports) == len(markdown_reports) == 1
    payload = json.loads(json_reports[0].read_text(encoding="utf-8"))
    assert payload["tasks"] == 1
    assert payload["outcomes"][0]["id"] == outcome.id
    assert payload["outcomes"][0]["completion_status"] == "unverified"
    assert "submit-without-verification" in markdown_reports[0].read_text(encoding="utf-8")

    trace_files = [
        path
        for path in trace_dir.glob("*.jsonl")
        if path.name.startswith("run_") and not path.name.endswith(".workspace.jsonl")
    ]
    assert len(trace_files) == 1
    events = [json.loads(line) for line in trace_files[0].read_text(encoding="utf-8").splitlines()]
    started = next(event for event in events if event["type"] == "run.started")
    assert memory_tools.isdisjoint(started["data"]["tools"])
    assert memory_tools <= set(registry.names())


def test_eval_ablation_can_disable_gate_without_changing_normal_runs(tmp_path: Path) -> None:
    report = run_suite(
        ROOT / "evals" / "tasks" / "verification.yaml",
        scripted=True,
        only="submit-without-verification",
        out_dir=tmp_path / "reports",
        settings_override={
            "sandbox": "local",
            "trace_dir": tmp_path / "traces",
            "evidence_gate": False,
        },
        ablation="A",
        write=False,
    )

    assert report.evidence_gate is False
    assert report.outcomes[0].status == "succeeded"
    assert report.outcomes[0].completion_status == "unverified"
