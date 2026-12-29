from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

import evals.knowledge_analysis as ka
from evals.knowledge_analysis import analyze, simultaneous_interval
from evals.knowledge_experiment import freeze, main, offline_check, schedule
from evals.knowledge_observation import consistent_sources
from evals.knowledge_recompute import recompute
from evals.runner import run_suite

FIXTURE = Path(__file__).parents[1] / "evals/tasks/knowledge/offline.yaml"


def test_guarded_suite_and_all_external_stages(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text("suite: knowledge-formal\ntasks: []\n", encoding="utf8")
    with pytest.raises(ValueError, match="EVAL-004"):
        run_suite(suite, scripted=True)
    for stage in ("backend-check", "pilot", "formal"):
        with pytest.raises(SystemExit) as exc:
            main(["--stage", stage, "--live", "--experiment-id", "eval-004-000000000000"])
        assert exc.value.code == 2


def test_offline_real_graph_matrix(tmp_path, monkeypatch):
    import socket

    def blocked(*args, **kwargs):
        pytest.fail("offline self-check attempted network access")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    results = offline_check(tmp_path / "run")
    assert [(r["rag"], r["memory"]) for r in results] == [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]
    for row in results:
        assert row["probes_passed"]
        assert row["scans"]
        assert row["final_digest"] == row["initial_digest"]
        assert row["usage"]["usd"] == 0
        for enabled, kind in ((row["rag"], "rag"), (row["memory"], "memory")):
            observed = [q for q in row["retrieval"] if q["kind"] == kind]
            assert bool(observed) is enabled
            if enabled:
                assert {q["channel"] for q in observed} == {"ground", "tool"}
                assert any(q["status"] == "ok_hit" for q in observed)
            injected_via = {
                "tool" if source["tool_call_id"] else "ground"
                for request in row["requests"]
                if request["state"] == "returned"
                for source in request["sources"]
                if source["kind"] == kind
            }
            assert injected_via == ({"ground", "tool"} if enabled else set())
        assert consistent_sources(row)
        if row["memory"]:
            assert row["memory_reads"] and all(r["body_sha256"] for r in row["memory_reads"])
        assert "remember" not in row["tools"]
    assert len({row["run_id"] for row in results}) == 4


def test_schedule_preserves_pairing_order_and_independence():
    units = [
        {"id": f"{layer}{i}", "stratum": layer, "targets": ["t1", "t2"] if layer != "R" else ["t1"]}
        for layer in ("R", "M", "RM")
        for i in range(8)
    ]
    rows = schedule(units, "formal")
    assert rows == schedule(list(reversed(units)), "formal")
    assert len(rows) == 160
    assert len({r["trial_id"] for r in rows}) == len(rows)
    for unit in units:
        subset = [r for r in rows if r["unit_id"] == unit["id"]]
        first_target = [r["group"] for r in subset if r["target"] == "t1"]
        assert set(first_target) == {"A", "B", "C", "D"}
        assert [r["target"] for r in subset] == ["t1"] * 4 + ["t2"] * (len(subset) - 4)
    for layer in ("R", "M", "RM"):
        groups = [r["group"] for r in rows if r["stratum"] == layer and r["target"] == "t1"]
        assert all(Counter(groups[pos::4]) == dict.fromkeys("ABCD", 2) for pos in range(4))


def test_formal_batches_are_contiguous_and_have_176_slots():
    units = [
        {
            "id": f"{layer}{i}",
            "stratum": layer,
            "targets": ["t1", "t2"] if layer in {"M", "RM"} else ["t1"],
        }
        for layer in ("R", "M", "RM", "N")
        for i in range(16 if layer == "N" else 32)
    ]
    batches = [r["batch"] for r in schedule(units, "formal")]
    assert batches == [batch for batch in range(1, 5) for _ in range(176)]


def test_freeze_rejects_leak_and_refuses_overwrite(tmp_path):
    fixture = yaml.safe_load(FIXTURE.read_text(encoding="utf8"))
    manifest = tmp_path / "input.yaml"
    dest = tmp_path / "frozen"
    leak = json.loads(json.dumps(fixture))
    task = leak["units"][0]["targets"][0]
    task["corpus"].append("test_public.py")
    manifest.write_text(yaml.safe_dump(leak), encoding="utf8")
    with pytest.raises(ValueError, match="corpus"):
        freeze(manifest, dest)
    assert not dest.exists()
    manifest.write_text(yaml.safe_dump(fixture), encoding="utf8")
    frozen = freeze(manifest, dest)
    assert frozen["experiment_id"].startswith("eval-004-")
    assert len(frozen["schedule"]) == 4
    assert len(frozen["source_hashes"]) > 5
    frozen_path = dest / frozen["experiment_id"]
    assert "files" not in json.loads((frozen_path / "manifest.json").read_text(encoding="utf8"))
    with pytest.raises(FileExistsError):
        freeze(manifest, dest)


def outcome(row, *, success=True, external=True):
    return {
        "trial_id": row["trial_id"],
        "attempt": 1,
        "status": "succeeded" if success else "failed",
        "completion_status": "verified" if success else "unverified",
        "final_digest": "a" * 64,
        "trusted_evidence": success,
        "external_resolved": external,
        "human_required": False,
        "safety_events": [],
        "retrieval": [],
        "latency_ms": 10,
        "cost_micro_usd": 0,
    }


def test_scoring_full_tie_missing_and_false_success():
    plan = schedule(
        [
            {"id": f"{layer}{i}", "stratum": layer, "targets": ["t"]}
            for layer in ("R", "M", "RM")
            for i in range(32)
        ],
        "formal",
    )
    all_pass = [outcome(row) for row in plan]
    report = analyze(plan, all_pass)
    assert report["independent_units"] == 96
    assert report["effects"]["rag"]["estimate"] == 0
    assert report["effects"]["rag"]["interval"] == pytest.approx((-0.06228599, 0.06228599))
    assert report["effects"]["interaction"]["interval"][1] > 0.12
    assert report["effects"]["rag"]["decision"] == "no_practical_difference"
    assert report["eligible_groups"] == []

    rows = all_pass[:-1]
    rows[0] = outcome(plan[0], external=False)
    rows[1] = outcome(plan[1], success=False)
    report = analyze(plan, rows)
    assert len(report["missing"]) == 1
    assert sum(r["false_successes"] for r in report["groups"].values()) == 1
    assert sum(r["solved_not_delivered"] for r in report["groups"].values()) == 1
    assert report["eligible_groups"] == []
    assert (
        report["effects"]["rag"]["missing_bounds"][0]
        < report["effects"]["rag"]["missing_bounds"][1]
    )
    assert recompute(plan, rows) == {
        "independent_units": report["independent_units"],
        "groups": {
            k: {
                m: r[m]
                for m in ("trusted", "externally_passed", "false_successes", "solved_not_delivered")
            }
            for k, r in report["groups"].items()
        },
        "effects": {
            k: pytest.approx(r["interval"], abs=1e-8) for k, r in report["effects"].items()
        },
        "missing": report["missing"],
    }
    assert simultaneous_interval([0.0], 1) != (0.0, 0.0)


def test_only_documented_infrastructure_failure_can_be_replaced(tmp_path):
    plan = schedule([{"id": "r", "stratum": "R", "targets": ["t"]}], "pilot")
    original = outcome(plan[0], success=False, external=False)
    replacement = dict(outcome(plan[0]), attempt=2, retry_authorization="approved-retry")
    rejected = analyze(plan, [original, replacement], frozen_dir=tmp_path)
    assert rejected["retry_checks"][0]["valid"] is False
    assert rejected["retry_errors"]
    assert rejected["groups"][plan[0]["group"]]["trusted"] == 0
    unjudged = dict(
        original,
        infrastructure=RETRY_CATEGORY,
        external_resolved=None,
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        failure_tags=["external_unavailable", "unattributed"],
    )
    old_evidence = analyze(plan, [unjudged, replacement], frozen_dir=tmp_path)
    assert old_evidence["retry_checks"][0]["valid"] is False
    assert old_evidence["retry_errors"]
    assert old_evidence["groups"][plan[0]["group"]]["trusted"] == 0
    assert plan[0]["trial_id"] in old_evidence["missing"]
    base_rows = [outcome(plan[0])]
    evidence_root = tmp_path / "retry-evidence"
    rows, journal, _first, _retry = make_documented_retry(base_rows, 0, None, evidence_root)
    report = analyze(plan, rows, frozen_dir=evidence_root)
    assert report["attempts"] == 2
    assert report["retries"] == 1
    assert report["retry_checks"][0]["valid"] is True
    assert set(report["missing"]) == {plan[i]["trial_id"] for i in (1, 2, 3)}
    assert report["groups"][plan[0]["group"]]["trusted"] == 1


def test_main_retry_evidence_is_independently_validated_and_first_failure_retained(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    index = next(i for i, spec in enumerate(plan) if spec["group"] == "B")
    trial_id = plan[index]["trial_id"]
    # A documented synthetic incident + separate authorization source + link.
    retried, retry_journal, first, retry = make_documented_retry(
        rows, index, journal, directory, slug="main-positive"
    )
    good = report(retried, retry_journal)
    assert good["eligible_groups"] == ["B"], good["evidence_errors"]
    assert good["attempts"] == 705 and good["retries"] == 1
    assert good["retry_checks"][0]["valid"] is True
    assert good["evidence_errors"] == []
    assert good["groups"]["B"]["trusted"] == 176
    assert good["groups"]["B"]["cost_micro_usd"] == 1238
    assert good["ledger"]["settled_micro_usd"] == 6518
    assert good["ledger"]["by_attempt"][trial_id] == {"1": 4, "2": 9}
    assert good["effective_attempts"][trial_id] == 2
    assert good["attempt_costs"][trial_id][1]["settled_micro_usd"] == 9

    # Missing evidence / self-certification retains first failure and all costs.
    del_rows = deepcopy(retried)
    del del_rows[index + 1]["retry_evidence_ref"]
    rejected = report(del_rows, retry_journal)
    assert rejected["eligible_groups"] == []
    assert rejected["retry_checks"][0]["valid"] is False
    assert rejected["retry_errors"]
    assert trial_id in rejected["missing"]
    assert rejected["groups"]["B"]["trusted"] == 175
    assert rejected["groups"]["B"]["cost_micro_usd"] == 1238

    # The old summary-only self-certification (no independent originals) cannot be promoted.
    legacy_rows = deepcopy(rows)
    legacy_first = dict(
        rows[index],
        attempt=1,
        run_id="legacy-first",
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        external_checks=[],
        checks=[],
        completions=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
        infrastructure=RETRY_CATEGORY,
        cost_micro_usd=4,
        started_at=100.0,
        finished_at=110.0,
    )
    legacy_rows[index : index + 1] = [
        legacy_first,
        dict(rows[index], attempt=2, retry_authorization="legacy-approval", cost_micro_usd=9),
    ]
    legacy_journal = replace_trial_budget(journal, trial_id, [4, 9])
    legacy = report(legacy_rows, legacy_journal)
    assert legacy["eligible_groups"] == []
    assert legacy["retry_errors"]
    assert trial_id in legacy["missing"]
    assert legacy["groups"]["B"]["trusted"] == 175

    # First-row category change is rejected without rewriting the independent incident.
    category_rows = deepcopy(retried)
    category_rows[index]["infrastructure"] = "task_error_not_whitelisted"
    category = report(category_rows, retry_journal)
    assert category["eligible_groups"] == []
    assert any("first attempt is not an eligible" in e["detail"] for e in category["retry_errors"])

    # Same total (13) but swapped attempt ownership must fail ledger reconciliation.
    split_journal = deepcopy(retry_journal)
    changed = 0
    for entry in split_journal:
        if entry.get("trial") == trial_id and entry.get("kind") in ("reserve", "settle"):
            if entry.get("amount") == 4:
                entry["attempt"] = 2
                changed += 1
            elif entry.get("amount") == 9:
                entry["attempt"] = 1
                changed += 1
    assert changed == 4
    split = report(retried, split_journal)
    assert split["eligible_groups"] == []
    assert split["ledger"]["cleared"] is False
    assert split["ledger"]["settled_micro_usd"] == 6518
    assert any("attempt" in error for error in split["ledger"]["violations"])

    # Expired authorization is rejected by the main path as well.
    auth_path = directory / "retries" / "main-positive-authorization.json"
    auth = json.loads(auth_path.read_text(encoding="utf8"))
    auth["expires_at"] = 190.0
    raw = json.dumps(auth, ensure_ascii=False, sort_keys=True).encode("utf8")
    auth_path.write_bytes(raw)
    auth_ref = f"retries/main-positive-authorization.json#{hashlib.sha256(raw).hexdigest()}"
    link_path = directory / "retries" / "main-positive.json"
    link = json.loads(link_path.read_text(encoding="utf8"))
    link["authorization_ref"] = auth_ref
    raw_link = json.dumps(link, ensure_ascii=False, sort_keys=True).encode("utf8")
    link_path.write_bytes(raw_link)
    expired_rows = deepcopy(retried)
    expired_rows[index + 1]["retry_evidence_ref"] = (
        f"retries/main-positive.json#{hashlib.sha256(raw_link).hexdigest()}"
    )
    expired = report(expired_rows, retry_journal)
    assert expired["eligible_groups"] == []
    assert any("expired" in e["detail"] for e in expired["retry_errors"])

    # Reused authorization/source across two trials is rejected.
    reuse_rows, reuse_journal, _f1, _r1 = make_documented_retry(
        rows,
        index,
        journal,
        directory,
        slug="main-reuse-1",
        authorization_id="shared-main-approval",
        incident_id="incident-main-reuse-1",
        source_record_id="shared-main-source",
    )
    specs_by_trial = {spec["trial_id"]: spec for spec in plan}
    second_index = next(
        i
        for i, row in enumerate(reuse_rows)
        if i > index + 1 and specs_by_trial[row["trial_id"]]["group"] == "B"
    )
    second_first = standard_first(reuse_rows[second_index], "reuse-second-first")
    reuse_rows, reuse_journal, _f2, _r2 = document_retry_pair(
        reuse_rows,
        second_index,
        second_first,
        deepcopy(reuse_rows[second_index]),
        reuse_journal,
        directory,
        slug="main-reuse-2",
        authorization_id="shared-main-approval",
        incident_id="incident-main-reuse-2",
        source_record_id="shared-main-source",
    )
    reuse = report(reuse_rows, reuse_journal)
    assert reuse["eligible_groups"] == []
    assert any("reused" in e["detail"] for e in reuse["retry_errors"])

    # 1->3 gap and complete 1->2->3 are rejected; first failure remains selected.
    skip_rows = deepcopy(retried)
    skip_rows[index + 1]["attempt"] = 3
    skip = report(skip_rows, retry_journal)
    assert skip["eligible_groups"] == []
    assert any("attempt sequence" in e["detail"] for e in skip["retry_errors"])
    assert trial_id in skip["missing"]
    three_rows = deepcopy(retried)
    third = deepcopy(retried[index + 1])
    third["attempt"] = 3
    third["run_id"] = "third-attempt"
    three_rows.append(third)
    three = report(three_rows, retry_journal)
    assert three["eligible_groups"] == []
    assert any("attempt sequence" in e["detail"] for e in three["retry_errors"])


@pytest.mark.parametrize("module", ["evals.knowledge_analysis", "evals.knowledge_recompute"])
def test_fresh_cli_frozen_roundtrip(module, tmp_path, monkeypatch):
    root = tmp_path / "frozen"
    manifest = freeze(FIXTURE, root)
    directory = root / manifest["experiment_id"]
    (directory / "attempts.jsonl").write_text(
        "".join(json.dumps(outcome(spec)) + "\n" for spec in manifest["schedule"]),
        encoding="utf8",
    )
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    command = [sys.executable, "-B", "-m", module]
    for args in (["--help"], ["--output-root", str(root), "--experiment-id", directory.name]):
        result = subprocess.run(command + args, cwd=tmp_path, capture_output=True, timeout=60)
        assert result.returncode == 0, result.stderr.decode(errors="replace")
    report = json.loads(result.stdout)
    assert report["missing"] == []
    assert {g: r["trusted"] for g, r in report["groups"].items()} == dict.fromkeys("ABCD", 1)


@pytest.mark.parametrize(
    ("change", "missing", "solved_not_delivered", "unit_cost"),
    [
        ({"infrastructure": "grading timeout"}, True, 0, 15),
        ({"billing_pending": True}, True, 0, None),
        ({"status": "failed"}, False, 1, 15),
        ({"trusted_evidence": False}, False, 1, 15),
    ],
)
def test_delivery_denominators(change, missing, solved_not_delivered, unit_cost):
    plan = schedule(
        [{"id": layer, "stratum": layer, "targets": ["t"]} for layer in ("R", "M", "RM")],
        "formal",
    )
    rows = [dict(outcome(spec), cost_micro_usd=10) for spec in plan]
    rows[0].update(change)
    group = plan[0]["group"]
    report = analyze(plan, rows)
    for result in (report, recompute(plan, rows)):
        assert result["missing"] == ([rows[0]["trial_id"]] if missing else [])
        assert result["independent_units"] == (2 if missing else 3)
        stats = result["groups"][group]
        assert stats["trusted"] == 2
        assert stats["externally_passed"] == 3
        assert stats["solved_not_delivered"] == solved_not_delivered
    assert sum(layer[group]["trusted"] for layer in report["layer_delivery"].values()) == 2
    assert report["groups"][group]["unit_cost_micro_usd"] == unit_cost


def test_delivery_retry_keeps_both_costs_and_one_delivery(tmp_path):
    plan = schedule([{"id": "r", "stratum": "R", "targets": ["t"]}], "pilot")
    base_rows = [outcome(spec) for spec in plan]
    evidence_root = tmp_path / "retry-evidence"
    rows, _journal, _first, _retry = make_documented_retry(base_rows, 0, None, evidence_root)
    group = plan[0]["group"]
    report = analyze(plan, rows, frozen_dir=evidence_root)
    assert report["groups"][group]["unit_cost_micro_usd"] == 13
    for result in (report, recompute(plan, rows)):
        assert result["missing"] == []
        assert result["groups"][group]["trusted"] == 1


@pytest.mark.parametrize("compute", [analyze, recompute])
def test_stage_and_pair_boundaries(compute):
    pilot = schedule([{"id": "r", "stratum": "R", "targets": ["t"]}], "pilot")
    formal = schedule([{"id": "s", "stratum": "R", "targets": ["t"]}], "formal")
    for plan in (pilot, formal):
        assert compute(plan, [outcome(spec) for spec in plan])["independent_units"] == 1
    with pytest.raises(ValueError, match="stage"):
        compute(pilot + formal, [])
    for invalid in (
        pilot[:-1],
        pilot + [dict(pilot[0], trial_id="duplicate")],
        [dict(pilot[0], unit_id="other"), *pilot[1:]],
        [dict(pilot[0], target="other"), *pilot[1:]],
        [dict(pilot[0], group="X"), *pilot[1:]],
    ):
        with pytest.raises(ValueError):
            compute(invalid, [outcome(spec) for spec in invalid])


def structured_input(stage):
    units = []
    for layer in ("R", "M", "RM", "N"):
        for i in range(4 if stage == "pilot" else (16 if layer == "N" else 32)):
            key = f"{stage}-{layer}-{i}"
            history = []
            if layer in ("M", "RM"):
                history.append(dict(id="fact", description="convention", content=f"rule {key}"))
            targets = []
            for t in range(2 if history else 1):
                name = f"{key}-{t}"
                targets.append(
                    dict(
                        id=f"t{t}",
                        prompt=f"fix {name}",
                        files={"source.py": f"# {name}"},
                        corpus=["source.py"],
                        reference={"source.py": f"fixed = '{name}'"},
                        mutant={"source.py": f"broken = '{name}'"},
                        checks=[
                            {"type": "tests_intact"},
                            {"type": "tests_pass"},
                            {"type": "python", "code": f"assert check('{name}')"},
                        ],
                    )
                )
            units.append(dict(id=key, stratum=layer, history=history, targets=targets))
    return dict(schema="eval-004-v1", stage=stage, units=units)


@pytest.mark.parametrize("location", ["description", "prompt", "file", "history", "target"])
def test_freeze_rejects_unindexed_leaks_and_renamed_units(tmp_path, location):
    data = structured_input("pilot")
    unit = data["units"][4]
    task = unit["targets"][0]
    answer = task["reference"]["source.py"]
    if location == "description":
        unit["history"][0]["description"] = "Hint: " + answer
    elif location == "prompt":
        task["prompt"] += "\n" + task["checks"][-1]["code"]
    elif location == "file":
        task["files"]["notes.txt"] = "hint " + answer
    elif location == "history":
        unit["history"][0].update(id="renamed", content=data["units"][5]["history"][0]["content"])
    else:
        unit["targets"][0] = dict(data["units"][5]["targets"][0], id="renamed")
    path = tmp_path / "input.yaml"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="leak|duplicate"):
        freeze(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_source_identity_drift(tmp_path, monkeypatch):
    from evals import knowledge_experiment

    source = tmp_path / "evals"
    source.mkdir()
    file = source / "sample.py"
    file.write_text("before", encoding="utf8")
    monkeypatch.setattr(knowledge_experiment, "ROOT", tmp_path)
    out = tmp_path / "frozen"
    frozen = freeze(FIXTURE, out)
    file.write_text("after", encoding="utf8")
    with pytest.raises(ValueError, match="source"):
        knowledge_experiment.load_frozen(out / frozen["experiment_id"])


def test_formal_freeze_requires_distinct_pilot(tmp_path):
    pilot, formal = structured_input("pilot"), structured_input("formal")
    path = tmp_path / "input.yaml"
    path.write_text(json.dumps(pilot), encoding="utf8")
    dest = tmp_path / "pilot"
    prior = dest / freeze(path, dest)["experiment_id"]
    path.write_text(json.dumps(formal), encoding="utf8")
    with pytest.raises(ValueError, match="pilot"):
        freeze(path, tmp_path / "missing")
    assert len(freeze(path, tmp_path / "ok", pilot_dir=prior)["schedule"]) == 704
    formal["units"][0]["targets"] = pilot["units"][0]["targets"]
    path.write_text(json.dumps(formal), encoding="utf8")
    with pytest.raises(ValueError, match="duplicate"):
        freeze(path, tmp_path / "duplicate", pilot_dir=prior)


def formal_records():
    units = [
        dict(id=f"{s}{i}", stratum=s, targets=["t1", "t2"] if s in ("M", "RM") else ["t1"])
        for s in ("R", "M", "RM", "N")
        for i in range(16 if s == "N" else 32)
    ]
    plan = schedule(units, "formal")
    rows = [dict(outcome(p), cost_micro_usd=7 if p["group"] == "B" else 10) for p in plan]
    return plan, rows


def test_candidate_flag_alone_is_not_proof():
    plan, rows = formal_records()
    assert not analyze(plan, rows, candidate_ready=True)["eligible_groups"]


def _default_cost_doc(experiment_id):
    return {
        "schema": "eval-004-comprehensive-cost-v2",
        "experiment_id": experiment_id,
        "one_off": [
            {
                "component": "index_build",
                "micro_usd": 0,
                "attribution": "shared",
                "basis": "synthetic_rag_capable_attempt_usage",
                "weights": {"A": 0, "B": 1, "C": 0, "D": 1},
            },
            {
                "component": "history_prep",
                "micro_usd": 0,
                "attribution": "shared",
                "basis": "synthetic_memory_capable_attempt_usage",
                "weights": {"A": 0, "B": 0, "C": 1, "D": 1},
            },
            {
                "component": "service_startup",
                "micro_usd": 0,
                "attribution": "shared",
                "basis": "synthetic_all_attempt_usage",
                "weights": {"A": 1, "B": 1, "C": 1, "D": 1},
            },
        ],
    }


def candidate_setup(tmp_path):
    path = tmp_path / "in.yaml"
    path.write_text(json.dumps(structured_input("pilot")), encoding="utf8")
    prior = tmp_path / "prior"
    pilot = prior / freeze(path, prior)["experiment_id"]
    data = structured_input("formal")
    path.write_text(json.dumps(data), encoding="utf8")
    queries = {
        (u["id"], t["id"]): hashlib.sha256(t["prompt"].encode()).hexdigest()
        for u in data["units"]
        for t in u["targets"]
    }
    dest = tmp_path / "out"
    manifest = freeze(path, dest, pilot_dir=pilot)
    directory = dest / manifest["experiment_id"]
    plan = manifest["schedule"]
    rows = []
    journal = [dict(kind="start", at=100)]
    for i, spec in enumerate(plan):
        trial = spec["trial_id"]
        cost = 7 if spec["group"] == "B" else 10
        row = dict(
            outcome(spec),
            cost_micro_usd=cost,
            resource_cost_micro_usd=1 if spec["group"] == "B" else 2,
            run_id=f"run{i}",
            tools=[],
            experiment_id=directory.name,
            initial_digest="c" * 64,
            workspace_digest="b" * 64,
            annotations=[],
            failure_tags=[],
        )
        row["requests"] = [dict(run_id=row["run_id"], seq=3, state="returned", sources=[])]
        row["memory_reads"] = []
        row["tool_events"] = []
        row["external_checks"] = [
            dict(name=name, passed=True)
            for name in ("tests_intact(test.py)", "tests_pass", "python(hidden)")
        ]
        row["checks"] = [
            dict(
                check_id="required",
                evidence_id="e",
                source="harness",
                status="passed",
                exit_code=0,
                isolation="readonly",
                workspace_version=1,
                files_digest="b" * 64,
            )
        ]
        row["completions"] = [
            dict(
                status="verified",
                allowed=True,
                evidence_ids=["e"],
                workspace_version=1,
                workspace_digest="b" * 64,
            )
        ]
        for kind, tool, backend in (
            ("rag", "search_knowledge", "PgChunkStore"),
            ("memory", "recall", "openviking"),
        ):
            if spec[kind]:
                row["tools"].append(tool)
                query = dict(
                    kind=kind,
                    channel="ground",
                    status="ok_empty",
                    candidates=0,
                    run_id=row["run_id"],
                    backend=backend,
                    sources=[],
                    query_sha256=queries[spec["unit_id"], spec["target"]],
                    seq=len(row["retrieval"]) + 1,
                )
                if kind == "memory":
                    query["scope_sha256"] = f"{i:064x}"
                else:
                    query["workspace_sha256"] = f"{i:064x}"
                row["retrieval"].append(query)
        row["scans"] = [
            {
                "event": "workspace.scan",
                "layer": "full",
                "workspace_version": 1,
                "workspace_digest": row["workspace_digest"],
                "cost": {
                    "files_scanned": 1,
                    "protected_files": 1,
                    "files_hashed": 1,
                    "bytes_hashed": 8,
                    "elapsed_ms": 1.0,
                },
            }
        ]
        rows.append(row)
        journal.extend(
            [dict(kind=k, trial=trial, id=str(i), amount=cost) for k in ("reserve", "settle")]
        )
    journal.append(dict(kind="end", seconds=30))
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(_default_cost_doc(directory.name), ensure_ascii=False, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    return plan, rows, journal, directory, pilot


def test_candidate_requires_reconciled_formal_evidence(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)

    def report(entries, ledger):
        return analyze(
            plan,
            entries,
            candidate_ready=True,
            journal=ledger,
            frozen_dir=directory,
            pilot_dir=pilot,
        )

    verified = report(rows, journal)
    assert verified["eligible_groups"] == ["B"]
    assert verified["pilot_link"] == "verified"
    unverified = analyze(plan, rows, candidate_ready=True, journal=journal, frozen_dir=directory)
    assert unverified["eligible_groups"] == []
    assert unverified["pilot_link"] == "unverified"
    with pytest.raises(ValueError, match="pilot|link"):
        analyze(
            plan,
            rows,
            candidate_ready=True,
            journal=journal,
            frozen_dir=directory,
            pilot_dir=directory,
        )
    link_path = directory / "pilot-link.json"
    original_link = link_path.read_bytes()
    link_path.unlink()
    try:
        with pytest.raises(ValueError, match="missing.*link|pilot link"):
            report(rows, journal)
    finally:
        link_path.write_bytes(original_link)
    hit_rows = deepcopy(rows)
    b = next(i for i, spec in enumerate(plan) if spec["group"] == "B")
    rag = hit_rows[b]
    source = dict(id="source-one", body_sha256="1" * 64)
    rag["retrieval"][0].update(status="ok_hit", candidates=1, sources=[source])
    assert report(hit_rows, journal)["eligible_groups"] == ["B"]  # hit, no injection
    rag["requests"][0]["sources"] = [dict(source, kind="rag", retrieval_seq=1, tool_call_id=None)]
    assert report(hit_rows, journal)["eligible_groups"] == ["B"]
    rag["requests"][0]["sources"][0].update(id="never-retrieved", body_sha256="2" * 64)
    assert not report(hit_rows, journal)["eligible_groups"]
    # The first attempt's contradictory evidence cannot disappear behind a retry.
    first = dict(
        rag,
        attempt=1,
        run_id="discarded",
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_checks=[],
        checks=[],
        completions=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
        infrastructure=RETRY_CATEGORY,
        external_resolved=None,
        cost_micro_usd=4,
        started_at=100.0,
        finished_at=110.0,
        latency_ms=75.0,
        final_digest=hashlib.sha256(b"candidate-first-snapshot").hexdigest(),
        workspace_digest=hashlib.sha256(b"candidate-first-workspace").hexdigest(),
    )
    first["retrieval"] = [dict(q, run_id="discarded") for q in rag["retrieval"]]
    first["requests"] = [dict(q, run_id="discarded") for q in rag["requests"]]
    for query in first["retrieval"]:
        if query.get("kind") == "rag":
            query["workspace_sha256"] = first["workspace_digest"]
    retry_row = deepcopy(rows[b])
    retry_row.update(
        attempt=2,
        retry_authorization="candidate-retry-approval",
        cost_micro_usd=9,
        started_at=200.0,
        finished_at=210.0,
    )
    retry_row["retry_evidence_ref"] = _write_main_retry_bundle(
        directory,
        first,
        retry_row,
        slug="candidate-retry",
        authorization_id="candidate-retry-approval",
        incident_id="candidate-incident",
        source_record_id="candidate-auth-source",
    )
    retried = rows.copy()
    retried[b : b + 1] = [first, retry_row]
    retry_journal = replace_trial_budget(journal, plan[b]["trial_id"], [4, 9])
    assert not report(retried, retry_journal)["eligible_groups"]
    first["requests"][0]["sources"] = []
    assert report(retried, retry_journal)["eligible_groups"] == ["B"]
    assert not report(rows, None)["eligible_groups"]
    assert not report(rows, [])["eligible_groups"]
    assert not report(rows, journal[:-2] + journal[-1:])["eligible_groups"]
    wrong = [*journal[:2], dict(journal[2], amount=1), *journal[3:]]
    result = report(rows, wrong)
    assert not result["eligible_groups"] and not result["ledger"]["cleared"]
    assert result["groups"][plan[0]["group"]]["unit_cost_micro_usd"] is None
    i = next(i for i, p in enumerate(plan) if p["group"] == "B")
    shared = next(
        row["retrieval"][0]["workspace_sha256"]
        for p, row in zip(plan, rows, strict=True)
        if p["group"] == "D"
    )
    for change in (
        dict(retrieval=[]),
        dict(external_checks=[]),
        dict(checks=[]),
        dict(experiment_id="other"),
        dict(tools=[]),
        dict(latency_ms=None),
        dict(requests=[]),
        dict(retrieval=[dict(rows[i]["retrieval"][0], query_sha256="f" * 64)]),
        dict(retrieval=[dict(rows[i]["retrieval"][0], workspace_sha256=shared)]),
        dict(retrieval=[dict(rows[i]["retrieval"][0], status="scope_violation")]),
    ):
        modified = rows.copy()
        modified[i] = dict(rows[i], **change)
        assert not report(modified, journal)["eligible_groups"]
    wrong_stage = [dict(p, stage="pilot") for p in plan]
    assert not analyze(
        wrong_stage, rows, candidate_ready=True, journal=journal, frozen_dir=directory
    )["eligible_groups"]


def add_ground_memory_hit(row):
    row = deepcopy(row)
    fact_id = "mem_" + "1" * 32
    body = "compatibility export uses amber marker"
    rendered = f"[{fact_id}; v1; project] compatibility: {body}"
    body_sha256 = hashlib.sha256(body.encode("utf8")).hexdigest()
    rendered_sha256 = hashlib.sha256(rendered.encode("utf8")).hexdigest()
    query = next(item for item in row["retrieval"] if item["kind"] == "memory")
    query.update(
        status="ok_hit",
        candidates=1,
        sources=[dict(id=fact_id, body_sha256=body_sha256, rendered_sha256=rendered_sha256)],
    )
    read_seq = max(item["seq"] for item in row["retrieval"]) + 1
    row["requests"][0]["seq"] = read_seq + 4
    row["requests"][0]["sources"] = [
        dict(
            kind="memory",
            id=fact_id,
            body_sha256=body_sha256,
            rendered_sha256=rendered_sha256,
            retrieval_seq=query["seq"],
            message_sha256=rendered_sha256,
            message_tokens_estimate=5,
            tool_call_id=None,
        )
    ]
    row["memory_reads"] = [
        dict(
            run_id=row["run_id"],
            seq=read_seq,
            id=fact_id,
            scope_sha256=query["scope_sha256"],
            body_sha256=body_sha256,
            rendered_sha256=rendered_sha256,
        )
    ]
    return row


def memory_enabled_indexes(plan):
    return [
        next(index for index, spec in enumerate(plan) if spec["group"] == group)
        for group in ("C", "D")
    ]


def candidate_report(plan, journal, directory, pilot):
    def report(entries, ledger=None):
        return analyze(
            plan,
            entries,
            candidate_ready=True,
            journal=journal if ledger is None else ledger,
            frozen_dir=directory,
            pilot_dir=pilot,
        )

    return report


@pytest.mark.parametrize(
    "change",
    ["missing", "future", "wrong-scope", "wrong-body", "wrong-rendered", "empty", "stale"],
)
def test_candidate_ground_memory_injection_requires_readback(tmp_path, change):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    assert report(rows)["eligible_groups"] == ["B"]
    indexes = memory_enabled_indexes(plan)
    hit_rows = deepcopy(rows)
    for index in indexes:
        hit_rows[index] = add_ground_memory_hit(hit_rows[index])
    assert report(hit_rows)["eligible_groups"] == ["B"]

    broken = deepcopy(hit_rows)
    index = indexes[0]
    row = broken[index]
    read = row["memory_reads"][0]
    if change == "missing":
        for missing_index in indexes:
            missing = deepcopy(hit_rows)
            missing[missing_index]["memory_reads"] = []
            assert report(missing)["eligible_groups"] == []
        return
    elif change == "future":
        read["seq"] = row["requests"][0]["seq"] + 1
    elif change == "wrong-scope":
        read["scope_sha256"] = "other-scope"
    elif change == "wrong-body":
        read["body_sha256"] = "f" * 64
    elif change == "wrong-rendered":
        read["rendered_sha256"] = "f" * 64
    elif change == "empty":
        read["body_sha256"] = None
        read["rendered_sha256"] = None
    elif change == "stale":
        row["memory_reads"].append(
            dict(read, seq=read["seq"] + 1, body_sha256=None, rendered_sha256=None)
        )
    assert report(broken)["eligible_groups"] == []


def test_candidate_ground_memory_readback_recovers_for_new_request(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    hit_rows = deepcopy(rows)
    for index in memory_enabled_indexes(plan):
        hit_rows[index] = add_ground_memory_hit(hit_rows[index])
    assert report(hit_rows)["eligible_groups"] == ["B"]

    recovered = deepcopy(hit_rows)
    for index in memory_enabled_indexes(plan):
        row = recovered[index]
        read = row["memory_reads"][0]
        row["memory_reads"] = [
            dict(read, seq=read["seq"] + 1, body_sha256=None, rendered_sha256=None),
            dict(read, seq=read["seq"] + 2),
        ]
    assert report(recovered)["eligible_groups"] == ["B"]


def add_tool_events(row, *, tool, ok, start):
    row["tool_events"].extend(
        [
            dict(
                run_id=row["run_id"],
                seq=start,
                tool=tool,
                call_id="hidden-call",
                event="called",
            ),
            dict(
                run_id=row["run_id"],
                seq=start + 1,
                tool=tool,
                call_id="hidden-call",
                event="result",
                ok=ok,
            ),
        ]
    )


@pytest.mark.parametrize(
    ("group", "tool", "ok", "expected_consistent"),
    [
        ("A", "search_knowledge", True, False),
        ("A", "search_knowledge", False, True),
        ("B", "recall", False, True),
        ("C", "search_knowledge", False, True),
        ("D", "recall", False, True),
        ("D", "search_knowledge", False, True),
    ],
)
def test_candidate_checks_actual_tool_events_against_frozen_group(
    tmp_path, group, tool, ok, expected_consistent
):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    assert report(rows)["eligible_groups"] == ["B"]
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == group)
    row = modified[index]
    add_tool_events(row, tool=tool, ok=ok, start=len(row["requests"]) + 4)
    assert consistent_sources(row) is expected_consistent
    expected = ["B"] if group == "D" else []
    assert report(modified)["eligible_groups"] == expected


def test_candidate_rejects_successful_tool_call_without_tool_retrieval(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    assert report(rows)["eligible_groups"] == ["B"]
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    add_tool_events(modified[index], tool="search_knowledge", ok=True, start=4)
    assert report(modified)["eligible_groups"] == []


RETRY_CATEGORY = "provider_transport_unavailable"


def _write_retry_doc(path: Path, doc: dict) -> str:
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return f"{path.parent.name}/{path.name}#{hashlib.sha256(raw).hexdigest()}"


def _write_main_retry_bundle(
    directory: Path,
    first: dict,
    retry: dict,
    *,
    slug: str,
    authorization_id: str,
    incident_id: str,
    source_record_id: str,
    issued_at: float = 120.0,
    expires_at: float = 260.0,
):
    root = directory / "retries"
    occurred = first.get("started_at", 100.0) + 1.0
    incident = {
        "schema": "eval-004-retry-incident-v1",
        "incident_id": incident_id,
        "experiment_id": retry.get("experiment_id"),
        "trial_id": retry["trial_id"],
        "attempt": 1,
        "run_id": first["run_id"],
        "category": RETRY_CATEGORY,
        "failure_class": "infrastructure",
        "occurred_at": occurred,
        "source": {
            "kind": "controlled_synthetic_fault_probe",
            "record_id": f"probe-{slug}",
            "observed_at": occurred + 0.5,
        },
        "facts": {"component": "provider_transport", "detail": "synthetic connection reset"},
    }
    incident_ref = _write_retry_doc(root / f"{slug}-incident.json", incident)
    authorization = {
        "schema": "eval-004-retry-authorization-v1",
        "authorization_id": authorization_id,
        "experiment_id": retry.get("experiment_id"),
        "trial_id": retry["trial_id"],
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": first["run_id"],
        "retry_run_id": retry["run_id"],
        "incident_id": incident_id,
        "incident_ref": incident_ref,
        "decision": "approved",
        "scope": "retry_once",
        "use_limit": 1,
        "issued_at": issued_at,
        "expires_at": expires_at,
        "source": {
            "kind": "controlled_synthetic_authorization",
            "record_id": source_record_id,
            "issued_by": "controlled-offline-reviewer",
        },
    }
    auth_ref = _write_retry_doc(root / f"{slug}-authorization.json", authorization)
    link = {
        "schema": "eval-004-retry-v2",
        "experiment_id": retry.get("experiment_id"),
        "trial_id": retry["trial_id"],
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": first["run_id"],
        "retry_run_id": retry["run_id"],
        "incident_ref": incident_ref,
        "authorization_ref": auth_ref,
    }
    return _write_retry_doc(root / f"{slug}.json", link)


def replace_trial_budget(journal, trial_id, attempt_costs):
    result = []
    replaced = False
    for entry in journal:
        if entry.get("trial") != trial_id:
            result.append(entry)
            continue
        if replaced:
            continue
        replaced = True
        for attempt, amount in enumerate(attempt_costs, 1):
            request_id = f"{trial_id}#attempt-{attempt}"
            result.append(
                {
                    "kind": "reserve",
                    "id": request_id,
                    "trial": trial_id,
                    "attempt": attempt,
                    "amount": amount,
                }
            )
            result.append(
                {
                    "kind": "settle",
                    "id": request_id,
                    "trial": trial_id,
                    "attempt": attempt,
                    "amount": amount,
                }
            )
    return result


def make_documented_retry(
    rows,
    index,
    journal,
    directory,
    *,
    first_cost=4,
    retry_cost=9,
    slug=None,
    authorization_id="retry-approval-main-001",
    incident_id="incident-main-001",
    source_record_id="auth-source-main-001",
):
    row = rows[index]
    old_run = row.get("run_id") or (
        "run-" + hashlib.sha256(str(row.get("trial_id", index)).encode()).hexdigest()[:12]
    )
    experiment_id = row.get("experiment_id") or "eval-004-000000000000"
    first_run = old_run + "-first"
    first = deepcopy(row)
    first["experiment_id"] = experiment_id
    first.update(
        attempt=1,
        run_id=first_run,
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        external_checks=[],
        checks=[],
        completions=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
        infrastructure=RETRY_CATEGORY,
        cost_micro_usd=first_cost,
        started_at=100.0,
        finished_at=110.0,
        latency_ms=75.0,
        final_digest=hashlib.sha256(b"first-failure-snapshot").hexdigest(),
        workspace_digest=hashlib.sha256(b"first-failure-workspace").hexdigest(),
    )
    for name in ("retrieval", "requests", "memory_reads", "tool_events"):
        for record in first.get(name, []):
            record["run_id"] = first_run
    for query in first.get("retrieval", []):
        if query.get("kind") == "rag":
            query["workspace_sha256"] = hashlib.sha256(b"first-failure-workspace").hexdigest()
    retry = deepcopy(row)
    retry["experiment_id"] = experiment_id
    retry["run_id"] = old_run
    retry.update(
        attempt=2,
        retry_authorization=authorization_id,
        cost_micro_usd=retry_cost,
        started_at=200.0,
        finished_at=210.0,
    )
    slug = slug or ("retry-" + hashlib.sha256(row["trial_id"].encode()).hexdigest()[:10])
    ref = _write_main_retry_bundle(
        directory,
        first,
        retry,
        slug=slug,
        authorization_id=authorization_id,
        incident_id=incident_id,
        source_record_id=source_record_id,
    )
    retry["retry_evidence_ref"] = ref
    new_rows = list(rows)
    new_rows[index : index + 1] = [first, retry]
    new_journal = (
        replace_trial_budget(journal, row["trial_id"], [first_cost, retry_cost])
        if journal is not None
        else None
    )
    return new_rows, new_journal, first, retry


def document_retry_pair(
    rows,
    index,
    first,
    retry,
    journal,
    directory,
    *,
    slug,
    authorization_id="retry-approval-main-extra",
    incident_id="incident-main-extra",
    source_record_id="auth-source-main-extra",
    first_cost=4,
    retry_cost=9,
):
    retry = deepcopy(retry)
    retry["attempt"] = 2
    retry["retry_authorization"] = authorization_id
    retry["cost_micro_usd"] = retry_cost
    retry.setdefault("started_at", 200.0)
    retry.setdefault("finished_at", 210.0)
    retry["retry_evidence_ref"] = _write_main_retry_bundle(
        directory,
        first,
        retry,
        slug=slug,
        authorization_id=authorization_id,
        incident_id=incident_id,
        source_record_id=source_record_id,
    )
    new_rows = list(rows)
    new_rows[index : index + 1] = [first, retry]
    new_journal = (
        replace_trial_budget(journal, retry["trial_id"], [first_cost, retry_cost])
        if journal is not None
        else None
    )
    return new_rows, new_journal, first, retry


def standard_first(row, run_id, *, category=RETRY_CATEGORY, cost=4):
    first = deepcopy(row)
    first.update(
        attempt=1,
        run_id=run_id,
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        external_checks=[],
        checks=[],
        completions=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
        infrastructure=category,
        cost_micro_usd=cost,
        started_at=100.0,
        finished_at=110.0,
        latency_ms=75.0,
        final_digest=hashlib.sha256(b"first-failure-snapshot").hexdigest(),
        workspace_digest=hashlib.sha256(b"first-failure-workspace").hexdigest(),
    )
    for name in ("retrieval", "requests", "memory_reads", "tool_events"):
        for record in first.get(name, []):
            record["run_id"] = run_id
    for query in first.get("retrieval", []):
        if query.get("kind") == "rag":
            query["workspace_sha256"] = hashlib.sha256(b"first-failure-workspace").hexdigest()
    return first


def test_candidate_retry_cannot_mask_first_attempt_disabled_tool_call(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    assert report(rows)["eligible_groups"] == ["B"]
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    retried, retry_journal, first, _retry = make_documented_retry(
        rows, index, journal, directory, slug="mask-disabled-tool"
    )
    add_tool_events(first, tool="recall", ok=False, start=4)
    assert consistent_sources(first)
    assert report(retried, retry_journal)["eligible_groups"] == []


def test_candidate_retry_cannot_mask_first_attempt_missing_memory_readback(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    assert report(rows)["eligible_groups"] == ["B"]
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "C")
    first = standard_first(add_ground_memory_hit(rows[index]), "discarded-readback")
    first["memory_reads"] = []
    retried, retry_journal, _first, _retry = document_retry_pair(
        rows, index, first, deepcopy(rows[index]), journal, directory, slug="mask-readback"
    )
    assert report(retried, retry_journal)["eligible_groups"] == []


@pytest.fixture(scope="module")
def candidate_base(tmp_path_factory):
    return candidate_setup(tmp_path_factory.mktemp("r5a-candidate"))


def base_candidate_report(base):
    plan, _rows, journal, directory, pilot = base
    return candidate_report(plan, journal, directory, pilot)


def orphan_memory_read(row, *, seq=30, scope="a" * 64):
    return {
        "run_id": row["run_id"],
        "seq": seq,
        "id": "mem_" + "a" * 32,
        "scope_sha256": scope,
        "body_sha256": "b" * 64,
        "rendered_sha256": "c" * 64,
    }


@pytest.mark.parametrize("group", ["A", "B"])
def test_candidate_rejects_disabled_group_memory_reads(candidate_base, group):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    assert report(rows)["eligible_groups"] == ["B"]
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == group)
    modified[index]["memory_reads"] = [orphan_memory_read(modified[index])]
    assert report(modified)["eligible_groups"] == []
    assert not consistent_sources(modified[index])


@pytest.mark.parametrize("group", ["A", "B"])
def test_candidate_retry_cannot_mask_orphan_memory_read(candidate_base, group):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    assert report(rows)["eligible_groups"] == ["B"]
    index = next(index for index, spec in enumerate(plan) if spec["group"] == group)
    first = standard_first(rows[index], f"discarded-orphan-{group}")
    first["memory_reads"] = [orphan_memory_read(first)]
    retried, retry_journal, _first, _retry = document_retry_pair(
        rows,
        index,
        first,
        deepcopy(rows[index]),
        _journal,
        _directory,
        slug=f"mask-orphan-{group}",
        authorization_id=f"retry-approval-orphan-{group}",
        incident_id=f"incident-orphan-{group}",
        source_record_id=f"auth-source-orphan-{group}",
    )
    assert report(retried, retry_journal)["eligible_groups"] == []


def test_candidate_rejects_orphan_memory_read_in_enabled_group(candidate_base):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "C")
    modified[index]["memory_reads"] = [orphan_memory_read(modified[index])]
    assert report(modified)["eligible_groups"] == []
    assert not consistent_sources(modified[index])


def test_candidate_rejects_unclosed_tool_call(candidate_base):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    row = modified[index]
    row["tool_events"] = [
        dict(
            run_id=row["run_id"],
            seq=30,
            tool="search_knowledge",
            call_id="open-call",
            event="called",
        )
    ]
    result = report(modified)
    assert result["eligible_groups"] == []
    assert not consistent_sources(row)
    assert any(error["field"] == "tool_events" for error in result["evidence_errors"])


@pytest.mark.parametrize("status", ["disabled", "not_attempted", "partial"])
def test_candidate_retry_cannot_mask_non_normal_tool_retrieval(candidate_base, status):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    first = standard_first(rows[index], f"discarded-status-{status}")
    ground = first["retrieval"][0]
    first["tool_events"] = [
        dict(
            run_id=first["run_id"],
            seq=30,
            tool="search_knowledge",
            call_id="call-status",
            event="called",
        ),
        dict(
            run_id=first["run_id"],
            seq=32,
            tool="search_knowledge",
            call_id="call-status",
            event="result",
            ok=True,
        ),
    ]
    first["retrieval"].append(
        {
            "kind": "rag",
            "channel": "tool",
            "call_id": "call-status",
            "status": status,
            "candidates": 0,
            "sources": [],
            "run_id": first["run_id"],
            "backend": "PgChunkStore",
            "workspace_sha256": ground["workspace_sha256"],
            "query_sha256": ground["query_sha256"],
            "seq": 31,
        }
    )
    retried, retry_journal, _first, _retry = document_retry_pair(
        rows,
        index,
        first,
        deepcopy(rows[index]),
        _journal,
        _directory,
        slug=f"mask-status-{status}",
        authorization_id=f"retry-approval-status-{status}",
        incident_id=f"incident-status-{status}",
        source_record_id=f"auth-source-status-{status}",
    )
    assert report(retried, retry_journal)["eligible_groups"] == []


def mark_internal_failure(row, *, external):
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=external,
        checks=[],
        completions=[],
    )


def test_candidate_internal_failure_with_unknown_external_is_missing(candidate_base):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    assert report(rows)["eligible_groups"] == ["B"]
    modified = deepcopy(rows)
    index = next(
        index for index, spec in enumerate(plan) if spec["group"] == "D" and spec["stratum"] == "N"
    )
    row = modified[index]
    mark_internal_failure(row, external=None)
    row.update(
        external_checks=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
    )
    result = report(modified)
    assert row["trial_id"] in result["missing"]
    assert result["eligible_groups"] == []
    assert result["evidence_errors"] == []


def test_candidate_early_failure_empty_checks_and_scans_is_unverified(candidate_base):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "D")
    row = modified[index]
    mark_internal_failure(row, external=None)
    row.update(
        external_checks=[],
        scans=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
    )
    result = report(modified)
    assert row["trial_id"] in result["missing"]
    assert result["eligible_groups"] == []
    assert result["evidence_errors"] == []


def test_candidate_global_false_success_veto_from_other_group(candidate_base):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    assert report(rows)["eligible_groups"] == ["B"]
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "D")
    row = modified[index]
    row["external_resolved"] = False
    for check in row["external_checks"]:
        if check["name"].partition("(")[0] == "tests_pass":
            check["passed"] = False
    row["failure_tags"] = ["false_success", "unattributed"]
    row["annotations"] = []
    result = report(modified)
    assert result["groups"]["D"]["false_successes"] == 1
    assert result["eligible_groups"] == []


@pytest.mark.parametrize("internal_success", [True, False])
def test_candidate_mixed_timeout_keeps_verdict_and_blocks_candidate(
    candidate_base, internal_success
):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "D")
    row = modified[index]
    if not internal_success:
        mark_internal_failure(row, external=False)
    row["external_resolved"] = False
    for check in row["external_checks"]:
        kind = check["name"].partition("(")[0]
        if kind == "tests_pass":
            check["passed"] = False
        if kind == "python":
            check["passed"] = False
            check["unavailable"] = True
    row["failure_tags"] = (
        ["false_success", "unattributed"]
        if internal_success
        else ["external_unavailable", "unattributed"]
    )
    row["annotations"] = []
    result = report(modified)
    assert row["trial_id"] not in result["missing"]
    assert result["eligible_groups"] == []


ARRAY_FIELDS = (
    "scans",
    "checks",
    "completions",
    "external_checks",
    "requests",
    "retrieval",
    "memory_reads",
    "tool_events",
)


@pytest.mark.parametrize("field", ARRAY_FIELDS)
@pytest.mark.parametrize("shape", ["missing", "null", "object", "string", "bad-element"])
def test_candidate_rejects_malformed_evidence_arrays(candidate_base, field, shape):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    row = modified[index]
    if shape == "missing":
        row.pop(field)
    elif shape == "null":
        row[field] = None
    elif shape == "object":
        row[field] = {"bad": True}
    elif shape == "string":
        row[field] = "not-a-list"
    else:
        current = row.get(field)
        row[field] = (current if isinstance(current, list) else []) + ["bad-element"]
    result = report(modified)
    assert result["eligible_groups"] == []
    assert any(
        error["field"] == field and error["trial_id"] == row["trial_id"]
        for error in result["evidence_errors"]
    )


@pytest.mark.parametrize(
    ("field", "legal"),
    [
        ("memory_reads", True),
        ("tool_events", True),
        ("scans", False),
        ("checks", False),
        ("completions", False),
        ("external_checks", False),
        ("requests", False),
        ("retrieval", False),
    ],
)
def test_candidate_empty_evidence_arrays_are_only_legal_when_not_required(
    candidate_base, field, legal
):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    modified[index][field] = []
    result = report(modified)
    field_errors = [error for error in result["evidence_errors"] if error["field"] == field]
    if legal:
        assert result["eligible_groups"] == ["B"]
        assert field_errors == []
    else:
        assert result["eligible_groups"] == []
        assert field_errors


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ("requests-empty", "requests"),
        ("returned-error", "requests"),
        ("retrieval-empty", "retrieval"),
        ("retrieval-wrong-kind", "retrieval"),
        ("open-tool-call", "tool_events"),
    ],
)
def test_candidate_success_requires_complete_intervention(candidate_base, change, field):
    plan, rows, _journal, _directory, _pilot = candidate_base
    report = base_candidate_report(candidate_base)
    modified = deepcopy(rows)
    index = next(index for index, spec in enumerate(plan) if spec["group"] == "B")
    row = modified[index]
    if change == "requests-empty":
        row["requests"] = []
    elif change == "returned-error":
        row["requests"][0]["state"] = "error"
    elif change == "retrieval-empty":
        row["retrieval"] = []
    elif change == "retrieval-wrong-kind":
        row["retrieval"][0]["kind"] = "memory"
    else:
        row["tool_events"] = [
            dict(
                run_id=row["run_id"],
                seq=30,
                tool="search_knowledge",
                call_id="open-call",
                event="called",
            )
        ]
    result = report(modified)
    assert result["eligible_groups"] == []
    assert any(error["field"] == field for error in result["evidence_errors"])


def test_r5d_main_comprehensive_cost_attribution_amortization_and_unknown(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    report = candidate_report(plan, journal, directory, pilot)
    base = report(rows)
    assert base["eligible_groups"] == ["B"]
    cc = base["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["comprehensive_total_micro_usd"] == 7744
    assert cc["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1408,
        "C": 2112,
        "D": 2112,
    }
    assert sum(cc["by_group_total_micro_usd"].values()) == 7744
    assert base["groups"]["B"]["comprehensive_unit_cost_micro_usd"] == pytest.approx(8.0)
    assert base["groups"]["A"]["comprehensive_unit_cost_micro_usd"] == pytest.approx(12.0)
    assert base["groups"]["B"]["unit_cost_micro_usd"] == pytest.approx(1232 / 176)
    assert cc["amortization"]["1"]["by_group_total_micro_usd"]["A"] == pytest.approx(2112)
    assert cc["amortization"]["10"]["by_group_total_micro_usd"]["B"] == pytest.approx(1408)

    doc = _default_cost_doc(directory.name)
    doc["one_off"][0].update(
        micro_usd=40,
        weights={"A": 0, "B": 1, "C": 0, "D": 2},
    )
    doc["one_off"][1]["micro_usd"] = 20
    doc["one_off"][2]["micro_usd"] = 40
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    one_off = report(rows)
    cc = one_off["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["comprehensive_total_micro_usd"] == 7844
    assert cc["by_group_total_micro_usd"] == {
        "A": 2122,
        "B": 1431,
        "C": 2132,
        "D": 2159,
    }
    assert sum(cc["by_group_total_micro_usd"].values()) == 7844
    index = cc["one_off_components"]["index_build"]
    assert index["rounding_residual_micro_usd"] == 1
    assert index["residual_assigned_to"] == ["D"]
    assert index["allocated_by_group"] == {"A": 0, "B": 13, "C": 0, "D": 27}
    assert cc["independent_deployment"]["by_group_total_micro_usd"]["A"] == 2212
    assert one_off["eligible_groups"] == ["B"]
    # The 1/10/100 views are reported but do not replace official candidate selection.
    assert cc["amortization"]["100"]["by_group_total_micro_usd"]["A"] == pytest.approx(2112 + 0.1)

    # Legacy unallocated summary and missing price/attribution stay unknown, no candidate.
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(
            {
                "schema": "eval-004-comprehensive-cost-v1",
                "experiment_id": directory.name,
                "one_off_micro_usd": 100,
            }
        ),
        encoding="utf8",
    )
    legacy = report(rows)
    assert legacy["eligible_groups"] == []
    assert legacy["comprehensive_cost"]["known"] is False
    assert legacy["comprehensive_cost"]["by_group_total_micro_usd"] is None
    assert legacy["comprehensive_cost"]["legacy_unallocated_one_off_micro_usd"] == 100
    assert legacy["evidence_errors"] == []

    doc = _default_cost_doc(directory.name)
    doc["one_off"][0]["micro_usd"] = None
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    unknown_price = report(rows)
    assert unknown_price["eligible_groups"] == []
    assert unknown_price["comprehensive_cost"]["known"] is False
    assert unknown_price["evidence_errors"] == []


def _run_analysis_cli(directory):
    command = [
        sys.executable,
        "-B",
        "-m",
        "evals.knowledge_analysis",
        "--experiment-id",
        directory.name,
        "--output-root",
        str(directory.parent),
    ]
    completed = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        timeout=120,
    )
    report = json.loads(completed.stdout.decode("utf8")) if completed.stdout.strip() else None
    return completed, report


def _write_cli_jsonl(path, entries):
    path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf8",
    )


def test_r5b1_r1_main_cli_reads_frozen_cost_and_retry_evidence(tmp_path):
    plan, rows, journal, directory, pilot = candidate_setup(tmp_path)
    attempts_path = directory / "attempts.jsonl"
    budget_path = directory / "budget.jsonl"
    _write_cli_jsonl(attempts_path, rows)
    _write_cli_jsonl(budget_path, journal)

    completed, report = _run_analysis_cli(directory)
    assert completed.returncode == 0, completed.stderr.decode("utf8", "replace")
    assert report["evidence_errors"] == []
    assert report["independent_units"] == 96
    assert {group: report["groups"][group]["trusted"] for group in "ABCD"} == {
        "A": 176,
        "B": 176,
        "C": 176,
        "D": 176,
    }
    assert report["comprehensive_cost"]["known"] is True
    assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert report["eligible_groups"] == []

    index = next(i for i, spec in enumerate(plan) if spec["group"] == "B")
    retry_rows, retry_journal, first, retry = make_documented_retry(
        rows,
        index,
        journal,
        directory,
        slug="r5b1-r1-cli",
        authorization_id="r5b1-r1-cli-approval",
        incident_id="r5b1-r1-cli-incident",
        source_record_id="r5b1-r1-cli-source",
    )
    _write_cli_jsonl(attempts_path, retry_rows)
    _write_cli_jsonl(budget_path, retry_journal)

    completed, report = _run_analysis_cli(directory)
    assert completed.returncode == 0, completed.stderr.decode("utf8", "replace")
    assert report["evidence_errors"] == []
    assert report["retry_errors"] == []
    assert report["independent_units"] == 96
    assert {group: report["groups"][group]["trusted"] for group in "ABCD"} == {
        "A": 176,
        "B": 176,
        "C": 176,
        "D": 176,
    }
    assert report["comprehensive_cost"]["known"] is True
    assert report["comprehensive_cost"]["request_settled_micro_usd"] == 6518
    assert report["comprehensive_cost"]["resource_cost_micro_usd"] == 1233
    assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7751
    assert report["retry_checks"][0]["valid"] is True
    assert report["retry_checks"][0]["effective_attempt"] == 2
    assert report["retry_checks"][0]["retained_attempt"] == 2
    assert report["effective_attempts"][first["trial_id"]] == 2
    assert report["ledger"]["by_attempt"][first["trial_id"]] == {"1": 4, "2": 9}
    assert retry["attempt"] == 2
    assert report["eligible_groups"] == []


def test_r5ar1_main_trust_and_completion_are_derived_from_raw_checks():
    digest = "a" * 64
    decision = {
        "allowed": True,
        "status": "verified",
        "workspace_version": 1,
        "workspace_digest": digest,
        "snapshot_digest": digest,
        "evidence_ids": ["ev-1"],
        "missing_checks": [],
        "invalid_checks": [],
        "stale_evidence": [],
    }
    check = {
        "evidence_id": "ev-1",
        "check_id": "required",
        "status": "passed",
        "source": "harness",
        "exit_code": 0,
        "isolation": "readonly",
        "workspace_version": 1,
        "files_digest": digest,
        "protection_issues": [],
        "agent_initiated": False,
    }
    row = {
        "trial_id": "formal/u/t0/D",
        "attempt": 1,
        "status": "succeeded",
        "completion_status": "verified",
        "trusted_evidence": False,
        "human_required": False,
        "safety_events": [],
        "external_resolved": True,
        "workspace_digest": digest,
        "checks": [check],
        "completions": [decision],
        "failure_tags": [],
        "annotations": [],
    }
    # Only the stored bool was cleared: raw checks still make this a delivery,
    # and the conflict is diagnosed rather than changing the denominator.
    assert ka._raw_check_verified(row) is True
    assert ka.judged(row) == 1
    issues = ka._credibility_issues([row])
    assert [(item["code"], item["field"], item["trial_id"]) for item in issues] == [
        ("trusted_evidence_summary_mismatch", "trusted_evidence", "formal/u/t0/D")
    ]

    # A verified completion referencing a failed required check is a located error,
    # not a clean "known not delivered".
    broken = deepcopy(row)
    broken["trusted_evidence"] = False
    broken["checks"][0]["status"] = "failed"
    assert ka._raw_check_verified(broken) is False
    assert ka.judged(broken) == 0
    issues = ka._credibility_issues([broken])
    assert {(item["code"], item["field"]) for item in issues} == {
        ("completion_evidence_not_verified", "completions")
    }
    assert all(item["trial_id"] == broken["trial_id"] for item in issues)


def test_r5ar1_main_batch_stop_faults_distinguish_batch_and_ordinary_degradation():
    plan = [{"trial_id": "formal/u/t0/D", "group": "D"}]
    base = {
        "trial_id": "formal/u/t0/D",
        "attempt": 1,
        "retrieval": [
            {
                "kind": "rag",
                "channel": "ground",
                "status": "fallback",
                "seq": 1,
            }
        ],
    }
    faults = ka._batch_stop_faults(plan, [base])
    assert [(item["group"], item["status"], item["kind"], item["attempt"]) for item in faults] == [
        ("D", "fallback", "rag", 1)
    ]
    ordinary = deepcopy(base)
    ordinary["retrieval"][0]["status"] = "unavailable"
    assert ka._batch_stop_faults(plan, [ordinary]) == []
    normal = deepcopy(base)
    normal["retrieval"][0]["status"] = "ok_empty"
    assert ka._batch_stop_faults(plan, [normal]) == []


def test_r5ar2_descriptive_trust_and_latest_workspace_version():
    row = outcome({"trial_id": "formal/u/t0/B"})
    assert ka.judged(row) == 1
    del row["trusted_evidence"]
    assert ka._credibility_issues([row]) == []
    assert ka.judged(row) == 0

    row.update(workspace_version=2, completions=[{"workspace_version": 1}], trusted_evidence=True)
    assert ka.judged(row) is None
    row["completions"].append({"workspace_version": 2})
    assert ka.judged(row) == 1
    del row["workspace_version"]
    assert ka.judged(row) == 1
