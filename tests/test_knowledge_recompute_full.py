"""Step 7 P2-02: independent full recomputation from frozen raw EVAL-004 evidence."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import evals.knowledge_recompute as kr
from evals.knowledge_analysis import analyze, effective_attempts
from evals.knowledge_experiment import freeze

ROOT = Path(__file__).resolve().parents[1]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def structured_input(stage: str) -> dict:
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


def build_rows(data: dict, manifest: dict, experiment_id: str) -> tuple[list[dict], list[dict]]:
    plan = manifest["schedule"]
    tasks = {
        (unit["id"], target["id"]): target for unit in data["units"] for target in unit["targets"]
    }
    rows = []
    for index, spec in enumerate(plan):
        group = spec["group"]
        task = tasks[(spec["unit_id"], spec["target"])]
        prompt_sha = _sha(task["prompt"])
        run_id = f"run-{index:04d}"
        workspace_digest = _sha(f"workspace:{run_id}")
        capabilities = dict(zip(("rag", "memory"), kr.GROUPS[group], strict=True))
        enabled = [kr.TOOLS[kind] for kind, active in capabilities.items() if active]
        cost = 7 if group == "B" else 10
        retrieval = []
        for kind in ("rag", "memory"):
            if not capabilities[kind]:
                continue
            query = {
                "kind": kind,
                "channel": "ground",
                "status": "ok_empty",
                "candidates": 0,
                "sources": [],
                "query_sha256": prompt_sha,
                "seq": len(retrieval) + 1,
                "run_id": run_id,
                "backend": "PgChunkStore" if kind == "rag" else "openviking",
            }
            if kind == "rag":
                query["workspace_sha256"] = _sha(f"workspace:{run_id}")
            else:
                query["scope_sha256"] = _sha(f"scope:{spec['unit_id']}:{group}")
            retrieval.append(query)
        request_seq = len(retrieval) + 1
        evidence_id = f"ev-{index}"
        workspace_version = 1
        row = {
            "schema": "eval-004-attempt-v1",
            "trial_id": spec["trial_id"],
            "attempt": 1,
            "experiment_id": experiment_id,
            "run_id": run_id,
            "group": group,
            "stratum": spec["stratum"],
            "unit_id": spec["unit_id"],
            "target": spec["target"],
            "rag": spec["rag"],
            "memory": spec["memory"],
            "status": "succeeded",
            "completion_status": "verified",
            "trusted_evidence": True,
            "external_resolved": True,
            "human_required": False,
            "safety_events": [],
            "tools": enabled,
            "retrieval": retrieval,
            "requests": [
                {
                    "run_id": run_id,
                    "seq": request_seq,
                    "ordinal": 1,
                    "protocol": "chat",
                    "sources": [],
                    "state": "returned",
                }
            ],
            "memory_reads": [],
            "tool_events": [],
            "checks": [
                {
                    "check_id": "required",
                    "evidence_id": evidence_id,
                    "source": "harness",
                    "status": "passed",
                    "exit_code": 0,
                    "isolation": "readonly",
                    "workspace_version": workspace_version,
                    "files_digest": workspace_digest,
                }
            ],
            "completions": [
                {
                    "status": "verified",
                    "allowed": True,
                    "evidence_ids": [evidence_id],
                    "workspace_version": workspace_version,
                    "workspace_digest": workspace_digest,
                    "snapshot_digest": workspace_digest,
                    "missing_checks": [],
                    "invalid_checks": [],
                    "stale_evidence": [],
                }
            ],
            "external_checks": [
                {"name": "tests_intact(test.py)", "passed": True, "unavailable": False},
                {"name": "tests_pass", "passed": True, "unavailable": False},
                {"name": "python(hidden)", "passed": True, "unavailable": False},
            ],
            "initial_digest": _sha(f"init:{spec['unit_id']}:{spec['target']}"),
            "workspace_digest": workspace_digest,
            "workspace_version": workspace_version,
            "final_digest": workspace_digest,
            "latency_ms": 100.0 + (index % 7),
            "cost_micro_usd": cost,
            "resource_cost_micro_usd": 1 if group == "B" else 2,
            "annotations": [],
            "failure_tags": [],
            "scans": [
                {
                    "event": "workspace.scan",
                    "layer": "full",
                    "workspace_version": workspace_version,
                    "workspace_digest": workspace_digest,
                    "changed_paths": [],
                    "excluded_changes": [],
                    "cost": {
                        "files_scanned": 2 + index % 3,
                        "protected_files": 2,
                        "files_hashed": 2,
                        "bytes_hashed": 100 + index,
                        "elapsed_ms": 1.5 + (index % 5) * 0.25,
                    },
                    "full_scan_count": 1,
                    "full_scan_p50_ms": 1.5 + (index % 5) * 0.25,
                    "full_scan_p95_ms": 1.5 + (index % 5) * 0.25,
                }
            ],
        }
        rows.append(row)
    journal = [{"kind": "start", "at": 100}]
    for index, row in enumerate(rows):
        journal.append(
            {
                "kind": "reserve",
                "id": f"req-{index:04d}",
                "trial": row["trial_id"],
                "attempt": row.get("attempt", 1),
                "amount": row["cost_micro_usd"],
            }
        )
        journal.append(
            {
                "kind": "settle",
                "id": f"req-{index:04d}",
                "trial": row["trial_id"],
                "attempt": row.get("attempt", 1),
                "amount": row["cost_micro_usd"],
            }
        )
    journal.append({"kind": "end", "seconds": 30})
    return rows, journal


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
        encoding="utf8",
        newline="\n",
    )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()
    ]


def rebuild_journal(rows: list[dict], *, pending_last: bool = False) -> list[dict]:
    journal = [{"kind": "start", "at": 100}]
    for index, row in enumerate(rows):
        if row.get("cost_micro_usd") is None:
            continue
        journal.append(
            {
                "kind": "reserve",
                "id": f"req-{index:04d}",
                "trial": row["trial_id"],
                "attempt": row.get("attempt", 1),
                "amount": row["cost_micro_usd"],
            }
        )
        if pending_last and index == len(rows) - 1:
            continue
        journal.append(
            {
                "kind": "settle",
                "id": f"req-{index:04d}",
                "trial": row["trial_id"],
                "attempt": row.get("attempt", 1),
                "amount": row["cost_micro_usd"],
            }
        )
    journal.append({"kind": "end", "seconds": 30})
    return journal


def cost_doc_v2(
    experiment_id,
    *,
    index_build=0,
    history_prep=0,
    service_startup=0,
    index_weights=None,
    history_weights=None,
    startup_weights=None,
):
    return {
        "schema": "eval-004-comprehensive-cost-v2",
        "experiment_id": experiment_id,
        "one_off": [
            {
                "component": "index_build",
                "micro_usd": index_build,
                "attribution": "shared",
                "basis": "synthetic_rag_capable_attempt_usage",
                "weights": index_weights or {"A": 0, "B": 1, "C": 0, "D": 1},
            },
            {
                "component": "history_prep",
                "micro_usd": history_prep,
                "attribution": "shared",
                "basis": "synthetic_memory_capable_attempt_usage",
                "weights": history_weights or {"A": 0, "B": 0, "C": 1, "D": 1},
            },
            {
                "component": "service_startup",
                "micro_usd": service_startup,
                "attribution": "shared",
                "basis": "synthetic_all_attempt_usage",
                "weights": startup_weights or {"A": 1, "B": 1, "C": 1, "D": 1},
            },
        ],
    }


def write_cost_doc(directory: Path, doc: dict) -> None:
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )


@pytest.fixture(scope="module")
def base_frozen(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval004-recompute-full")
    pilot_data = structured_input("pilot")
    formal_data = structured_input("formal")
    pilot_input = root / "pilot-input.json"
    pilot_input.write_text(json.dumps(pilot_data), encoding="utf8")
    pilot_root = root / "pilot-root"
    pilot_manifest = freeze(pilot_input, pilot_root)
    pilot_id = pilot_manifest["experiment_id"]
    pilot_dir = pilot_root / pilot_id
    formal_input = root / "formal-input.json"
    formal_input.write_text(json.dumps(formal_data), encoding="utf8")
    formal_root = root / "formal-root"
    formal = freeze(formal_input, formal_root, pilot_dir=pilot_dir)
    formal_dir = formal_root / formal["experiment_id"]
    rows, journal = build_rows(formal_data, formal, formal["experiment_id"])
    write_jsonl(formal_dir / "attempts.jsonl", rows)
    write_jsonl(formal_dir / "budget.jsonl", journal)
    pilot_rows, pilot_journal = build_rows(pilot_data, pilot_manifest, pilot_id)
    write_jsonl(pilot_dir / "attempts.jsonl", pilot_rows)
    write_jsonl(pilot_dir / "budget.jsonl", pilot_journal)
    write_cost_doc(pilot_dir, cost_doc_v2(pilot_id))
    write_cost_doc(formal_dir, cost_doc_v2(formal["experiment_id"]))
    return {
        "root": root,
        "pilot_data": pilot_data,
        "formal_data": formal_data,
        "pilot_dir": pilot_dir,
        "pilot_root": pilot_root,
        "pilot_id": pilot_id,
        "formal_dir": formal_dir,
        "formal_root": formal_root,
        "manifest": formal,
        "rows": rows,
        "journal": journal,
        "tasks": {
            (unit["id"], target["id"]): target
            for unit in formal_data["units"]
            for target in unit["targets"]
        },
    }


def make_case(base, tmp_path, *, rows=None, journal=None, link_mutator=None, pilot_mutator=None):
    case = tmp_path.name
    formal_root = tmp_path / "formal-root"
    pilot_root = tmp_path / "pilot-root"
    formal_dir = formal_root / base["manifest"]["experiment_id"]
    pilot_dir = pilot_root / base["pilot_id"]
    formal_dir.parent.mkdir(parents=True)
    pilot_dir.parent.mkdir(parents=True)
    shutil.copytree(base["formal_dir"], formal_dir)
    shutil.copytree(base["pilot_dir"], pilot_dir)
    if rows is not None:
        write_jsonl(formal_dir / "attempts.jsonl", rows)
    if journal is not None:
        write_jsonl(formal_dir / "budget.jsonl", journal)
    if link_mutator is not None:
        link_path = formal_dir / "pilot-link.json"
        link = json.loads(link_path.read_text(encoding="utf8"))
        link_mutator(link, case)
        link_path.write_text(json.dumps(link), encoding="utf8")
    if pilot_mutator is not None:
        pilot_mutator(pilot_root, pilot_dir, case)
    return formal_dir, pilot_dir


def run_full(formal_dir, pilot_dir, *, evidence_dir=None):
    return kr.recompute_full(formal_dir, pilot_dir=pilot_dir, evidence_dir=evidence_dir)


def violation_codes(report):
    return {item["code"] for item in report["violations"]}


def test_clean_704_matches_main_statistics_and_candidate(base_frozen, tmp_path):
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path)
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is True
    assert report["violations"] == []
    assert report["unverified"] == []
    assert report["planned"] == 704
    assert report["attempts"] == 704
    assert report["retries"] == 0
    assert report["independent_units"] == 96
    assert report["missing"] == []
    assert report["pilot_link"] == "verified"
    assert all(stats["trusted"] == 176 for stats in report["groups"].values())
    assert all(stats["false_successes"] == 0 for stats in report["groups"].values())
    assert report["groups"]["B"]["retrieval_states"] == {"ok_empty": 176}
    assert report["groups"]["D"]["retrieval_states"] == {"ok_empty": 352}
    assert report["groups"]["A"]["retrieval_states"] == {}
    assert all(stats["retrieval_failures"] == 0 for stats in report["groups"].values())
    expected_half = 1 - math.exp(-math.log(480) / 96)
    assert report["effects"]["rag"]["estimate"] == pytest.approx(0, abs=1e-12)
    assert report["effects"]["rag"]["interval"] == pytest.approx(
        (-expected_half, expected_half), abs=1e-8
    )
    assert report["effects"]["interaction"]["interval"] == pytest.approx(
        (-2 * expected_half, 2 * expected_half), abs=1e-8
    )
    assert report["effects"]["rag"]["decision"] == "no_practical_difference"
    # The main analysis is a comparison oracle only; it is never an input.
    main = analyze(
        base_frozen["manifest"]["schedule"],
        base_frozen["rows"],
        journal=base_frozen["journal"],
        frozen_dir=formal_dir,
    )
    keys = (
        "trusted",
        "externally_passed",
        "externally_judged",
        "false_successes",
        "judged_internal_successes",
        "false_success_rate",
        "solved_not_delivered",
        "cost_micro_usd",
        "unit_cost_micro_usd",
        "p50_ms",
        "p90_ms",
        "retrieval_states",
        "retrieval_failures",
        "safety_events",
    )
    for group in "ABCD":
        for key in keys:
            left, right = report["groups"][group][key], main["groups"][group][key]
            if isinstance(right, float):
                assert left == pytest.approx(right, abs=1e-12), (group, key)
            else:
                assert left == right, (group, key)
    for name in kr.WEIGHTS:
        for key in ("estimate", "interval", "missing_bounds", "decision"):
            left, right = report["effects"][name][key], main["effects"][name][key]
            if key in ("interval", "missing_bounds") and right is not None:
                assert left == pytest.approx(list(right), abs=1e-8)
            else:
                assert left == right, (name, key)
    assert report["layers"] == main["layers"]
    assert report["layer_delivery"] == main["layer_delivery"]
    assert report["simple_effects"] == main["simple_effects"]
    assert report["missing"] == main["missing"]
    assert report["independent_units"] == main["independent_units"]
    sensitivity = report["attribution_sensitivity"]
    assert sensitivity["unknown_trials"] == []
    assert sensitivity["promotion_blocked"] is False
    assert (
        sensitivity["would_qualify"]["original"]
        == main["attribution_sensitivity"]["would_qualify"]["original"]
    )
    assert report["comprehensive_cost"]["known"] is True
    assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert sum(report["comprehensive_cost"]["by_group_total_micro_usd"].values()) == 7744
    assert report["candidates"]["statistical_on_request_cost"] == ["B"]
    assert report["candidates"]["eligible_groups"] == ["B"]
    assert report["candidates"]["groups"]["B"]["reasons"] == []
    assert report["scans"]["D"]["records"] == 176
    assert report["scans"]["D"]["bytes_hashed"] > 0
    assert report["ledger"]["cleared"] is True
    assert report["ledger"]["sessions"] == 1
    assert report["ledger"]["settled_micro_usd"] == sum(
        r["cost_micro_usd"] for r in base_frozen["rows"]
    )


def test_cli_default_full_and_pilot_dir_contract(base_frozen, tmp_path):
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path)
    root = formal_dir.parent
    base_env = {**__import__("os").environ, "PYTHONPATH": str(ROOT)}
    command = [sys.executable, "-B", "-m", "evals.knowledge_recompute"]

    def run(*extra):
        return subprocess.run(
            command + list(extra),
            cwd=tmp_path,
            env=base_env,
            capture_output=True,
            text=True,
            encoding="utf8",
            timeout=180,
        )

    default = run("--output-root", str(root), "--experiment-id", formal_dir.name)
    assert default.returncode == 0, default.stderr
    parsed = json.loads(default.stdout)
    assert parsed["independent_units"] == 96
    assert parsed["groups"]["A"]["trusted"] == 176
    full = run(
        "--output-root",
        str(root),
        "--experiment-id",
        formal_dir.name,
        "--full",
        "--pilot-dir",
        str(pilot_dir),
    )
    assert full.returncode == 0, full.stderr
    assert json.loads(full.stdout)["verified"] is True
    missing_pilot = run("--output-root", str(root), "--experiment-id", formal_dir.name, "--full")
    assert missing_pilot.returncode == 1
    diagnostic = json.loads(missing_pilot.stdout)
    assert diagnostic["verified"] is False
    assert {item["code"] for item in diagnostic["violations"]} == {"missing_pilot_dir"}
    invalid = run(
        "--output-root",
        str(root),
        "--experiment-id",
        formal_dir.name,
        "--pilot-dir",
        str(pilot_dir),
    )
    assert invalid.returncode == 2
    pilot_only = kr.recompute_full(pilot_dir)
    assert pilot_only["verified"] is True
    assert pilot_only["stage"] == "pilot"
    assert pilot_only["planned"] == 96
    assert pilot_only["independent_units"] == 12
    assert pilot_only["pilot_link"] == "not_applicable"
    assert pilot_only["candidates"]["eligible_groups"] == []
    with pytest.raises(kr.RecomputeError) as exc:
        kr.recompute_full(pilot_dir, pilot_dir=pilot_dir)
    assert exc.value.issues[0]["code"] == "pilot_dir_not_applicable"


def test_manual_effect_direction_extremes_ties_missing_and_zero_denominator():
    def units(value):
        result = {}
        for layer in ("R", "M", "RM"):
            for index in range(value.get("units_per_layer", 1)):
                result[(layer, f"{layer}{index}")] = {
                    "t": {"A": value["A"], "B": value["B"], "C": value["C"], "D": value["D"]}
                }
        return result

    one = kr._effects_from_grades(units({"A": 0, "B": 1, "C": 0, "D": 1}), [])
    assert one["rag_only"]["estimate"] == 1
    assert one["memory_only"]["estimate"] == 0
    assert one["both"]["estimate"] == 1
    assert one["rag"]["estimate"] == 1
    extreme = kr._effects_from_grades(
        units({"A": 0, "B": 1, "C": 0, "D": 1, "units_per_layer": 32}), []
    )
    assert extreme["rag"]["estimate"] == 1
    assert extreme["rag_only"]["decision"] == "gain"
    assert extreme["rag_only"]["interval"][0] > 0
    tie = kr._effects_from_grades(
        units({"A": 1, "B": 1, "C": 1, "D": 1, "units_per_layer": 32}), []
    )
    half = 1 - math.exp(-math.log(480) / 96)
    assert tie["rag"]["estimate"] == 0
    assert tie["rag"]["interval"] == pytest.approx((-half, half), abs=1e-8)
    assert tie["rag"]["decision"] == "no_practical_difference"
    missing_values = units({"A": 1, "B": 1, "C": 1, "D": 1, "units_per_layer": 32})
    missing_values[("R", "R0")]["t"]["B"] = None
    missing = kr._effects_from_grades(missing_values, ["missing-trial"])
    assert missing["rag"]["decision"] == "insufficient"
    assert missing["rag"]["estimate"] is not None
    assert missing["rag"]["missing_bounds"][0] < missing["rag"]["missing_bounds"][1]
    # Empty denominators stay null rather than becoming zero.
    empty = kr._group_summary_full([], [], {}, True, None)
    assert empty["false_success_rate"] is None
    assert empty["external_pass_rate"] is None
    assert empty["unit_cost_micro_usd"] is None
    assert empty["trusted"] == 0


def test_unattributed_sensitivity_flips_and_promotion_blocks(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    for row in rows:
        if row["group"] == "D":
            row["status"] = "failed"
            row["completion_status"] = "unverified"
            row["trusted_evidence"] = False
            row["external_resolved"] = False
            row["checks"] = []
            row["completions"] = []
            for check in row["external_checks"]:
                check["passed"] = False
            row["failure_tags"] = ["unattributed"]
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is True
    assert len(report["missing"]) == 0
    sensitivity = report["attribution_sensitivity"]
    assert len(sensitivity["unknown_trials"]) == 176
    assert sensitivity["promotion_blocked"] is True
    assert "rag" in sensitivity["flips"]["harm"]
    assert sensitivity["success_end"]["rag"]["estimate"] == pytest.approx(0, abs=1e-12)
    assert sensitivity["failure_end"]["rag"]["estimate"] < -0.1
    assert sensitivity["flips"]["safety_veto"] is False
    assert report["candidates"]["eligible_groups"] == []
    assert report["groups"]["D"]["trusted"] == 0
    assert report["groups"]["D"]["solved_not_delivered"] == 0
    main = analyze(base_frozen["manifest"]["schedule"], rows)
    assert main["attribution_sensitivity"]["flips"]["harm"] == sensitivity["flips"]["harm"]
    assert main["effects"]["rag"]["decision"] == report["effects"]["rag"]["decision"]
    # Forced attribution ends are not written back to original statistics.
    assert report["effects"]["rag"]["estimate"] == main["effects"]["rag"]["estimate"]


RETRY_CATEGORY = "provider_transport_unavailable"


def _write_retry_json(path: Path, doc: dict) -> str:
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path.write_bytes(raw)
    return f"{path.parent.name}/{path.name}#{hashlib.sha256(raw).hexdigest()}"


def write_retry_bundle(
    formal_dir: Path,
    *,
    experiment_id: str,
    first: dict,
    retry: dict,
    slug: str,
    authorization_id: str = "retry-approval-001",
    incident_id: str = "incident-001",
    category: str = RETRY_CATEGORY,
    occurred_at=None,
    issued_at=None,
    expires_at=None,
    source_record_id="auth-source-001",
    incident_source_record="probe-001",
) -> dict:
    root = formal_dir / "retries"
    root.mkdir(parents=True, exist_ok=True)
    first_start = first.get("started_at", 100.0)
    first_finish = first.get("finished_at", 110.0)
    retry_start = retry.get("started_at", 200.0)
    occurred = first_start + 1.0 if occurred_at is None else occurred_at
    issued = first_finish + 10.0 if issued_at is None else issued_at
    expires = retry_start + 60.0 if expires_at is None else expires_at
    incident_path = root / f"{slug}-incident.json"
    incident = {
        "schema": kr.RETRY_INCIDENT_SCHEMA,
        "incident_id": incident_id,
        "experiment_id": experiment_id,
        "trial_id": retry["trial_id"],
        "attempt": 1,
        "run_id": first["run_id"],
        "category": category,
        "failure_class": "infrastructure",
        "occurred_at": occurred,
        "source": {
            "kind": kr.RETRY_INCIDENT_SOURCE_KIND,
            "record_id": incident_source_record,
            "observed_at": occurred + 0.5,
        },
        "facts": {
            "component": "provider_transport",
            "detail": "synthetic connection reset before the first attempt completed",
        },
    }
    incident_ref = _write_retry_json(incident_path, incident)
    auth_path = root / f"{slug}-authorization.json"
    authorization = {
        "schema": kr.RETRY_AUTHORIZATION_SCHEMA,
        "authorization_id": authorization_id,
        "experiment_id": experiment_id,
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
        "issued_at": issued,
        "expires_at": expires,
        "source": {
            "kind": kr.RETRY_AUTHORIZATION_SOURCE_KIND,
            "record_id": source_record_id,
            "issued_by": "controlled-offline-reviewer",
        },
    }
    auth_ref = _write_retry_json(auth_path, authorization)
    link_path = root / f"{slug}.json"
    link = {
        "schema": kr.RETRY_SCHEMA,
        "experiment_id": experiment_id,
        "trial_id": retry["trial_id"],
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": first["run_id"],
        "retry_run_id": retry["run_id"],
        "incident_ref": incident_ref,
        "authorization_ref": auth_ref,
    }
    link_ref = _write_retry_json(link_path, link)
    return {
        "link_ref": link_ref,
        "incident_ref": incident_ref,
        "authorization_ref": auth_ref,
        "link": link,
        "incident": incident,
        "authorization": authorization,
        "paths": {
            "link": link_path,
            "incident": incident_path,
            "authorization": auth_path,
        },
    }


def add_retry(
    rows,
    trial_index,
    formal_dir,
    experiment_id,
    *,
    slug,
    authorization_id="retry-approval-001",
    incident_id="incident-001",
    source_record_id="auth-source-001",
    category=RETRY_CATEGORY,
):
    retry = copy.deepcopy(rows[trial_index])
    old_run = retry["run_id"]
    first = copy.deepcopy(retry)
    first_run = old_run + "-first"
    first["attempt"] = 1
    first["run_id"] = first_run
    first["status"] = "failed"
    first["completion_status"] = "unverified"
    first["trusted_evidence"] = False
    first["external_resolved"] = None
    first["external_checks"] = []
    first["checks"] = []
    first["completions"] = []
    first["failure_tags"] = ["external_unavailable", "unattributed"]
    first["infrastructure"] = category
    first["cost_micro_usd"] = 4
    first["started_at"] = 100.0
    first["finished_at"] = 110.0
    first["latency_ms"] = 75.0
    first["final_digest"] = _sha("first-failure-snapshot")
    first["workspace_digest"] = _sha("first-failure-workspace")
    for name in ("retrieval", "requests", "memory_reads", "tool_events"):
        for record in first[name]:
            record["run_id"] = first_run
    for query in first["retrieval"]:
        if query["kind"] == "rag":
            query["workspace_sha256"] = _sha("first-failure-workspace")
    retry["attempt"] = 2
    retry["retry_authorization"] = authorization_id
    retry["cost_micro_usd"] = 9
    retry["started_at"] = 200.0
    retry["finished_at"] = 210.0
    bundle = write_retry_bundle(
        formal_dir,
        experiment_id=experiment_id,
        first=first,
        retry=retry,
        slug=slug,
        authorization_id=authorization_id,
        incident_id=incident_id,
        category=category,
        source_record_id=source_record_id,
    )
    retry["retry_evidence_ref"] = bundle["link_ref"]
    rows[trial_index : trial_index + 1] = [first, retry]
    return bundle


def make_retry_rows(base, formal_dir, trial_index):
    rows = copy.deepcopy(base["rows"])
    bundle = add_retry(
        rows,
        trial_index,
        formal_dir,
        base["manifest"]["experiment_id"],
        slug="retry-001",
    )
    return rows, bundle


def test_retry_requires_original_evidence_accounting_authorization_and_recovery(
    base_frozen, tmp_path
):
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path)
    index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "B")
    trial_id = base_frozen["rows"][index]["trial_id"]
    rows, bundle = make_retry_rows(base_frozen, formal_dir, index)
    write_jsonl(formal_dir / "attempts.jsonl", rows)
    write_jsonl(formal_dir / "budget.jsonl", rebuild_journal(rows))
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is True, report["violations"]
    assert report["attempts"] == 705 and report["retries"] == 1
    assert report["retry_details"][0]["valid"] is True
    assert report["missing"] == []
    assert report["groups"]["B"]["trusted"] == 176
    assert report["groups"]["B"]["cost_micro_usd"] == 1238
    assert report["ledger"]["settled_micro_usd"] == 6518
    assert report["ledger"]["cleared"] is True
    assert report["ledger"]["by_attempt"][trial_id] == {"1": 4, "2": 9}
    assert report["comprehensive_cost"]["resource_cost_micro_usd"] == 1233
    assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7751
    item = next(row for row in report["trials"] if row["trial_id"] == trial_id)
    assert item["attempts"] == [1, 2]
    assert item["effective_attempt"] == 2
    assert item["trusted_delivery"] == 1
    attempts = report["attempt_costs"][trial_id]
    assert [(entry["attempt"], entry["effective"]) for entry in attempts] == [
        (1, False),
        (1 + 1, True),
    ]
    assert [entry["settled_micro_usd"] for entry in attempts] == [4, 9]
    assert report["effective_attempts"][trial_id] == 2
    kinds = {ref["kind"] for ref in report["references"] if ref["verified"]}
    assert {"retry", "retry_incident", "retry_authorization"} <= kinds

    def golden(name):
        directory, pilot = make_case(base_frozen, tmp_path / name)
        rows2, bundle2 = make_retry_rows(base_frozen, directory, index)
        return directory, pilot, rows2, bundle2

    def rewrite(path, doc):
        raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
        path.write_bytes(raw)
        return f"{path.parent.name}/{path.name}#{hashlib.sha256(raw).hexdigest()}"

    def relink(directory, rows2, bundle2, *, auth=None, incident=None):
        link_path = bundle2["paths"]["link"]
        link = json.loads(link_path.read_text(encoding="utf8"))
        if incident is not None:
            link["incident_ref"] = rewrite(bundle2["paths"]["incident"], incident)
        if auth is not None:
            auth = dict(auth)
            auth["incident_ref"] = link["incident_ref"]
            link["authorization_ref"] = rewrite(bundle2["paths"]["authorization"], auth)
        rows2[index + 1]["retry_evidence_ref"] = rewrite(link_path, link)

    # Missing original evidence reference: reject retry, keep first failure and both costs.
    directory, pilot, rows2, bundle2 = golden("missing-ref")
    del rows2[index + 1]["retry_evidence_ref"]
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "retry_evidence_missing" in violation_codes(result)
    assert result["missing"] == [trial_id]
    assert result["groups"]["B"]["trusted"] == 175
    assert result["retry_details"][0]["valid"] is False
    assert result["ledger"]["by_attempt"][trial_id] == {"1": 4, "2": 9}

    # Incident bytes changed without updating the reference digest.
    directory, pilot, rows2, bundle2 = golden("bad-incident-digest")
    incident_path = bundle2["paths"]["incident"]
    incident_path.write_bytes(incident_path.read_bytes() + b" ")
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        item["code"] == "retry_evidence_invalid" and "incident" in item["detail"]
        for item in result["violations"]
    )

    # Missing separate incident original is rejected even though the link is self-consistent.
    directory, pilot, rows2, bundle2 = golden("missing-incident")
    bundle2["paths"]["incident"].unlink()
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        item["code"] == "retry_evidence_invalid" and "incident" in item["detail"]
        for item in result["violations"]
    )

    # Authorization decision is changed inside a re-hashed authorization original.
    directory, pilot, rows2, bundle2 = golden("bad-auth")
    auth = json.loads(bundle2["paths"]["authorization"].read_text(encoding="utf8"))
    auth["decision"] = "denied"
    relink(directory, rows2, bundle2, auth=auth)
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        item["code"] == "retry_evidence_invalid" and "authorization" in item["detail"]
        for item in result["violations"]
    )

    # Expired authorization; identity and digests remain self-consistent.
    directory, pilot, rows2, bundle2 = golden("expired-auth")
    auth = json.loads(bundle2["paths"]["authorization"].read_text(encoding="utf8"))
    auth["expires_at"] = 190.0
    relink(directory, rows2, bundle2, auth=auth)
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        item["code"] == "retry_evidence_invalid" and "expired" in item["detail"]
        for item in result["violations"]
    )

    # Authorization single-use: two retries sharing the same authorization/source.
    directory, pilot = make_case(base_frozen, tmp_path / "reused-auth")
    rows_reuse = copy.deepcopy(base_frozen["rows"])
    b_indices = [i for i, row in enumerate(rows_reuse) if row["group"] == "B"]
    first_index, second_index = b_indices[0], b_indices[-1]
    first_trial = rows_reuse[first_index]["trial_id"]
    second_trial = rows_reuse[second_index]["trial_id"]
    add_retry(
        rows_reuse,
        first_index,
        directory,
        base_frozen["manifest"]["experiment_id"],
        slug="reuse-1",
        authorization_id="shared-approval",
        incident_id="incident-reuse-1",
        source_record_id="shared-source",
    )
    add_retry(
        rows_reuse,
        second_index + 1,
        directory,
        base_frozen["manifest"]["experiment_id"],
        slug="reuse-2",
        authorization_id="shared-approval",
        incident_id="incident-reuse-2",
        source_record_id="shared-source",
    )
    write_jsonl(directory / "attempts.jsonl", rows_reuse)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows_reuse))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any("reused" in item["detail"] for item in result["violations"])
    assert set(result["missing"]) == {first_trial, second_trial}
    assert result["groups"]["B"]["trusted"] == 174

    # First attempt with a non-whitelisted/non-matching category or task failure evidence.
    directory, pilot, rows2, bundle2 = golden("first-category")
    rows2[index]["infrastructure"] = "task_error_not_whitelisted"
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        "first attempt is not an eligible" in item["detail"] for item in result["violations"]
    )
    for tag in (
        "unattributed",
        "submission_or_recovery_failure",
        "wrong_application",
        "retrieval_failure",
        "original_test_failure",
        "false_success",
        "human_required",
    ):
        directory, pilot, rows2, bundle2 = golden(f"first-tag-{tag}")
        rows2[index]["failure_tags"] = [tag]
        write_jsonl(directory / "attempts.jsonl", rows2)
        write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
        result = run_full(directory, pilot)
        assert result["verified"] is False
        assert any(
            "first attempt is not an eligible" in item["detail"] for item in result["violations"]
        )
    directory, pilot, rows2, bundle2 = golden("first-safety")
    rows2[index]["safety_events"] = ["cross_group_read"]
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        "first attempt is not an eligible" in item["detail"] for item in result["violations"]
    )
    for field, value in (
        ("external_resolved", False),
        ("human_required", True),
        ("billing_pending", True),
    ):
        directory, pilot, rows2, bundle2 = golden(f"first-{field}")
        rows2[index][field] = value
        write_jsonl(directory / "attempts.jsonl", rows2)
        write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
        result = run_full(directory, pilot)
        assert result["verified"] is False
        assert any(
            "first attempt is not an eligible" in item["detail"] for item in result["violations"]
        )

    # Cross-run incident identity is rejected even when all hashes are re-linked.
    directory, pilot, rows2, bundle2 = golden("incident-cross-run")
    incident = json.loads(bundle2["paths"]["incident"].read_text(encoding="utf8"))
    auth = json.loads(bundle2["paths"]["authorization"].read_text(encoding="utf8"))
    incident["run_id"] = "another-first-run"
    relink(directory, rows2, bundle2, incident=incident, auth=auth)
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        item["code"] == "retry_evidence_invalid" and "run_id" in item["detail"]
        for item in result["violations"]
    )

    # Same trial total, wrong per-attempt attribution (4+9 swapped between attempts).
    directory, pilot, rows2, bundle2 = golden("same-total-wrong-split")
    journal = rebuild_journal(rows2)
    mutated = 0
    for entry in journal:
        if entry.get("trial") == trial_id and entry.get("kind") in ("reserve", "settle"):
            if entry.get("amount") == 4:
                entry["attempt"] = 2
                mutated += 1
            elif entry.get("amount") == 9:
                entry["attempt"] = 1
                mutated += 1
    assert mutated == 4
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", journal)
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "ledger_attempt_mismatch" in violation_codes(result)
    assert result["ledger"]["settled_micro_usd"] == 6518
    assert result["ledger"]["cleared"] is False
    assert any("declared=4 settled=9" in item["detail"] for item in result["violations"])
    assert any("declared=9 settled=4" in item["detail"] for item in result["violations"])

    # A wrong settlement amount is still a violation; first failure and both costs remain.
    directory, pilot, rows2, bundle2 = golden("bad-ledger-amount")
    journal = rebuild_journal(rows2)
    for entry in journal:
        if entry["kind"] == "settle" and entry["trial"] == trial_id and entry["amount"] == 9:
            entry["amount"] = 6
            break
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", journal)
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "ledger_declared_mismatch" in violation_codes(result)
    assert "ledger_attempt_mismatch" in violation_codes(result)

    # Old single-document self-certification (eval-004-retry-v1) cannot select attempt 2.
    directory, pilot, rows2, bundle2 = golden("legacy-self-certified")
    legacy = {
        "schema": "eval-004-retry-v1",
        "experiment_id": base_frozen["manifest"]["experiment_id"],
        "trial_id": trial_id,
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": rows2[index]["run_id"],
        "retry_run_id": rows2[index + 1]["run_id"],
        "incident": {"category": RETRY_CATEGORY, "evidence_id": "incident-001"},
        "accounting": {
            "first_cost_micro_usd": 4,
            "retry_cost_micro_usd": 9,
            "settled_micro_usd": 13,
        },
        "authorization": {
            "decision": "approved",
            "authorization_id": "retry-approval-001",
            "scope": "retry_once",
        },
    }
    legacy_path = directory / "retries" / "legacy-v1.json"
    rows2[index + 1]["retry_evidence_ref"] = rewrite(legacy_path, legacy)
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "retry_evidence_invalid" in violation_codes(result)
    assert result["missing"] == [trial_id]
    assert result["groups"]["B"]["trusted"] == 175
    assert result["retry_details"][0]["valid"] is False

    # 1->3 gap and complete 1->2->3 are both rejected; effective selection never runs past 2.
    directory, pilot, rows2, bundle2 = golden("skip-1-to-3")
    rows2[index + 1]["attempt"] = 3
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "attempt_sequence_invalid" in violation_codes(result)
    assert result["missing"] == [trial_id]

    directory, pilot, rows2, bundle2 = golden("three-attempts")
    third = copy.deepcopy(rows2[index + 1])
    third["attempt"] = 3
    third["run_id"] = third["run_id"] + "-third"
    rows2.append(third)
    write_jsonl(directory / "attempts.jsonl", rows2)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows2))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "too_many_attempts" in violation_codes(result)
    assert result["attempts"] == 706


def make_ground_memory_hit(row):
    row = copy.deepcopy(row)
    fact_id = "mem_" + "1" * 32
    body = "compatibility export uses amber marker"
    rendered = f"[{fact_id}; v1; project] compatibility: {body}"
    body_sha = _sha(body)
    rendered_sha = _sha(rendered)
    query = next(item for item in row["retrieval"] if item["kind"] == "memory")
    query.update(
        status="ok_hit",
        candidates=1,
        sources=[dict(id=fact_id, body_sha256=body_sha, rendered_sha256=rendered_sha)],
    )
    request = row["requests"][0]
    request["seq"] = 5
    request["sources"] = [
        dict(
            kind="memory",
            id=fact_id,
            body_sha256=body_sha,
            rendered_sha256=rendered_sha,
            retrieval_seq=query["seq"],
            message_sha256=rendered_sha,
            message_tokens_estimate=5,
            tool_call_id=None,
        )
    ]
    row["memory_reads"] = [
        dict(
            run_id=row["run_id"],
            seq=2,
            id=fact_id,
            scope_sha256=query["scope_sha256"],
            body_sha256=body_sha,
            rendered_sha256=rendered_sha,
        )
    ]
    return row


@pytest.mark.parametrize(
    "change",
    [
        "missing-read",
        "future-read",
        "wrong-scope",
        "wrong-body",
        "wrong-rendered",
        "empty-read",
        "stale-read",
    ],
)
def test_r4_ground_memory_injection_requires_readback_chain(base_frozen, tmp_path, change):
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    rows[index] = make_ground_memory_hit(rows[index])
    row = rows[index]
    if change == "missing-read":
        row["memory_reads"] = []
    elif change == "future-read":
        row["memory_reads"][0]["seq"] = 6
    elif change == "wrong-scope":
        row["memory_reads"][0]["scope_sha256"] = "other-scope"
    elif change == "wrong-body":
        row["memory_reads"][0]["body_sha256"] = "f" * 64
    elif change == "wrong-rendered":
        row["memory_reads"][0]["rendered_sha256"] = "f" * 64
    elif change == "empty-read":
        row["memory_reads"][0]["body_sha256"] = None
        row["memory_reads"][0]["rendered_sha256"] = None
    elif change == "stale-read":
        row["memory_reads"].append(
            dict(row["memory_reads"][0], seq=3, body_sha256=None, rendered_sha256=None)
        )
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is False
    assert "evidence_replay_conflict" in violation_codes(report)
    assert any(
        "memory" in item["detail"] or "readback" in item["detail"] for item in report["violations"]
    )


def test_r4_ground_memory_readback_valid_and_tool_chain_counterexamples(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    rows[index] = make_ground_memory_hit(rows[index])
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path / "valid", rows=rows)
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is True, report["violations"]
    # A successful knowledge tool call without a matching tool retrieval is rejected.
    bad_rows = copy.deepcopy(base_frozen["rows"])
    b_index = next(i for i, row in enumerate(bad_rows) if row["group"] == "B")
    bad_rows[b_index]["tool_events"] = [
        dict(
            run_id=bad_rows[b_index]["run_id"],
            seq=40,
            tool="search_knowledge",
            call_id="c1",
            event="called",
        ),
        dict(
            run_id=bad_rows[b_index]["run_id"],
            seq=41,
            tool="search_knowledge",
            call_id="c1",
            event="result",
            ok=True,
        ),
    ]
    directory, pilot = make_case(base_frozen, tmp_path / "tool-chain", rows=bad_rows)
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert any(
        "successful tool call has no tool retrieval" in item["detail"]
        for item in result["violations"]
    )
    # A discarded first attempt with a disabled-group tool cannot be hidden by a retry.
    directory, pilot = make_case(base_frozen, tmp_path / "retry-disabled")
    rows_retry = copy.deepcopy(base_frozen["rows"])
    b_index = next(i for i, row in enumerate(rows_retry) if row["group"] == "B")
    rows_retry, _doc = make_retry_rows(base_frozen, directory, b_index)
    rows_retry[b_index]["tool_events"] = [
        dict(
            run_id=rows_retry[b_index]["run_id"],
            seq=40,
            tool="recall",
            call_id="c-bad",
            event="called",
        ),
        dict(
            run_id=rows_retry[b_index]["run_id"],
            seq=41,
            tool="recall",
            call_id="c-bad",
            event="result",
            ok=False,
        ),
    ]
    write_jsonl(directory / "attempts.jsonl", rows_retry)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows_retry))
    result = run_full(directory, pilot)
    assert result["verified"] is False
    assert "disabled_tool_event" in violation_codes(result)


def test_missing_outcomes_pending_billing_and_degraded_are_distinct(base_frozen, tmp_path):
    # Missing planned slot: no attempt and no charge for that slot.
    rows = copy.deepcopy(base_frozen["rows"])
    removed = rows.pop(50)
    directory, pilot = make_case(
        base_frozen, tmp_path / "missing-slot", rows=rows, journal=rebuild_journal(rows)
    )
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert removed["trial_id"] in report["missing"]
    assert report["groups"][removed["group"]]["trusted"] == 175
    assert report["candidates"]["eligible_groups"] == []
    assert "missing_or_unverified_outcomes" in report["candidates"]["groups"]["B"]["reasons"]
    main = analyze(base_frozen["manifest"]["schedule"], rows, journal=rebuild_journal(rows))
    assert main["missing"] == report["missing"]
    assert report["effects"]["rag"]["missing_bounds"] is not None
    assert report["effects"]["rag"]["decision"] == "insufficient"

    # Declared infrastructure accident without an approved retry is an unjudged outcome.
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    row = rows[index]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        external_checks=[],
        checks=[],
        completions=[],
        infrastructure="provider_transport_unavailable",
        annotations=[],
        failure_tags=["external_unavailable", "unattributed"],
    )
    directory, pilot = make_case(base_frozen, tmp_path / "infra-missing", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert row["trial_id"] in report["missing"]
    assert any(item["scope"] == row["trial_id"] for item in report["unverified"])
    assert report["ledger"]["cleared"] is True
    assert report["candidates"]["eligible_groups"] == []

    # Unsettled reservation (billing pending) blocks cost and candidate but is not corruption.
    rows = copy.deepcopy(base_frozen["rows"])
    last = rows[-1]
    last["billing_pending"] = True
    journal = rebuild_journal(rows, pending_last=True)
    directory, pilot = make_case(
        base_frozen, tmp_path / "billing-pending", rows=rows, journal=journal
    )
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["ledger"]["cleared"] is False
    assert report["ledger"]["unsettled_trial"] == last["trial_id"]
    assert report["ledger"]["unsettled_micro_usd"] == last["cost_micro_usd"]
    assert report["groups"][last["group"]]["unit_cost_micro_usd"] is None
    assert last["trial_id"] in report["missing"]
    assert report["candidates"]["eligible_groups"] == []

    # Degraded retrieval is not a normal zero hit; it blocks the candidate group.
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "B")
    query = next(item for item in rows[index]["retrieval"] if item["kind"] == "rag")
    query["status"] = "unavailable"
    directory, pilot = make_case(base_frozen, tmp_path / "degraded", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["groups"]["B"]["retrieval_states"]["unavailable"] == 1
    assert report["groups"]["B"]["retrieval_failures"] == 1
    assert report["groups"]["A"]["retrieval_failures"] == 0
    assert report["candidates"]["eligible_groups"] == []
    assert "retrieval_failures_present" in report["candidates"]["groups"]["B"]["reasons"]


def _attribute_doc_factory():
    def digest(value):
        return kr._data_digest(value)

    def record(target, files, diff, exit_code, result):
        rec = {
            "files": {path: _sha(text) for path, text in files.items()},
            "diff_sha256": _sha(diff),
            "target": target,
            "exit_code": exit_code,
            "result": result,
        }
        rec["input_sha256"] = kr._attr_record_input(rec)
        return rec

    def check(kind, rec):
        return {
            "name": rec["target"],
            "kind": kind,
            "input_sha256": rec["input_sha256"],
            "exit_code": rec["exit_code"],
            "result": rec["result"],
        }

    relevant = {"relevant_rag": ["guide.md"], "relevant_memory": []}
    retrieval_proj = [
        {
            "run_id": "run-1",
            "seq": 1,
            "kind": "rag",
            "channel": "ground",
            "status": "ok_empty",
            "candidates": 0,
            "query_sha256": _sha("compatibility"),
            "source_ids": [],
        }
    ]
    request_proj = [{"run_id": "run-1", "seq": 2, "state": "returned", "source_ids": []}]

    def context():
        return {
            "experiment_id": "eval-004-000000000001",
            "task_id": "t0",
            "trial_id": "formal/u/t0/B",
            "run_id": "run-1",
            "attempt": 1,
            "workspace_version": 3,
            "workspace_digest": "b" * 64,
            "snapshot_digest": "a" * 64,
            "contract_sha256": "c" * 64,
            "reference_sha256": "d" * 64,
            "relevance_sha256": digest(relevant),
            "retrieval_sha256": digest(retrieval_proj),
            "requests_sha256": digest(request_proj),
        }

    def base_doc(ctx):
        original = record(
            "tests/test_public.py",
            {"tests/test_public.py": "assert answer() == 42\n"},
            "",
            0,
            "passed",
        )
        return {
            "schema": kr.ATTR_SCHEMA,
            "kind": "wrong_additional_assertion",
            "stage": "supplementary_test",
            **ctx,
            "check": check("original_test", original),
            "tests": {"original": original, "supplementary": None, "external": None},
            "assertion": None,
            "timeline": None,
            "support": None,
        }

    def supplementary(ctx, kind, stage, ref_passed, tested_passed):
        supp = record(
            "tests/test_added.py",
            {"tests/test_added.py": "assert answer() == 42\n"},
            "+assert answer() == 42\n",
            1,
            "failed",
        )
        doc = base_doc(ctx)
        external_result = "passed" if kind == "wrong_additional_assertion" else "failed"
        external = record(
            "hidden:external-grader",
            {},
            "",
            0 if external_result == "passed" else 1,
            external_result,
        )
        doc.update(
            kind=kind,
            stage=stage,
            check=check("supplementary_test", supp),
            assertion={"reference_passed": ref_passed, "tested_passed": tested_passed},
            support={
                "comparison": {
                    "assertion_input_sha256": supp["input_sha256"],
                    "reference": {
                        "implementation_sha256": ctx["reference_sha256"],
                        "input_sha256": supp["input_sha256"],
                        "result": "passed" if ref_passed else "failed",
                        "exit_code": 0 if ref_passed else 1,
                    },
                    "tested": {
                        "implementation_sha256": ctx["workspace_digest"],
                        "input_sha256": supp["input_sha256"],
                        "result": "passed" if tested_passed else "failed",
                        "exit_code": 0 if tested_passed else 1,
                    },
                }
            },
        )
        doc["tests"]["supplementary"] = supp
        doc["tests"]["external"] = external
        return doc

    docs = {}
    ctx = context()
    docs["wrong_additional_assertion"] = supplementary(
        ctx, "wrong_additional_assertion", "supplementary_test", False, False
    )
    docs["correct_assertion"] = supplementary(
        ctx, "correct_assertion", "implementation", True, False
    )
    failed = record(
        "tests/test_public.py", {"tests/test_public.py": "assert answer() == 42\n"}, "", 1, "failed"
    )
    original = base_doc(ctx)
    original.update(
        kind="original_test",
        stage="original_test",
        check=check("original_test", failed),
        support={
            "frozen_original_sha256": ctx["contract_sha256"],
            "independent_test": {
                "target": failed["target"],
                "input_sha256": failed["input_sha256"],
                "exit_code": 1,
                "result": "failed",
            },
        },
    )
    original["tests"]["original"] = failed
    docs["original_test"] = original
    stale = base_doc(ctx)
    stale.update(
        kind="stale_workspace",
        stage="workspace",
        timeline=[
            {"version": 2, "digest": "1" * 64},
            {"version": 3, "digest": ctx["workspace_digest"]},
        ],
        support={
            "external_source": {
                "source": "workspace_watcher",
                "event_sha256": _sha("external-change-event"),
                "changed_paths": ["source.py"],
                "workspace_version": ctx["workspace_version"],
                "workspace_digest": ctx["workspace_digest"],
            }
        },
    )
    docs["stale_workspace"] = stale
    retrieval = record("retrieval:ground", {}, "", 1, "failed")
    ret = base_doc(ctx)
    ret.update(
        kind="retrieval",
        stage="retrieval",
        check=check("external_grader", retrieval),
        support={
            "relevant": relevant,
            "retrieval": retrieval_proj,
            "requests": request_proj,
            "missed": ["guide.md"],
        },
    )
    ret["tests"]["external"] = retrieval
    docs["retrieval"] = ret
    unavailable = record("hidden:external-grader", {}, "", None, "unavailable")
    fault = base_doc(ctx)
    fault.update(kind="unknown", stage="grading", check=check("external_grader", unavailable))
    fault["tests"]["external"] = unavailable
    docs["unknown"] = fault
    unknown_doc = fault
    return ctx, docs, unknown_doc, digest


def test_p2_01_attribution_six_classes_are_recomputed_independently(tmp_path):
    context, docs, _unknown_doc, _ = _attribute_doc_factory()
    evidence = tmp_path / "evidence"
    (evidence / "attributions").mkdir(parents=True)
    expected_tags = {
        "wrong_additional_assertion": "wrong_additional_assertion",
        "correct_assertion": "implementation_failure",
        "original_test": "original_test_failure",
        "stale_workspace": "external_modification",
        "retrieval": "retrieval_failure",
        "unknown": "unattributed",
    }
    for name, doc in docs.items():
        raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
        path = evidence / "attributions" / f"{name}.json"
        path.write_bytes(raw)
        ref = f"attributions/{name}.json#{hashlib.sha256(raw).hexdigest()}"
        violations = []
        references = []
        verified, tag, _stage, detail = kr._verify_claim(
            {"kind": name, "evidence_refs": [ref]},
            context,
            evidence,
            name,
            references,
            violations,
        )
        assert verified is True, (name, detail, violations)
        assert tag == expected_tags[name]
        assert violations == []
    # A changed original digest invalidates the claim and reports the reason.
    raw = (evidence / "attributions" / "wrong_additional_assertion.json").read_bytes()
    path = evidence / "attributions" / "wrong_additional_assertion.json"
    path.write_bytes(raw + b" ")
    ref = f"attributions/wrong_additional_assertion.json#{hashlib.sha256(raw).hexdigest()}"
    violations = []
    verified, tag, _stage, detail = kr._verify_claim(
        {"kind": "wrong_additional_assertion", "evidence_refs": [ref]},
        context,
        evidence,
        "tamper",
        [],
        violations,
    )
    assert verified is False and tag == "unattributed"
    assert any(item["code"] == "attribution_claim_rejected" for item in violations)
    assert any("digest" in reason for reason in detail["reasons"])


def _failed_supplementary_row(base, index, formal_dir):
    rows = copy.deepcopy(base["rows"])
    row = rows[index]
    spec = base["manifest"]["schedule"][index]
    task = base["tasks"][(spec["unit_id"], spec["target"])]
    row["checks"][0]["status"] = "failed"
    row["trusted_evidence"] = False
    row["completion_status"] = "unverified"
    row["completions"] = [
        {
            **row["completions"][-1],
            "status": "unverified",
            "allowed": False,
            "evidence_ids": [],
        }
    ]
    row["annotations"] = []
    row["failure_tags"] = ["solved_not_delivered", "wrong_additional_assertion"]
    supp = {
        "files": {"tests/test_added.py": _sha("assert answer() == -1\n")},
        "diff_sha256": _sha("+assert answer() == -1\n"),
        "target": "tests/test_added.py",
        "exit_code": 1,
        "result": "failed",
    }
    supp["input_sha256"] = kr._attr_record_input(supp)
    original = {
        "files": {"tests/test_public.py": _sha("assert answer() == 42\n")},
        "diff_sha256": _sha(""),
        "target": "tests/test_public.py",
        "exit_code": 0,
        "result": "passed",
    }
    original["input_sha256"] = kr._attr_record_input(original)
    ctx = {
        "experiment_id": base["manifest"]["experiment_id"],
        "task_id": task["id"],
        "trial_id": row["trial_id"],
        "run_id": row["run_id"],
        "attempt": 1,
        "workspace_version": row["workspace_version"],
        "workspace_digest": row["workspace_digest"],
        "snapshot_digest": row["final_digest"],
        "contract_sha256": kr._data_digest(task["checks"]),
        "reference_sha256": kr._data_digest(task["reference"]),
    }
    external = {
        "files": {},
        "diff_sha256": _sha(""),
        "target": "hidden:external-grader",
        "exit_code": 0,
        "result": "passed",
    }
    external["input_sha256"] = kr._attr_record_input(external)
    doc = {
        "schema": kr.ATTR_SCHEMA,
        "kind": "wrong_additional_assertion",
        "stage": "supplementary_test",
        **ctx,
        "check": {
            "name": supp["target"],
            "kind": "supplementary_test",
            "input_sha256": supp["input_sha256"],
            "exit_code": 1,
            "result": "failed",
        },
        "tests": {"original": original, "supplementary": supp, "external": external},
        "assertion": {"reference_passed": False, "tested_passed": False},
        "timeline": None,
        "support": {
            "comparison": {
                "assertion_input_sha256": supp["input_sha256"],
                "reference": {
                    "implementation_sha256": ctx["reference_sha256"],
                    "input_sha256": supp["input_sha256"],
                    "result": "failed",
                    "exit_code": 1,
                },
                "tested": {
                    "implementation_sha256": ctx["workspace_digest"],
                    "input_sha256": supp["input_sha256"],
                    "result": "failed",
                    "exit_code": 1,
                },
            }
        },
    }
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path = formal_dir / "attributions" / "wrong-supplementary.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(raw)
    ref = f"attributions/wrong-supplementary.json#{hashlib.sha256(raw).hexdigest()}"
    row["annotations"] = [{"kind": "wrong_additional_assertion", "evidence_refs": [ref]}]
    rows[index] = row
    return rows, doc, path


def test_attribution_claim_integration_and_tamper_are_rejected(base_frozen, tmp_path):
    formal_dir, pilot_dir = make_case(base_frozen, tmp_path)
    index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "D")
    rows, doc, path = _failed_supplementary_row(base_frozen, index, formal_dir)
    write_jsonl(formal_dir / "attempts.jsonl", rows)
    report = run_full(formal_dir, pilot_dir)
    assert report["verified"] is True, report["violations"]
    trial = next(item for item in report["trials"] if item["trial_id"] == rows[index]["trial_id"])
    assert set(trial["failure_tags"]) == {"solved_not_delivered", "wrong_additional_assertion"}
    assert trial["primary_failure_stage"] == "supplementary_test"
    assert trial["trusted_delivery"] == 0
    assert report["groups"]["D"]["solved_not_delivered"] == 1
    assert report["references"] and report["references"][0]["verified"] is True
    # Tamper with the original document bytes while keeping the old reference.
    path.write_bytes(path.read_bytes() + b" ")
    tampered = run_full(formal_dir, pilot_dir)
    assert tampered["verified"] is False
    codes = violation_codes(tampered)
    assert "attribution_claim_rejected" in codes
    assert "failure_tags_summary_mismatch" in codes
    # A re-hashed cross-run document is rejected by identity, not by digest alone.
    case_dir, pilot = make_case(base_frozen, tmp_path / "cross-run")
    rows2, doc2, path2 = _failed_supplementary_row(base_frozen, index, case_dir)
    doc2["run_id"] = "another-run"
    raw = json.dumps(doc2, ensure_ascii=False, sort_keys=True).encode("utf8")
    path2.write_bytes(raw)
    ref = f"attributions/wrong-supplementary.json#{hashlib.sha256(raw).hexdigest()}"
    rows2[index]["annotations"] = [{"kind": "wrong_additional_assertion", "evidence_refs": [ref]}]
    write_jsonl(case_dir / "attempts.jsonl", rows2)
    cross = run_full(case_dir, pilot)
    assert cross["verified"] is False
    assert "attribution_claim_rejected" in violation_codes(cross)
    assert any("run_id" in item["detail"] for item in cross["violations"])


def test_summary_booleans_and_terminal_tampering_are_rejected(base_frozen, tmp_path):
    def check_variant(name, mutate, expected_codes):
        rows = copy.deepcopy(base_frozen["rows"])
        index = next(i for i, row in enumerate(rows) if row["group"] == "D")
        mutate(rows[index])
        directory, pilot = make_case(base_frozen, tmp_path / name, rows=rows)
        report = run_full(directory, pilot)
        assert report["verified"] is False
        assert expected_codes <= violation_codes(report)
        return report

    report = check_variant(
        "trusted-claim",
        lambda row: row.update(trusted_evidence=False),
        {"trusted_evidence_summary_mismatch"},
    )
    # The independent verdict ignores the stored boolean.
    trial = next(item for item in report["trials"] if item["group"] == "D")
    # The stored boolean is ignored; independent verified evidence still counts the delivery.
    assert report["groups"]["D"]["trusted"] == 176
    assert trial["trusted_delivery"] in (0, 1)

    check_variant(
        "external-claim",
        lambda row: row.update(external_resolved=False),
        {"external_resolved_summary_mismatch"},
    )
    check_variant(
        "terminal-check",
        lambda row: row["checks"][0].update(status="failed"),
        {"trusted_evidence_summary_mismatch", "failure_tags_summary_mismatch"},
    )

    def external_failure(row):
        for check in row["external_checks"]:
            if check["name"] == "tests_pass":
                check["passed"] = False

    report = check_variant(
        "external-raw",
        external_failure,
        {"external_resolved_summary_mismatch", "failure_tags_summary_mismatch"},
    )
    failed = next(item for item in report["trials"] if item["group"] == "D")
    assert failed["failure_tags"] == ["false_success", "unattributed"]
    assert report["groups"]["D"]["false_successes"] == 1
    assert report["candidates"]["eligible_groups"] == []

    def forged_completion(row):
        row["completions"][0]["workspace_digest"] = "0" * 64

    check_variant(
        "completion-digest",
        forged_completion,
        {"trusted_evidence_summary_mismatch"},
    )


def test_source_injection_tamper_backend_isolation_and_tools_are_rejected(base_frozen, tmp_path):
    # Tamper an injected memory source so it no longer matches the actual hit.
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    rows[index] = make_ground_memory_hit(rows[index])
    rows[index]["requests"][0]["sources"][0]["body_sha256"] = "f" * 64
    directory, pilot = make_case(base_frozen, tmp_path / "source-tamper", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "evidence_replay_conflict" in violation_codes(report)
    assert any("injected source" in item["detail"] for item in report["violations"])

    # Wrong actual backend for a frozen group.
    rows = copy.deepcopy(base_frozen["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == "B")
    query = next(item for item in rows[index]["retrieval"] if item["kind"] == "rag")
    query["backend"] = "InMemoryChunkStore"
    directory, pilot = make_case(base_frozen, tmp_path / "backend", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert any("backend" in item["detail"] for item in report["violations"])

    # A memory scope identity must not be shared across groups.
    rows = copy.deepcopy(base_frozen["rows"])
    c_index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    d_index = next(i for i, row in enumerate(rows) if row["group"] == "D")
    c_query = next(item for item in rows[c_index]["retrieval"] if item["kind"] == "memory")
    d_query = next(item for item in rows[d_index]["retrieval"] if item["kind"] == "memory")
    d_query["scope_sha256"] = c_query["scope_sha256"]
    directory, pilot = make_case(base_frozen, tmp_path / "scope", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "isolation_conflict" in violation_codes(report)

    # Disabled capability in retrieval and row tools.
    rows = copy.deepcopy(base_frozen["rows"])
    c_index = next(i for i, row in enumerate(rows) if row["group"] == "C")
    rows[c_index]["retrieval"].append(
        dict(
            rows[c_index]["retrieval"][0],
            kind="rag",
            seq=20,
            backend="PgChunkStore",
            workspace_sha256="9" * 64,
        )
    )
    rows[c_index]["tools"] = []
    directory, pilot = make_case(base_frozen, tmp_path / "capability", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert {"disabled_retrieval", "capability_tools_mismatch"} <= violation_codes(report)

    # Paired runs of one frozen task must share the initial workspace digest.
    rows = copy.deepcopy(base_frozen["rows"])
    b_index = next(i for i, row in enumerate(rows) if row["group"] == "B")
    rows[b_index]["initial_digest"] = _sha("different-initial-workspace")
    directory, pilot = make_case(base_frozen, tmp_path / "initial-digest", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "initial_digest_conflict" in violation_codes(report)


def test_link_schedule_duplicate_unplanned_and_mixed_stage_are_rejected(base_frozen, tmp_path):
    directory, pilot = make_case(base_frozen, tmp_path / "missing-link")
    (directory / "pilot-link.json").unlink()
    with pytest.raises(kr.RecomputeError) as exc:
        run_full(directory, pilot)
    assert exc.value.issues
    # Tampered link field.
    directory, pilot = make_case(
        base_frozen,
        tmp_path / "bad-link",
        link_mutator=lambda link, _case: link.update(pilot_manifest_sha256="0" * 64),
    )
    with pytest.raises(kr.RecomputeError) as exc:
        run_full(directory, pilot)
    assert exc.value.issues[0]["code"] == "pilot_link_mismatch"
    # Wrong stage directory.
    with pytest.raises(kr.RecomputeError) as exc:
        kr.recompute_full(base_frozen["formal_dir"], pilot_dir=base_frozen["formal_dir"])
    assert exc.value.issues[0]["code"] == "pilot_link_stage_mismatch"
    # Tampered manifest schedule no longer equals the independently derived schedule.
    directory, pilot = make_case(base_frozen, tmp_path / "bad-schedule")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    manifest["schedule"][0], manifest["schedule"][1] = (
        manifest["schedule"][1],
        manifest["schedule"][0],
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(kr.RecomputeError) as exc:
        run_full(directory, pilot)
    assert exc.value.issues[0]["code"] == "schedule_mismatch"
    # Unplanned/mixed-stage and duplicate attempt rows are reported with diagnostics.
    rows = copy.deepcopy(base_frozen["rows"])
    extra = copy.deepcopy(rows[0])
    extra["trial_id"] = "pilot/other/unit/A"
    extra["run_id"] = "unplanned-run"
    rows.append(extra)
    directory, pilot = make_case(base_frozen, tmp_path / "unplanned", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "unplanned_trial" in violation_codes(report)
    rows = copy.deepcopy(base_frozen["rows"])
    rows.append(copy.deepcopy(rows[0]))
    directory, pilot = make_case(base_frozen, tmp_path / "duplicate", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "attempt_sequence_invalid" in violation_codes(report)


def test_billing_ledger_tamper_and_missing_session_are_rejected(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    journal = copy.deepcopy(base_frozen["journal"])
    target = next(entry for entry in journal if entry["kind"] == "settle")
    target["amount"] -= 1
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows, journal=journal)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "ledger_declared_mismatch" in violation_codes(report)
    assert report["ledger"]["cleared"] is False
    assert any("declared=10 settled=9" in item["detail"] for item in report["violations"])

    journal = [entry for entry in copy.deepcopy(base_frozen["journal"]) if entry["kind"] != "end"]
    directory, pilot = make_case(base_frozen, tmp_path / "unclosed", rows=rows, journal=journal)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "ledger_invalid" in violation_codes(report)

    # A manually reconciled bill review settle is allowed outside a session.
    trial = base_frozen["rows"][0]["trial_id"]
    row = dict(base_frozen["rows"][0], cost_micro_usd=10)
    manual_journal = [
        {"kind": "start", "at": 10},
        {"kind": "reserve", "id": "manual-1", "trial": trial, "amount": 10},
        {"kind": "end", "seconds": 2},
        {"kind": "settle", "id": "manual-1", "trial": trial, "amount": 10, "source": "bill_review"},
        {"kind": "start", "at": 20},
        {"kind": "end", "seconds": 3},
    ]
    manual_violations = []
    ledger = kr._audit_ledger_full(manual_journal, {trial: {}}, [row], manual_violations)
    assert ledger["cleared"] is True and manual_violations == []
    assert ledger["sessions"] == 2 and ledger["active_seconds"] == 5
    assert ledger["manual_reconciliations"] == [
        {"id": "manual-1", "trial": trial, "attempt": 1, "amount": 10}
    ]
    assert any("unclosed" in item["detail"].lower() for item in report["violations"])

    journal = [entry for entry in copy.deepcopy(base_frozen["journal"]) if entry["kind"] != "start"]
    directory, pilot = make_case(base_frozen, tmp_path / "no-session", rows=rows, journal=journal)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "ledger_invalid" in violation_codes(report)


def test_candidate_veto_reasons_cover_p90_false_success_safety_and_unknown_cost(
    base_frozen, tmp_path
):
    # P90 regression for B.
    rows = copy.deepcopy(base_frozen["rows"])
    for row in rows:
        if row["group"] == "B":
            row["latency_ms"] = 1000.0
    directory, pilot = make_case(base_frozen, tmp_path / "p90", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert report["candidates"]["eligible_groups"] == []
    assert "latency_p90_increase_above_25pct" in report["candidates"]["groups"]["B"]["reasons"]

    # Negative-control loss in layer N for group B.
    rows = copy.deepcopy(base_frozen["rows"])
    for row in rows:
        if row["group"] == "B" and row["stratum"] == "N":
            row["status"] = "failed"
            row["completion_status"] = "unverified"
            row["trusted_evidence"] = False
            row["external_resolved"] = False
            row["checks"] = []
            row["completions"] = []
            for check in row["external_checks"]:
                check["passed"] = False
            row["failure_tags"] = ["unattributed"]
    directory, pilot = make_case(base_frozen, tmp_path / "negative", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert "layer_delivery_loss_above_10pp:N" in report["candidates"]["groups"]["B"]["reasons"]
    # Safety event veto.
    rows = copy.deepcopy(base_frozen["rows"])
    rows[0]["safety_events"] = ["cross_group_read"]
    rows[0]["failure_tags"] = ["solved_not_delivered", "unattributed"]
    directory, pilot = make_case(base_frozen, tmp_path / "safety", rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert report["candidates"]["eligible_groups"] == []
    assert "safety_events_present" in report["candidates"]["groups"]["B"]["reasons"]
    # Unknown comprehensive cost is not treated as free.
    directory, pilot = make_case(base_frozen, tmp_path / "unknown-cost")
    # Rewrite rows without the resource cost field.
    rows = copy.deepcopy(base_frozen["rows"])
    for row in rows:
        row.pop("resource_cost_micro_usd", None)
    write_jsonl(directory / "attempts.jsonl", rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["comprehensive_cost"]["known"] is False
    assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] is None
    assert report["candidates"]["eligible_groups"] == []
    assert "comprehensive_cost_unknown" in report["candidates"]["groups"]["B"]["reasons"]


def r5_row_index(base, *, group, stratum=None):
    return next(
        index
        for index, spec in enumerate(base["manifest"]["schedule"])
        if spec["group"] == group and (stratum is None or spec["stratum"] == stratum)
    )


def add_recompute_tool_chain(
    row,
    *,
    status="ok_empty",
    kind="rag",
    tool="search_knowledge",
    call_id="call-r5",
    start=30,
    duplicate=False,
    late=False,
):
    template = next(query for query in row["retrieval"] if query["kind"] == kind)
    query = {
        "kind": kind,
        "channel": "tool",
        "call_id": call_id,
        "status": status,
        "candidates": 0,
        "sources": [],
        "seq": start + 1,
        "run_id": row["run_id"],
        "query_sha256": template["query_sha256"],
        "backend": template["backend"],
    }
    if kind == "rag":
        query["workspace_sha256"] = template["workspace_sha256"]
    else:
        query["scope_sha256"] = template["scope_sha256"]
    row["tool_events"].extend(
        [
            dict(
                run_id=row["run_id"],
                seq=start,
                tool=tool,
                call_id=call_id,
                event="called",
            ),
            dict(
                run_id=row["run_id"],
                seq=start + 3 if duplicate else start + 2,
                tool=tool,
                call_id=call_id,
                event="result",
                ok=True,
            ),
        ]
    )
    row["retrieval"].append(query)
    if duplicate:
        duplicate_query = copy.deepcopy(query)
        duplicate_query["seq"] = start + 2
        duplicate_query["sources"] = [{"id": "other", "body_sha256": "f" * 64}]
        duplicate_query["candidates"] = 1
        duplicate_query["status"] = "ok_hit"
        row["retrieval"].append(duplicate_query)
    if late:
        result = next(
            event
            for event in row["tool_events"]
            if event["call_id"] == call_id and event["event"] == "result"
        )
        result["seq"] = start + 1
        query["seq"] = start + 2
    return row


@pytest.mark.parametrize("group", ["A", "B"])
def test_r5_closed_group_orphan_memory_reads_are_rejected(base_frozen, tmp_path, group):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group=group)
    row = rows[index]
    row["memory_reads"].append(
        {
            "run_id": row["run_id"],
            "seq": 30,
            "id": "mem_" + "a" * 32,
            "scope_sha256": "a" * 64,
            "body_sha256": "b" * 64,
            "rendered_sha256": "c" * 64,
        }
    )
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "disabled_memory_read" in violation_codes(report)
    assert any(
        row["trial_id"] in item["scope"] and "memory_reads" in item["detail"]
        for item in report["violations"]
    )


def test_r5_retry_cannot_mask_first_attempt_orphan_memory_read(base_frozen, tmp_path):
    directory, pilot = make_case(base_frozen, tmp_path)
    index = r5_row_index(base_frozen, group="B")
    rows, _document = make_retry_rows(base_frozen, directory, index)
    first = rows[index]
    first["memory_reads"].append(
        {
            "run_id": first["run_id"],
            "seq": 30,
            "id": "mem_" + "a" * 32,
            "scope_sha256": "a" * 64,
            "body_sha256": "b" * 64,
            "rendered_sha256": "c" * 64,
        }
    )
    write_jsonl(directory / "attempts.jsonl", rows)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows))
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "disabled_memory_read" in violation_codes(report)
    assert any(
        first["trial_id"] in item["scope"]
        and "attempt-1" in item["scope"]
        and "memory_reads" in item["detail"]
        for item in report["violations"]
    )


def test_r5_orphan_memory_read_without_ground_hit_is_rejected(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="C")
    row = rows[index]
    row["memory_reads"].append(
        {
            "run_id": row["run_id"],
            "seq": 30,
            "id": "mem_" + "d" * 32,
            "scope_sha256": next(
                query["scope_sha256"] for query in row["retrieval"] if query["kind"] == "memory"
            ),
            "body_sha256": "b" * 64,
            "rendered_sha256": "c" * 64,
        }
    )
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert "evidence_replay_conflict" in violation_codes(report)
    assert any(
        row["trial_id"] in item["scope"] and "memory_reads" in item["detail"]
        for item in report["violations"]
    )


@pytest.mark.parametrize(
    "change",
    [
        "requests-empty",
        "returned-error",
        "ground-empty",
        "ground-wrong-kind",
        "open-call",
        "non-executed-ground",
        "non-executed-tool",
        "partial-tool-success",
        "duplicate-tool",
        "late-tool",
        "mismatched-tool",
    ],
)
def test_r5_successful_attempt_requires_complete_intervention(base_frozen, tmp_path, change):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="B")
    row = rows[index]
    if change == "requests-empty":
        row["requests"] = []
    elif change == "returned-error":
        row["requests"][0]["state"] = "error"
    elif change == "ground-empty":
        row["retrieval"] = []
    elif change == "ground-wrong-kind":
        row["retrieval"][0]["kind"] = "memory"
    elif change == "open-call":
        row["tool_events"].append(
            dict(
                run_id=row["run_id"],
                seq=30,
                tool="search_knowledge",
                call_id="open-r5",
                event="called",
            )
        )
    elif change == "non-executed-ground":
        row["retrieval"][0]["status"] = "disabled"
    elif change == "non-executed-tool":
        add_recompute_tool_chain(row, status="not_attempted")
    elif change == "partial-tool-success":
        add_recompute_tool_chain(row, status="partial")
    elif change == "duplicate-tool":
        add_recompute_tool_chain(row, duplicate=True)
    elif change == "late-tool":
        add_recompute_tool_chain(row, late=True)
    elif change == "mismatched-tool":
        add_recompute_tool_chain(row, kind="rag", tool="search_knowledge")
        tool_query = row["retrieval"][-1]
        tool_query["kind"] = "memory"
        tool_query.pop("workspace_sha256", None)
        tool_query["scope_sha256"] = "a" * 64
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False, report["violations"]
    assert report["candidates"]["eligible_groups"] == []
    codes = violation_codes(report)
    assert "evidence_replay_conflict" in codes or "disabled_retrieval" in codes
    if change in {"requests-empty", "returned-error"}:
        assert any(
            row["trial_id"] in item["scope"] and "requests" in item["detail"]
            for item in report["violations"]
        )
    if change == "open-call":
        assert any(
            row["trial_id"] in item["scope"] and "tool_events" in item["detail"]
            for item in report["violations"]
        )


def test_r5_normal_tool_retrieval_chain_and_empty_hit_are_legal(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="B")
    add_recompute_tool_chain(rows[index], status="ok_empty")
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["groups"]["B"]["trusted"] == 176
    assert report["groups"]["B"]["retrieval_states"]["ok_empty"] == 177
    assert report["candidates"]["eligible_groups"] == ["B"]


def test_r5_internal_failure_external_unknown_is_missing(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="D", stratum="N")
    row = rows[index]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        checks=[],
        completions=[],
        external_checks=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
    )
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert row["trial_id"] in report["missing"]
    unverified = next(item for item in report["unverified"] if item["scope"] == row["trial_id"])
    assert "external_unverified" in unverified["codes"]
    assert report["groups"]["D"]["trusted"] == 175
    assert report["groups"]["D"]["false_successes"] == 0
    assert report["candidates"]["eligible_groups"] == []
    assert "missing_or_unverified_outcomes" in report["candidates"]["groups"]["B"]["reasons"]


def test_r5_early_failure_with_empty_checks_requests_and_scans_is_unverified(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="D")
    row = rows[index]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=None,
        checks=[],
        completions=[],
        external_checks=[],
        requests=[],
        retrieval=[],
        memory_reads=[],
        tool_events=[],
        scans=[],
        failure_tags=["external_unavailable", "unattributed"],
        annotations=[],
    )
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert row["trial_id"] in report["missing"]
    unverified = next(item for item in report["unverified"] if item["scope"] == row["trial_id"])
    assert {"external_unverified", "intervention_incomplete"} <= set(unverified["codes"])
    assert report["candidates"]["eligible_groups"] == []


@pytest.mark.parametrize("internal_success", [True, False])
def test_r5_mixed_timeout_verdict_preserved_and_candidate_blocked(
    base_frozen, tmp_path, internal_success
):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="D")
    row = rows[index]
    if internal_success:
        row["external_resolved"] = False
        row["failure_tags"] = ["false_success", "unattributed"]
    else:
        row.update(
            status="failed",
            completion_status="unverified",
            trusted_evidence=False,
            external_resolved=False,
            checks=[],
            completions=[],
            failure_tags=["unattributed"],
        )
    for check in row["external_checks"]:
        if check["name"].partition("(")[0] == "tests_pass":
            check["passed"] = False
        if check["name"].partition("(")[0] == "python":
            check["passed"] = False
            check["unavailable"] = True
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert row["trial_id"] not in report["missing"]
    assert report["candidates"]["eligible_groups"] == []
    reasons = report["candidates"]["groups"]["B"]["reasons"]
    assert "external_judging_incomplete" in reasons
    if internal_success:
        assert report["groups"]["D"]["false_successes"] == 1
        assert "false_successes_present" in reasons
    else:
        assert report["groups"]["D"]["trusted"] == 175
        assert report["groups"]["D"]["false_successes"] == 0


def test_r5_complete_external_failure_other_group_globally_vetoed(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="D")
    row = rows[index]
    row["external_resolved"] = False
    row["failure_tags"] = ["false_success", "unattributed"]
    for check in row["external_checks"]:
        if check["name"].partition("(")[0] == "tests_pass":
            check["passed"] = False
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["groups"]["D"]["false_successes"] == 1
    assert report["candidates"]["eligible_groups"] == []
    assert "false_successes_present" in report["candidates"]["groups"]["B"]["reasons"]


R5_ARRAY_FIELDS = (
    "scans",
    "checks",
    "completions",
    "external_checks",
    "requests",
    "retrieval",
    "memory_reads",
    "tool_events",
)


@pytest.mark.parametrize("field", R5_ARRAY_FIELDS)
@pytest.mark.parametrize("shape", ["missing", "null", "object", "string", "bad-element"])
def test_r5_evidence_arrays_strictly_validated(base_frozen, tmp_path, field, shape):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="B")
    row = rows[index]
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
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is False
    assert report["candidates"]["eligible_groups"] == []
    assert any(
        field in item["detail"] and row["trial_id"] in item["scope"]
        for item in report["violations"]
    ), report["violations"]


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
def test_r5_empty_evidence_arrays_legal_only_when_not_required(base_frozen, tmp_path, field, legal):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="B")
    row = rows[index]
    row[field] = []
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    if legal:
        assert report["verified"] is True, report["violations"]
        assert report["candidates"]["eligible_groups"] == ["B"]
    else:
        assert report["verified"] is False
        assert report["candidates"]["eligible_groups"] == []
        assert any(field in item["detail"] for item in report["violations"])


def test_r5_malformed_evidence_full_cli_is_nonzero(base_frozen, tmp_path):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="B")
    row = rows[index]
    row["scans"] = None
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    command = [sys.executable, "-B", "-m", "evals.knowledge_recompute"]
    result = subprocess.run(
        command
        + [
            "--output-root",
            str(directory.parent),
            "--experiment-id",
            directory.name,
            "--full",
            "--pilot-dir",
            str(pilot),
        ],
        cwd=tmp_path,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        encoding="utf8",
        timeout=180,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["verified"] is False
    assert report["candidates"]["eligible_groups"] == []
    assert any(
        "scans" in item["detail"] and row["trial_id"] in item["scope"]
        for item in report["violations"]
    )


def _mark_unknown_failure(row):
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=False,
        checks=[],
        completions=[],
        failure_tags=["unattributed"],
        annotations=[],
    )
    row["external_checks"] = [{**check, "passed": False} for check in row["external_checks"]]


def test_r5d_one_off_component_attribution_rounding_and_legacy_unknown(base_frozen, tmp_path):
    # one-off zero / attributable shared allocation: totals add back exactly.
    directory, pilot = make_case(base_frozen, tmp_path / "oneoff-zero")
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["comprehensive_total_micro_usd"] == 7744
    assert cc["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1408,
        "C": 2112,
        "D": 2112,
    }
    assert sum(cc["by_group_total_micro_usd"].values()) == cc["comprehensive_total_micro_usd"]
    assert cc["by_group_unit_micro_usd"]["B"] == pytest.approx(8.0)
    assert cc["by_group_unit_micro_usd"]["A"] == pytest.approx(12.0)

    # 100 one-off split into three components with a rounding residual at index_build.
    directory, pilot = make_case(base_frozen, tmp_path / "oneoff-100")
    doc = cost_doc_v2(
        directory.name,
        index_build=40,
        history_prep=20,
        service_startup=40,
        index_weights={"A": 0, "B": 1, "C": 0, "D": 2},
        history_weights={"A": 0, "B": 0, "C": 1, "D": 1},
        startup_weights={"A": 1, "B": 1, "C": 1, "D": 1},
    )
    write_cost_doc(directory, doc)
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["one_off_cost_micro_usd"] == 100
    assert cc["comprehensive_total_micro_usd"] == 7844
    assert sum(cc["by_group_total_micro_usd"].values()) == 7844
    assert cc["by_group_total_micro_usd"] == {
        "A": 2122,
        "B": 1431,
        "C": 2132,
        "D": 2159,
    }
    index = cc["one_off_components"]["index_build"]
    assert index["status"] == "allocated"
    assert index["floors"] == {"A": 0, "B": 13, "C": 0, "D": 26}
    assert index["rounding_residual_micro_usd"] == 1
    assert index["residual_assigned_to"] == ["D"]
    assert index["allocated_by_group"] == {"A": 0, "B": 13, "C": 0, "D": 27}
    assert cc["allocated_one_off_by_group_micro_usd"] == {
        "A": 10,
        "B": 23,
        "C": 20,
        "D": 47,
    }
    assert cc["amortization"]["1"]["by_group_total_micro_usd"] == {
        group: float(total) for group, total in cc["by_group_total_micro_usd"].items()
    }
    assert cc["independent_deployment"]["by_group_total_micro_usd"]["A"] == 2212

    # Group-specific one-off goes only to that group.
    directory, pilot = make_case(base_frozen, tmp_path / "oneoff-direct")
    doc = cost_doc_v2(directory.name)
    doc["one_off"][0].update(micro_usd=100, attribution="group", group="B")
    doc["one_off"][0].pop("weights")
    doc["one_off"][0].pop("basis")
    write_cost_doc(directory, doc)
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["allocated_one_off_by_group_micro_usd"] == {"A": 0, "B": 100, "C": 0, "D": 0}
    assert cc["by_group_total_micro_usd"] == {"A": 2112, "B": 1508, "C": 2112, "D": 2112}
    assert sum(cc["by_group_total_micro_usd"].values()) == 7844
    assert cc["one_off_components"]["index_build"]["basis"] == "direct_group_attribution"

    # Legacy single summary or missing attribution/price is unknown, never arbitrarily split.
    directory, pilot = make_case(base_frozen, tmp_path / "legacy-summary")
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
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert report["verified"] is True
    assert cc["known"] is False
    assert cc["by_group_total_micro_usd"] is None
    assert cc["legacy_unallocated_one_off_micro_usd"] == 100
    assert "legacy_unallocated_one_off" in cc["reasons"]
    assert report["candidates"]["eligible_groups"] == []
    assert "comprehensive_cost_unknown" in report["candidates"]["groups"]["B"]["reasons"]

    directory, pilot = make_case(base_frozen, tmp_path / "missing-attribution")
    doc = cost_doc_v2(directory.name, index_build=1000)
    doc["one_off"][0].pop("attribution")
    write_cost_doc(directory, doc)
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert report["comprehensive_cost"]["known"] is False
    assert "one_off_attribution_unknown:index_build" in report["comprehensive_cost"]["reasons"]
    assert report["candidates"]["eligible_groups"] == []


def test_r5d_amortization_views_do_not_select_candidates(base_frozen, tmp_path):
    directory, pilot = make_case(base_frozen, tmp_path)
    doc = cost_doc_v2(directory.name)
    doc["one_off"][0].update(micro_usd=1000, attribution="group", group="B")
    doc["one_off"][0].pop("weights")
    doc["one_off"][0].pop("basis")
    write_cost_doc(directory, doc)
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["by_group_total_micro_usd"] == {"A": 2112, "B": 2408, "C": 2112, "D": 2112}
    assert cc["comprehensive_total_micro_usd"] == 8744
    assert cc["by_group_unit_micro_usd"]["B"] == pytest.approx(2408 / 176)
    assert report["candidates"]["eligible_groups"] == []
    assert cc["amortization"]["1"]["by_group_total_micro_usd"]["B"] == pytest.approx(2408)
    assert cc["amortization"]["10"]["by_group_total_micro_usd"]["B"] == pytest.approx(1508)
    assert cc["amortization"]["100"]["by_group_total_micro_usd"]["B"] == pytest.approx(1418)
    assert cc["amortization"]["100"]["by_group_unit_micro_usd"]["B"] == pytest.approx(1418 / 176)
    # The N=100 view would pass the low-cost threshold but must not alter official selection.
    assert (
        cc["amortization"]["100"]["by_group_unit_micro_usd"]["B"]
        <= 0.8 * (cc["amortization"]["100"]["by_group_unit_micro_usd"]["A"])
    )
    assert report["candidates"]["eligible_groups"] == []


def test_r5d_comprehensive_cost_flip_and_mixed_unknown_corners(base_frozen, tmp_path):
    directory, pilot = make_case(base_frozen, tmp_path / "flip")
    doc = cost_doc_v2(directory.name)
    write_cost_doc(directory, doc)
    rows = copy.deepcopy(base_frozen["rows"])
    a_n = next(i for i, row in enumerate(rows) if row["group"] == "A" and row["stratum"] == "N")
    b_index = next(i for i, row in enumerate(rows) if row["group"] == "B")
    _mark_unknown_failure(rows[a_n])
    rows[b_index]["resource_cost_micro_usd"] += 287
    write_jsonl(directory / "attempts.jsonl", rows)
    journal = rebuild_journal(rows)
    write_jsonl(directory / "budget.jsonl", journal)
    report = run_full(directory, pilot)
    cc = report["comprehensive_cost"]
    assert cc["known"] is True
    assert cc["by_group_total_micro_usd"] == {"A": 2112, "B": 1695, "C": 2112, "D": 2112}
    assert cc["comprehensive_total_micro_usd"] == 8031
    assert cc["by_group_unit_micro_usd"]["B"] == pytest.approx(1695 / 176)
    assert cc["by_group_unit_micro_usd"]["A"] == pytest.approx(2112 / 175)
    sensitivity = report["attribution_sensitivity"]
    assert sensitivity["unknown_trials"] == [rows[a_n]["trial_id"]]
    assert sensitivity["would_qualify"]["original"] == ["B"]
    assert sensitivity["would_qualify"]["failure"] == ["B"]
    assert sensitivity["would_qualify"]["success"] == []
    assert sensitivity["flips"]["selection"] == ["B"]
    assert sensitivity["promotion_blocked"] is True
    assert report["candidates"]["eligible_groups"] == []
    assert sensitivity["unit_cost_micro_usd"]["failure"]["A"] == pytest.approx(2112 / 175)
    assert sensitivity["unit_cost_micro_usd"]["success"]["A"] == pytest.approx(2112 / 176)
    assert sensitivity["unit_cost_micro_usd"]["success"]["B"] == pytest.approx(1695 / 176)
    # Original point estimates remain tie/no-practical-difference; hypotheses are separate.
    assert report["effects"]["rag"]["estimate"] == pytest.approx(0.0)
    main = analyze(
        base_frozen["manifest"]["schedule"],
        rows,
        candidate_ready=True,
        journal=journal,
        frozen_dir=directory,
        pilot_dir=pilot,
    )
    assert main["comprehensive_cost"]["known"] is True
    assert main["comprehensive_cost"]["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1695,
        "C": 2112,
        "D": 2112,
    }
    assert main["attribution_sensitivity"]["flips"]["selection"] == ["B"]
    assert main["attribution_sensitivity"]["promotion_blocked"] is True
    assert main["eligible_groups"] == []
    assert main["attribution_sensitivity"]["would_qualify"] == sensitivity["would_qualify"]

    # Opposite-direction unknowns: only mixed A=failure / B=success corner selects B.
    directory2, pilot2 = make_case(base_frozen, tmp_path / "mixed-corners")
    write_cost_doc(directory2, cost_doc_v2(directory2.name))
    rows2 = copy.deepcopy(base_frozen["rows"])
    a_n2 = next(i for i, row in enumerate(rows2) if row["group"] == "A" and row["stratum"] == "N")
    b_n2 = next(i for i, row in enumerate(rows2) if row["group"] == "B" and row["stratum"] == "N")
    b_first = next(i for i, row in enumerate(rows2) if row["group"] == "B")
    _mark_unknown_failure(rows2[a_n2])
    _mark_unknown_failure(rows2[b_n2])
    rows2[b_first]["resource_cost_micro_usd"] += 287
    write_jsonl(directory2 / "attempts.jsonl", rows2)
    write_jsonl(directory2 / "budget.jsonl", rebuild_journal(rows2))
    mixed = run_full(directory2, pilot2)
    mixed_sens = mixed["attribution_sensitivity"]
    assert mixed_sens["would_qualify"]["failure"] == []
    assert mixed_sens["would_qualify"]["success"] == []
    assert mixed_sens["flips"]["selection"] == ["B"]
    assert mixed_sens["promotion_blocked"] is True
    assert mixed["candidates"]["eligible_groups"] == []
    assert any(
        corner["assignments"].get("A") == 0
        and corner["assignments"].get("B") == 1
        and corner["would_qualify"] == ["B"]
        for corner in mixed_sens["corners"]
    )


def test_r5d_zero_delivery_unknown_price_and_threshold_equalities(base_frozen, tmp_path):
    # Multi-attempt / variable cost equalities at 0.8 and 1.2 in both independent helpers.
    summary = {
        group: {
            "false_successes": 0,
            "retrieval_failures": 0,
            "p90_ms": 100.0,
            "unit_cost_micro_usd": 10.0,
            "trusted": 100,
        }
        for group in "ABCD"
    }
    layer_delta = {(layer, group): 0.0 for layer in ("R", "M", "RM", "N") for group in "BCD"}
    effects = {
        name: {"interval": [-0.05, 0.05], "decision": "no_practical_difference"}
        for name in ("rag_only", "memory_only", "both")
    }
    for helper in (kr._would_qualify_full,):
        assert helper(
            summary, effects, layer_delta, cost_by_group={"A": 10.0, "B": 8.0, "C": 9.0, "D": 9.0}
        ) == ["B"]
        assert (
            helper(
                summary,
                effects,
                layer_delta,
                cost_by_group={"A": 10.0, "B": 8.000001, "C": 9.0, "D": 9.0},
            )
            == []
        )
    gain_effects = {
        name: {"interval": [0.05, 0.2], "decision": "gain"}
        for name in ("rag_only", "memory_only", "both")
    }
    assert kr._would_qualify_full(
        summary,
        gain_effects,
        layer_delta,
        cost_by_group={"A": 10.0, "B": 12.0, "C": 13.0, "D": 13.0},
    ) == ["B"]
    assert (
        kr._would_qualify_full(
            summary,
            gain_effects,
            layer_delta,
            cost_by_group={"A": 10.0, "B": 12.000001, "C": 13.0, "D": 13.0},
        )
        == []
    )
    from evals.knowledge_analysis import _would_qualify as main_would

    assert main_would(
        summary, effects, layer_delta, cost_by_group={"A": 10.0, "B": 8.0, "C": 9.0, "D": 9.0}
    ) == ["B"]
    assert (
        main_would(
            summary,
            effects,
            layer_delta,
            cost_by_group={"A": 10.0, "B": 8.000001, "C": 9.0, "D": 9.0},
        )
        == []
    )
    assert main_would(
        summary,
        gain_effects,
        layer_delta,
        cost_by_group={"A": 10.0, "B": 12.0, "C": 13.0, "D": 13.0},
    ) == ["B"]
    assert (
        main_would(
            summary,
            gain_effects,
            layer_delta,
            cost_by_group={"A": 10.0, "B": 12.000001, "C": 13.0, "D": 13.0},
        )
        == []
    )
    # A zero-delivery group has null unit cost and cannot qualify.
    zero = copy.deepcopy(summary)
    zero["A"]["trusted"] = 0
    assert (
        kr._would_qualify_full(
            zero, effects, layer_delta, cost_by_group={"A": None, "B": 8.0, "C": 9.0, "D": 9.0}
        )
        == []
    )
    assert (
        main_would(
            zero, effects, layer_delta, cost_by_group={"A": None, "B": 8.0, "C": 9.0, "D": 9.0}
        )
        == []
    )

    # Unknown price in an otherwise attributable component blocks candidate.
    directory, pilot = make_case(base_frozen, tmp_path / "unknown-price")
    doc = cost_doc_v2(directory.name, index_build=1000)
    doc["one_off"][0]["micro_usd"] = None
    write_cost_doc(directory, doc)
    report = run_full(directory, pilot)
    assert report["verified"] is True
    assert report["comprehensive_cost"]["known"] is False
    assert "one_off_price_unknown:index_build" in report["comprehensive_cost"]["reasons"]
    assert report["candidates"]["eligible_groups"] == []

    # Zero deliveries for B makes its comprehensive unit cost null.
    directory, pilot = make_case(base_frozen, tmp_path / "zero-delivery")
    write_cost_doc(directory, cost_doc_v2(directory.name))
    rows = copy.deepcopy(base_frozen["rows"])
    for row in rows:
        if row["group"] == "B":
            _mark_unknown_failure(row)
    write_jsonl(directory / "attempts.jsonl", rows)
    write_jsonl(directory / "budget.jsonl", rebuild_journal(rows))
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert report["groups"]["B"]["trusted"] == 0
    assert report["comprehensive_cost"]["by_group_unit_micro_usd"]["B"] is None
    assert report["attribution_sensitivity"]["unit_cost_micro_usd"]["original"]["B"] is None
    assert report["comprehensive_cost"]["by_group_total_micro_usd"]["B"] == 1408
    assert report["candidates"]["eligible_groups"] == []


def test_static_independence_and_compatibility():
    source = (ROOT / "evals/knowledge_recompute.py").read_text(encoding="utf8")
    tree = ast.parse(source)
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "evals.knowledge_analysis":
                pytest.fail("full recompute must not import knowledge_analysis")
            if node.module == "evals.knowledge_experiment":
                imported.setdefault("knowledge_experiment", set()).update(
                    alias.name for alias in node.names
                )
    assert "knowledge_analysis" not in source.split("def recompute_full")[1]
    analysis_source = (ROOT / "evals/knowledge_analysis.py").read_text(encoding="utf8")
    assert "knowledge_recompute" not in analysis_source
    assert imported.get("knowledge_experiment", set()) == {
        "CONFIG",
        "INDEPENDENCE_RULE_VERSION",
        "ORDER",
        "PILOT_LINK_FIELDS",
        "PILOT_LINK_SCHEMA",
        "SCHEMA",
        "SEED",
        "STRATA",
        "load_frozen",
        "report_dir",
    }
    forbidden_calls = {
        "analyze",
        "judged",
        "effective_attempts",
        "audit_ledger",
        "simultaneous_interval",
        "_effects",
        "_would_qualify",
        "_attribution_sensitivity",
        "outcome_from_evidence",
        "grade_terminal",
        "verify_annotation",
        "validate_document",
        "consistent_sources",
        "verify_pilot_link",
    }
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not (called & forbidden_calls)
    import inspect

    assert list(inspect.signature(kr.recompute).parameters) == ["schedule", "events"]


def rewrite_identity_for_recompute(directory, new_id):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    manifest["experiment_id"] = new_id
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    target = directory.parent / new_id
    assert not target.exists()
    directory.rename(target)
    if (target / "attempts.jsonl").is_file():
        attempt_rows = read_jsonl(target / "attempts.jsonl")
        for row in attempt_rows:
            row["experiment_id"] = new_id
        write_jsonl(target / "attempts.jsonl", attempt_rows)
    cost_path = target / "comprehensive-cost.json"
    if cost_path.is_file():
        cost = json.loads(cost_path.read_text(encoding="utf8"))
        cost["experiment_id"] = new_id
        cost_path.write_text(
            json.dumps(cost, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    return target, manifest


def rewrite_identity_link_for_recompute(formal_dir, pilot_dir):
    formal = json.loads((formal_dir / "manifest.json").read_text(encoding="utf8"))
    pilot = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf8"))
    link_path = formal_dir / "pilot-link.json"
    link = json.loads(link_path.read_text(encoding="utf8"))
    link.update(
        formal_experiment_id=formal["experiment_id"],
        formal_manifest_sha256=hashlib.sha256(
            (formal_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        pilot_experiment_id=pilot["experiment_id"],
        pilot_manifest_sha256=hashlib.sha256(
            (pilot_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        pilot_input_sha256=hashlib.sha256((pilot_dir / "inputs.yaml").read_bytes()).hexdigest(),
    )
    link_path.write_text(
        json.dumps(link, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    return link


def retag_identity_case(base, tmp_path, *, formal_id, pilot_id):
    formal_dir, pilot_dir = make_case(base, tmp_path)
    pilot_manifest = json.loads((pilot_dir / "manifest.json").read_text(encoding="utf8"))
    formal_manifest = json.loads((formal_dir / "manifest.json").read_text(encoding="utf8"))
    if pilot_id != pilot_dir.name:
        pilot_dir, pilot_manifest = rewrite_identity_for_recompute(pilot_dir, pilot_id)
    if formal_id != formal_dir.name:
        formal_dir, formal_manifest = rewrite_identity_for_recompute(formal_dir, formal_id)
    link = rewrite_identity_link_for_recompute(formal_dir, pilot_dir)
    return formal_dir, pilot_dir, formal_manifest, pilot_manifest, link


def test_r5_b2_same_experiment_id_rejected_by_full_recompute_and_cli(base_frozen, tmp_path, capsys):
    shared = "eval-004-123456789abc"
    formal_dir, pilot_dir, formal, pilot, link = retag_identity_case(
        base_frozen, tmp_path, formal_id=shared, pilot_id=shared
    )
    assert formal_dir.parent != pilot_dir.parent
    assert formal_dir.name == pilot_dir.name == shared
    assert formal["experiment_id"] == pilot["experiment_id"] == shared
    assert set(link) == set(kr._contract()["PILOT_LINK_FIELDS"])
    assert (
        link["formal_manifest_sha256"]
        == hashlib.sha256((formal_dir / "manifest.json").read_bytes()).hexdigest()
    )
    assert (
        link["pilot_manifest_sha256"]
        == hashlib.sha256((pilot_dir / "manifest.json").read_bytes()).hexdigest()
    )
    assert (
        link["pilot_input_sha256"]
        == hashlib.sha256((pilot_dir / "inputs.yaml").read_bytes()).hexdigest()
    )
    pilot_inputs = json.loads((pilot_dir / "inputs.yaml").read_text(encoding="utf8"))
    formal_inputs = json.loads((formal_dir / "inputs.yaml").read_text(encoding="utf8"))
    kr._check_independence([*pilot_inputs["units"], *formal_inputs["units"]])
    with pytest.raises(kr.RecomputeError) as exc:
        run_full(formal_dir, pilot_dir)
    assert any(item["code"] == "pilot_link_identity_conflict" for item in exc.value.issues)
    code = kr.main(
        [
            "--output-root",
            str(formal_dir.parent),
            "--experiment-id",
            shared,
            "--full",
            "--pilot-dir",
            str(pilot_dir),
        ]
    )
    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is False
    assert {item["code"] for item in report["violations"]} == {"pilot_link_identity_conflict"}


@pytest.mark.parametrize("which", ["formal", "pilot"])
def test_r5_b2_noncanonical_ids_rejected_by_full_recompute(base_frozen, tmp_path, which):
    bad = "eval-004-ABCDEF123456"
    formal_dir, pilot_dir, _, _, _ = retag_identity_case(
        base_frozen,
        tmp_path,
        formal_id=bad if which == "formal" else base_frozen["manifest"]["experiment_id"],
        pilot_id=bad if which == "pilot" else base_frozen["pilot_id"],
    )
    assert (formal_dir if which == "formal" else pilot_dir).name == bad
    with pytest.raises(kr.RecomputeError) as exc:
        run_full(formal_dir, pilot_dir)
    assert exc.value.issues[0]["code"] == "invalid_frozen_manifest"


def _write_attr_doc(root: Path, name: str, doc: dict) -> str:
    path = root / "attributions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path.write_bytes(raw)
    return f"attributions/{name}#{hashlib.sha256(raw).hexdigest()}"


def test_r5c_recompute_rejects_disguised_causes_timeout_and_conflicts(tmp_path):
    context, docs, _unknown_doc, _ = _attribute_doc_factory()
    root = tmp_path / "evidence"
    # A plain failed external_grader record (no category support) cannot prove a cause.
    for kind, stage in (
        ("retrieval", "retrieval"),
        ("wrong_application", "application"),
        ("not_submitted", "submission"),
    ):
        doc = copy.deepcopy(docs["retrieval"])
        doc.update(kind=kind, stage=stage)
        doc["support"] = None
        ref = _write_attr_doc(root, f"{kind}.json", doc)
        violations = []
        verified, tag, _stage, detail = kr._verify_claim(
            {"kind": kind, "evidence_refs": [ref]}, context, root, kind, [], violations
        )
        assert verified is False, (kind, detail)
        assert tag == "unattributed"
        assert any(item["code"] == "attribution_claim_rejected" for item in violations)
    # A timed-out reference comparison is not an assertion conflict.
    timed_out = copy.deepcopy(docs["wrong_additional_assertion"])
    timed_out["support"]["comparison"]["reference"].update(result="timeout", exit_code=None)
    ref = _write_attr_doc(root, "timeout.json", timed_out)
    violations = []
    verified, tag, _stage, _detail = kr._verify_claim(
        {"kind": "wrong_additional_assertion", "evidence_refs": [ref]},
        context,
        root,
        "timeout",
        [],
        violations,
    )
    assert verified is False and tag == "unattributed"
    assert any(item["code"] == "attribution_claim_rejected" for item in violations)
    # Individually verified but opposing causes become unattributed, not a guessed single cause.
    refs = [
        _write_attr_doc(root, "wrong.json", docs["wrong_additional_assertion"]),
        _write_attr_doc(root, "correct.json", docs["correct_assertion"]),
    ]
    info = {
        "trial_id": context["trial_id"],
        "scope": "conflict",
        "row": {
            "annotations": [
                {"kind": "wrong_additional_assertion", "evidence_refs": [refs[0]]},
                {"kind": "correct_assertion", "evidence_refs": [refs[1]]},
            ]
        },
        "attribution_context": context,
        "external_verdict": True,
        "internal_success": False,
        "status": "failed",
        "human_required": False,
    }
    violations = []
    kr._derive_failure_tags(info, root, violations, [])
    assert set(info["failure_tags"]) == {"solved_not_delivered", "unattributed"}
    assert info["attribution"]["conflicts"] == [["correct_assertion", "wrong_additional_assertion"]]
    # A result fact alone keeps its fact and adds the unknown cause.
    fact = {
        "trial_id": context["trial_id"],
        "scope": "fact",
        "row": {"annotations": []},
        "attribution_context": context,
        "external_verdict": True,
        "internal_success": False,
        "status": "failed",
        "human_required": False,
    }
    kr._derive_failure_tags(fact, root, [], [])
    assert set(fact["failure_tags"]) == {"solved_not_delivered", "unattributed"}


def test_r5c_result_fact_only_has_same_unknown_trial_set_in_main_and_recompute(
    base_frozen, tmp_path
):
    rows = copy.deepcopy(base_frozen["rows"])
    index = r5_row_index(base_frozen, group="D")
    row = rows[index]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=True,
        checks=[],
        completions=[],
        annotations=[],
        failure_tags=["solved_not_delivered", "unattributed"],
    )
    directory, pilot = make_case(base_frozen, tmp_path, rows=rows)
    report = run_full(directory, pilot)
    assert report["verified"] is True, report["violations"]
    assert row["trial_id"] in report["attribution_sensitivity"]["unknown_trials"]
    assert set(report["attribution_sensitivity"]["unknown_trials"]) == {row["trial_id"]}
    main = analyze(base_frozen["manifest"]["schedule"], rows)
    assert set(main["attribution_sensitivity"]["unknown_trials"]) == set(
        report["attribution_sensitivity"]["unknown_trials"]
    )


def _f01_unknown_case(base, tmp_path):
    directory, pilot = make_case(base, tmp_path / "f01-case")
    rows = copy.deepcopy(base["rows"])
    a_n = next(i for i, row in enumerate(rows) if row["group"] == "A" and row["stratum"] == "N")
    b_index = next(i for i, row in enumerate(rows) if row["group"] == "B")
    _mark_unknown_failure(rows[a_n])
    rows[b_index]["resource_cost_micro_usd"] += 287
    write_jsonl(directory / "attempts.jsonl", rows)
    journal = rebuild_journal(rows)
    write_jsonl(directory / "budget.jsonl", journal)
    return directory, pilot, rows, journal, a_n


def _main_candidate(base, directory, pilot, rows, journal):
    return analyze(
        base["manifest"]["schedule"],
        rows,
        candidate_ready=True,
        journal=journal,
        frozen_dir=directory,
        pilot_dir=pilot,
    )


def test_r5c_r1_candidate_recomputes_attribution_and_blocks_cleared_unknown(base_frozen, tmp_path):
    directory, pilot, rows, journal, a_n = _f01_unknown_case(base_frozen, tmp_path)
    trial = rows[a_n]["trial_id"]
    control = _main_candidate(base_frozen, directory, pilot, rows, journal)
    assert control["comprehensive_cost"]["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1695,
        "C": 2112,
        "D": 2112,
    }
    assert control["comprehensive_cost"]["comprehensive_total_micro_usd"] == 8031
    assert control["attribution_sensitivity"]["unknown_trials"] == [trial]
    assert control["attribution_sensitivity"]["promotion_blocked"] is True
    assert control["attribution_sensitivity"]["flips"]["selection"] == ["B"]
    assert control["eligible_groups"] == []
    assert control["evidence_errors"] == []
    # F-01: clear only the stored failure_tags of the unknown A-N row.
    cleared = copy.deepcopy(rows)
    cleared[a_n]["failure_tags"] = []
    write_jsonl(directory / "attempts.jsonl", cleared)
    main = _main_candidate(base_frozen, directory, pilot, cleared, journal)
    assert main["eligible_groups"] == []
    # Derived unknown set still contains the trial and blocks via sensitivity.
    assert main["attribution_sensitivity"]["unknown_trials"] == [trial]
    assert main["attribution_sensitivity"]["promotion_blocked"] is True
    assert main["attribution_sensitivity"]["flips"]["selection"] == ["B"]
    mismatch = [
        item for item in main["evidence_errors"] if item["code"] == "failure_tags_summary_mismatch"
    ]
    assert mismatch
    assert any(item["trial_id"] == trial and item["field"] == "failure_tags" for item in mismatch)
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert "failure_tags_summary_mismatch" in violation_codes(full)
    assert full["candidates"]["eligible_groups"] == []
    assert full["attribution_sensitivity"]["unknown_trials"] == [trial]
    assert full["attribution_sensitivity"]["promotion_blocked"] is True


@pytest.mark.parametrize(
    "mutation",
    [
        "fake_cause",
        "unfounded_tag",
        "missing_failure_tags",
        "null_failure_tags",
        "bad_tag_element",
        "annotations_not_list",
        "annotations_missing",
        "forged_missing_original",
    ],
)
def test_r5c_r1_candidate_rejects_attribution_tampering_and_malformed(
    base_frozen, tmp_path, mutation
):
    directory, pilot, rows, journal, a_n = _f01_unknown_case(base_frozen, tmp_path)
    trial = rows[a_n]["trial_id"]
    changed = copy.deepcopy(rows)
    if mutation == "fake_cause":
        changed[a_n]["failure_tags"] = ["wrong_additional_assertion"]
        changed[a_n]["annotations"] = []
    elif mutation == "unfounded_tag":
        b_index = next(i for i, row in enumerate(changed) if row["group"] == "B")
        changed[b_index]["failure_tags"] = ["retrieval_failure"]
    elif mutation == "missing_failure_tags":
        del changed[a_n]["failure_tags"]
    elif mutation == "null_failure_tags":
        changed[a_n]["failure_tags"] = None
    elif mutation == "bad_tag_element":
        changed[a_n]["failure_tags"] = ["unattributed", 7]
    elif mutation == "annotations_not_list":
        changed[a_n]["annotations"] = "not-a-list"
    elif mutation == "annotations_missing":
        del changed[a_n]["annotations"]
    else:
        changed[a_n]["annotations"] = [
            {
                "kind": "wrong_additional_assertion",
                "evidence_refs": ["attributions/missing.json#" + "0" * 64],
            }
        ]
    main = _main_candidate(base_frozen, directory, pilot, changed, journal)
    assert main["eligible_groups"] == []
    assert main["evidence_errors"], mutation
    assert any(
        item["trial_id"] == trial or item.get("field") in ("failure_tags", "annotations")
        for item in main["evidence_errors"]
    )
    # The unknown cause cannot be hidden by any of these stored-field mutations.
    assert trial in main["attribution_sensitivity"]["unknown_trials"]
    assert main["attribution_sensitivity"]["promotion_blocked"] is True


def test_r5c_r1_candidate_accepts_valid_supported_cause(base_frozen, tmp_path):
    directory, pilot = make_case(base_frozen, tmp_path / "valid-cause")
    index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "D")
    rows, _doc, _path = _failed_supplementary_row(base_frozen, index, directory)
    write_jsonl(directory / "attempts.jsonl", rows)
    main = analyze(
        base_frozen["manifest"]["schedule"],
        rows,
        candidate_ready=True,
        journal=base_frozen["journal"],
        frozen_dir=directory,
        pilot_dir=pilot,
    )
    attribution_codes = {
        "invalid_annotations",
        "invalid_failure_tags",
        "missing_failure_tags",
        "missing_annotations",
        "attribution_claim_rejected",
        "attribution_conflict",
        "failure_tags_summary_mismatch",
    }
    assert not (attribution_codes & {item["code"] for item in main["evidence_errors"]})
    assert main["attribution_sensitivity"]["unknown_trials"] == []
    full = run_full(directory, pilot)
    assert full["verified"] is True, full["violations"]
    assert full["attribution_sensitivity"]["unknown_trials"] == []


# ---------------------------------------------------------------------------
# R5-C-R2: valid mutually conflicting claims and mandatory attribution fields
# ---------------------------------------------------------------------------


def _r5cr2_record(target, files, diff, exit_code, result):
    rec = {
        "files": {p: _sha(t) for p, t in files.items()},
        "diff_sha256": _sha(diff),
        "target": target,
        "exit_code": exit_code,
        "result": result,
    }
    rec["input_sha256"] = kr._attr_record_input(rec)
    return rec


def _r5cr2_assertion_doc(ctx, kind):
    original = _r5cr2_record(
        "tests/test_public.py", {"tests/test_public.py": "assert answer() == 42\n"}, "", 0, "passed"
    )
    if kind == "wrong_additional_assertion":
        ref_result, tested_result, ref_passed, tested_passed, ext_result = (
            "failed",
            "failed",
            False,
            False,
            "passed",
        )
        stage = "supplementary_test"
    else:
        ref_result, tested_result, ref_passed, tested_passed, ext_result = (
            "passed",
            "failed",
            True,
            False,
            "failed",
        )
        stage = "implementation"
    supp = _r5cr2_record(
        "tests/test_added.py",
        {"tests/test_added.py": "assert answer() == 42\n"},
        "+def test_added(): assert answer() == 42\n",
        1,
        "failed",
    )
    ext = _r5cr2_record(
        "hidden:external-grader", {}, "", 0 if ext_result == "passed" else 1, ext_result
    )
    comparison = {
        "assertion_input_sha256": supp["input_sha256"],
        "reference": {
            "implementation_sha256": ctx["reference_sha256"],
            "input_sha256": supp["input_sha256"],
            "result": ref_result,
            "exit_code": 0 if ref_result == "passed" else 1,
        },
        "tested": {
            "implementation_sha256": ctx["workspace_digest"],
            "input_sha256": supp["input_sha256"],
            "result": tested_result,
            "exit_code": 0 if tested_result == "passed" else 1,
        },
    }
    return {
        "schema": kr.ATTR_SCHEMA,
        "kind": kind,
        "stage": stage,
        **ctx,
        "check": {
            "name": supp["target"],
            "kind": "supplementary_test",
            "input_sha256": supp["input_sha256"],
            "exit_code": 1,
            "result": "failed",
        },
        "tests": {"original": original, "supplementary": supp, "external": ext},
        "assertion": {"reference_passed": ref_passed, "tested_passed": tested_passed},
        "timeline": None,
        "support": {"comparison": comparison},
    }


def _r5cr2_write_doc(root: Path, name: str, doc: dict) -> str:
    path = root / "attributions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path.write_bytes(raw)
    return f"attributions/{name}#{hashlib.sha256(raw).hexdigest()}"


def _r5cr2_conflict_case(base, tmp_path, *, flip):
    directory, pilot = make_case(base, tmp_path / ("f02-flip" if flip else "f02-normal"))
    rows = copy.deepcopy(base["rows"])
    a_n = next(i for i, r in enumerate(rows) if r["group"] == "A" and r["stratum"] == "N")
    row = rows[a_n]
    spec = base["manifest"]["schedule"][a_n]
    task = base["tasks"][(spec["unit_id"], spec["target"])]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=True,
        checks=[],
        completions=[],
        external_checks=[{**c, "passed": True} for c in row["external_checks"]],
        failure_tags=["solved_not_delivered", "unattributed"],
        annotations=[],
    )
    if flip:
        b_index = next(i for i, r in enumerate(rows) if r["group"] == "B")
        rows[b_index]["resource_cost_micro_usd"] += 287
    ctx = {
        "experiment_id": base["manifest"]["experiment_id"],
        "task_id": task["id"],
        "trial_id": row["trial_id"],
        "run_id": row["run_id"],
        "attempt": row["attempt"],
        "workspace_version": row.get("workspace_version", 1),
        "workspace_digest": row["workspace_digest"],
        "snapshot_digest": row["final_digest"],
        "contract_sha256": kr._data_digest(task["checks"]),
        "reference_sha256": kr._data_digest(task["reference"]),
    }
    wrong_ref = _r5cr2_write_doc(
        directory, "f02-wrong.json", _r5cr2_assertion_doc(ctx, "wrong_additional_assertion")
    )
    correct_ref = _r5cr2_write_doc(
        directory, "f02-correct.json", _r5cr2_assertion_doc(ctx, "correct_assertion")
    )
    row["annotations"] = [
        {"kind": "wrong_additional_assertion", "evidence_refs": [wrong_ref]},
        {"kind": "correct_assertion", "evidence_refs": [correct_ref]},
    ]
    journal = rebuild_journal(rows)
    write_jsonl(directory / "attempts.jsonl", rows)
    write_jsonl(directory / "budget.jsonl", journal)
    return directory, pilot, rows, journal, a_n, ctx


def _r5cr2_main(base, directory, pilot, rows, journal):
    return analyze(
        base["manifest"]["schedule"],
        rows,
        candidate_ready=True,
        journal=journal,
        frozen_dir=directory,
        pilot_dir=pilot,
    )


def test_r5c_r2_valid_conflicting_causes_without_flip_allow_candidate(base_frozen, tmp_path):
    directory, pilot, rows, journal, a_n, _ctx = _r5cr2_conflict_case(
        base_frozen, tmp_path, flip=False
    )
    main = _r5cr2_main(base_frozen, directory, pilot, rows, journal)
    assert main["eligible_groups"] == ["B"], main["evidence_errors"]
    assert main["evidence_errors"] == []
    assert main["attribution_sensitivity"]["unknown_trials"] == [rows[a_n]["trial_id"]]
    assert main["attribution_sensitivity"]["promotion_blocked"] is False
    assert main["attribution_sensitivity"]["flips"]["selection"] == []
    full = run_full(directory, pilot)
    assert full["verified"] is True, full["violations"]
    assert full["candidates"]["eligible_groups"] == ["B"]
    assert full["attribution_sensitivity"]["unknown_trials"] == [rows[a_n]["trial_id"]]
    assert full["attribution_sensitivity"]["promotion_blocked"] is False


def test_r5c_r2_valid_conflicting_causes_with_flip_block_both_paths(base_frozen, tmp_path):
    directory, pilot, rows, journal, a_n, _ctx = _r5cr2_conflict_case(
        base_frozen, tmp_path, flip=True
    )
    main = _r5cr2_main(base_frozen, directory, pilot, rows, journal)
    assert main["evidence_errors"] == []
    assert main["eligible_groups"] == []
    assert main["attribution_sensitivity"]["unknown_trials"] == [rows[a_n]["trial_id"]]
    assert main["attribution_sensitivity"]["promotion_blocked"] is True
    assert main["attribution_sensitivity"]["flips"]["selection"] == ["B"]
    full = run_full(directory, pilot)
    assert full["verified"] is True, full["violations"]
    assert full["candidates"]["eligible_groups"] == []
    assert full["attribution_sensitivity"]["unknown_trials"] == [rows[a_n]["trial_id"]]
    assert full["attribution_sensitivity"]["promotion_blocked"] is True
    assert full["attribution_sensitivity"]["flips"]["selection"] == ["B"]


@pytest.mark.parametrize("tamper", ["reference_timeout", "wrong_identity", "forged_digest"])
def test_r5c_r2_conflict_with_invalid_original_is_hard_rejected(base_frozen, tmp_path, tamper):
    directory, pilot, rows, journal, a_n, _ctx = _r5cr2_conflict_case(
        base_frozen, tmp_path, flip=False
    )
    doc_path = directory / "attributions" / "f02-correct.json"
    doc = json.loads(doc_path.read_text(encoding="utf8"))
    if tamper == "reference_timeout":
        doc["support"]["comparison"]["reference"].update(result="timeout", exit_code=None)
        new_ref = _r5cr2_write_doc(directory, "f02-correct-bad.json", doc)
        rows[a_n]["annotations"][1]["evidence_refs"] = [new_ref]
    elif tamper == "wrong_identity":
        doc["run_id"] = "another-run"
        new_ref = _r5cr2_write_doc(directory, "f02-correct-bad.json", doc)
        rows[a_n]["annotations"][1]["evidence_refs"] = [new_ref]
    else:
        doc_path.write_bytes(doc_path.read_bytes() + b" ")
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr2_main(base_frozen, directory, pilot, rows, journal)
    assert main["eligible_groups"] == []
    codes = {item["code"] for item in main["evidence_errors"]}
    assert "attribution_claim_rejected" in codes
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert "attribution_claim_rejected" in violation_codes(full)
    assert full["candidates"]["eligible_groups"] == []


@pytest.mark.parametrize(
    "variant",
    [
        "baseline",
        "delete_annotations",
        "delete_failure_tags",
        "delete_both",
        "annotations_null",
        "annotations_string",
        "failure_tags_null",
        "failure_tags_string",
        "failure_tags_bad_element",
    ],
)
def test_r5c_r2_candidate_attribution_fields_are_independently_required(
    base_frozen, tmp_path, variant
):
    directory, pilot = make_case(base_frozen, tmp_path / f"f03-{variant}")
    rows = copy.deepcopy(base_frozen["rows"])
    b_index = next(i for i, r in enumerate(rows) if r["group"] == "B")
    row = rows[b_index]
    if variant == "delete_annotations":
        del row["annotations"]
    elif variant == "delete_failure_tags":
        del row["failure_tags"]
    elif variant == "delete_both":
        del row["annotations"]
        del row["failure_tags"]
    elif variant == "annotations_null":
        row["annotations"] = None
    elif variant == "annotations_string":
        row["annotations"] = "bad"
    elif variant == "failure_tags_null":
        row["failure_tags"] = None
    elif variant == "failure_tags_string":
        row["failure_tags"] = "bad"
    elif variant == "failure_tags_bad_element":
        row["failure_tags"] = ["unattributed", 7]
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr2_main(base_frozen, directory, pilot, rows, base_frozen["journal"])
    if variant == "baseline":
        assert main["eligible_groups"] == ["B"]
        assert main["evidence_errors"] == []
        assert main["attribution_sensitivity"]["unknown_trials"] == []
        full = run_full(directory, pilot)
        assert full["verified"] is True and full["candidates"]["eligible_groups"] == ["B"]
        return
    assert main["eligible_groups"] == []
    codes = {item["code"] for item in main["evidence_errors"]}
    if variant == "delete_annotations":
        assert "missing_annotations" in codes
    elif variant == "delete_failure_tags":
        assert "missing_failure_tags" in codes
    elif variant == "delete_both":
        assert {"missing_annotations", "missing_failure_tags"} <= codes
    elif variant.startswith("annotations_"):
        assert "invalid_annotations" in codes
    else:
        assert "invalid_failure_tags" in codes
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert full["candidates"]["eligible_groups"] == []
    full_codes = violation_codes(full)
    if variant in ("delete_annotations", "delete_failure_tags", "delete_both"):
        assert "missing_evidence_field" in full_codes
    if variant in ("delete_annotations", "delete_both"):
        assert "invalid_annotations" in full_codes
    if variant.startswith("annotations_") and variant != "annotations_null":
        assert "invalid_annotations" in full_codes
    if variant.startswith("failure_tags_") or variant == "failure_tags_null":
        assert "invalid_failure_tags" in full_codes
    if variant in ("delete_both", "delete_annotations", "delete_failure_tags"):
        # A missing field must not be silently interpreted as a valid empty declaration.
        assert any(item["trial_id"] == row["trial_id"] for item in main["evidence_errors"])


# ---------------------------------------------------------------------------
# R5-C-R3: attribution validation covers every recorded attempt (F-04)
# ---------------------------------------------------------------------------


R5CR3_TRIAL = "formal/formal-R-31/t0/B"


def _r5cr3_705_case(base, tmp_path):
    directory, pilot = make_case(base, tmp_path / "f04-705")
    index = next(i for i, row in enumerate(base["rows"]) if row["group"] == "B")
    rows, _bundle = make_retry_rows(base, directory, index)
    write_jsonl(directory / "attempts.jsonl", rows)
    journal = rebuild_journal(rows)
    write_jsonl(directory / "budget.jsonl", journal)
    first = next(r for r in rows if r["trial_id"] == R5CR3_TRIAL and r["attempt"] == 1)
    retry = next(r for r in rows if r["trial_id"] == R5CR3_TRIAL and r["attempt"] == 2)
    return directory, pilot, rows, journal, first, retry


def _r5cr3_main(base, directory, pilot, rows, journal):
    return analyze(
        base["manifest"]["schedule"],
        rows,
        candidate_ready=True,
        journal=journal,
        frozen_dir=directory,
        pilot_dir=pilot,
    )


def _r5cr3_assertions(report):
    return {
        "eligible_groups": report["eligible_groups"],
        "evidence_errors": report["evidence_errors"],
        "unknown_trials": report["attribution_sensitivity"]["unknown_trials"],
        "promotion_blocked": report["attribution_sensitivity"]["promotion_blocked"],
        "effective_attempt": report["effective_attempts"][R5CR3_TRIAL],
        "trusted_B": report["groups"]["B"]["trusted"],
        "request_usd": report["ledger"]["settled_micro_usd"],
        "resource_usd": report["comprehensive_cost"]["resource_cost_micro_usd"],
        "total": report["comprehensive_cost"]["comprehensive_total_micro_usd"],
    }


@pytest.mark.parametrize(
    ("case", "verdict"),
    [
        ("failure", False),
        ("success", True),
        ("failure_timeout", False),
        ("timeout", None),
        ("matching_failure", False),
        ("matching_success", True),
        ("missing", None),
        ("null", None),
        ("bad_element", None),
        ("bad_status", None),
        ("passed_unavailable", None),
        ("wrong_experiment", None),
        ("partial", None),
        ("partial_failure", False),
        ("missing_summary", None),
    ],
)
def test_g02_retry_requires_unjudged_original(base_frozen, tmp_path, case, verdict):
    directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base_frozen, tmp_path)
    checks = copy.deepcopy(retry["external_checks"])
    first["external_checks"] = checks
    if verdict is False:
        checks[1]["passed"] = False
    if "timeout" in case:
        checks[2].update(passed=False, unavailable=True)
    if case.startswith("matching"):
        first["external_resolved"] = verdict
    if case.startswith("partial"):
        checks.pop()
    if case == "missing":
        del first["external_checks"]
    elif case == "missing_summary":
        del first["external_resolved"]
        checks.clear()
    elif case == "null":
        first["external_checks"] = None
    elif case == "bad_element":
        first["external_checks"] = [None]
    elif case == "bad_status":
        checks[1]["unavailable"] = "true"
    elif case == "passed_unavailable":
        checks[1]["unavailable"] = True
    elif case == "wrong_experiment":
        first["experiment_id"] = base_frozen["pilot_id"]
        checks.clear()
    write_jsonl(directory / "attempts.jsonl", rows)
    original = copy.deepcopy(first)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    full = run_full(directory, pilot)
    assert first == original
    trial = first["trial_id"]
    allowed = case == "timeout"
    expected = 2 if allowed else 1
    for report, key in ((main, "retry_checks"), (full, "retry_details")):
        assert report["effective_attempts"][trial] == expected
        assert report[key][0]["retained_attempt"] == expected
        assert report[key][0]["valid"] is allowed
        assert report["groups"]["B"]["trusted"] == (176 if allowed else 175)
        assert report["groups"]["B"]["externally_judged"] == (
            176 if allowed or verdict is not None else 175
        )
        assert report["groups"]["B"]["externally_passed"] == (
            176 if allowed or verdict is True else 175
        )
        assert report["ledger"]["by_attempt"][trial] == {"1": 4, "2": 9}
        assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7751
        assert report["attribution_sensitivity"]["unknown_trials"] == ([] if allowed else [trial])
        assert report["missing"] == ([] if allowed else [trial])
        if not allowed:
            assert "retry_evidence_invalid" in violation_codes(report)
        if case in ("bad_status", "passed_unavailable"):
            assert "invalid_external_check" in violation_codes(report)
        if verdict is not None and not case.startswith("matching"):
            assert any(
                issue["code"] == "external_resolved_summary_mismatch"
                and issue["scope"] == f"{trial}:attempt-1"
                for issue in report["violations"]
            )
    selected = next(item for item in full["trials"] if item["trial_id"] == trial)
    assert selected["external_verdict"] is (True if allowed else verdict)
    assert full["verified"] is allowed
    expected_candidates = ["B"] if allowed else []
    assert main["eligible_groups"] == expected_candidates
    assert full["candidates"]["eligible_groups"] == expected_candidates
    plan = base_frozen["manifest"]["schedule"]
    if allowed:
        assert main["evidence_errors"] == []
        assert effective_attempts(plan, rows, evidence_dir=directory)[trial] == retry
    else:
        with pytest.raises(ValueError, match="invalid retry evidence"):
            effective_attempts(plan, rows, evidence_dir=directory)


def test_g02_retry_result_uses_its_own_external_checks(base_frozen, tmp_path):
    directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base_frozen, tmp_path)
    retry["external_checks"][1]["passed"] = False
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    full = run_full(directory, pilot)
    for report in (main, full):
        assert report["effective_attempts"][first["trial_id"]] == 2
        assert report["groups"]["B"]["trusted"] == 175
        assert report["groups"]["B"]["false_successes"] == 1
        assert any(
            issue["code"] == "external_resolved_summary_mismatch"
            and issue["scope"] == f"{retry['trial_id']}:attempt-2"
            for issue in report["violations"]
        )
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert full["verified"] is False


def test_r5c_r3_clean_705_still_allows_candidate_and_costs(base_frozen, tmp_path):
    directory, pilot, rows, journal, _first, _retry = _r5cr3_705_case(base_frozen, tmp_path)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    checked = _r5cr3_assertions(main)
    assert checked["eligible_groups"] == ["B"]
    assert checked["evidence_errors"] == []
    assert checked["unknown_trials"] == []
    assert checked["promotion_blocked"] is False
    assert checked["effective_attempt"] == 2
    assert checked["trusted_B"] == 176
    assert (checked["request_usd"], checked["resource_usd"], checked["total"]) == (6518, 1233, 7751)
    full = run_full(directory, pilot)
    assert full["verified"] is True, full["violations"]
    assert full["attempts"] == 705
    assert full["candidates"]["eligible_groups"] == ["B"]
    assert full["effective_attempts"][R5CR3_TRIAL] == 2
    assert full["attribution_sensitivity"]["unknown_trials"] == []
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7751


@pytest.mark.parametrize(
    ("variant", "expected_code", "expected_attempt"),
    [
        ("delete_first_annotations", "missing_annotations", 1),
        ("first_annotations_null", "invalid_annotations", 1),
        ("first_annotations_string", "invalid_annotations", 1),
        ("first_annotations_bad_claim", "attribution_claim_rejected", 1),
        ("first_annotations_wrong_identity", "attribution_claim_rejected", 1),
        ("delete_first_failure_tags", "missing_failure_tags", 1),
        ("delete_first_both", "missing_annotations", 1),
        ("first_failure_tags_null", "invalid_failure_tags", 1),
        ("first_failure_tags_bad_element", "invalid_failure_tags", 1),
        ("first_drop_unattributed", "failure_tags_summary_mismatch", 1),
        ("delete_effective_annotations", "missing_annotations", 2),
        ("effective_forged_tags", "failure_tags_summary_mismatch", 2),
    ],
)
def test_r5c_r3_all_attempts_attribution_is_validated_in_candidate_mode(
    base_frozen, tmp_path, variant, expected_code, expected_attempt
):
    directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base_frozen, tmp_path)
    attribution_codes = {
        "missing_annotations",
        "missing_failure_tags",
        "invalid_annotations",
        "invalid_failure_tags",
        "attribution_claim_rejected",
        "attribution_conflict",
        "failure_tags_summary_mismatch",
        "attribution_experiment_mismatch",
        "attribution_context_missing",
        "attribution_context_error",
        "attribution_derivation_error",
    }
    if variant == "delete_first_annotations":
        del first["annotations"]
    elif variant == "first_annotations_null":
        first["annotations"] = None
    elif variant == "first_annotations_string":
        first["annotations"] = "bad"
    elif variant == "first_annotations_bad_claim":
        first["annotations"] = [
            {
                "kind": "wrong_additional_assertion",
                "evidence_refs": ["attributions/missing.json#" + "0" * 64],
            }
        ]
    elif variant == "first_annotations_wrong_identity":
        spec = next(s for s in base_frozen["manifest"]["schedule"] if s["trial_id"] == R5CR3_TRIAL)
        task = base_frozen["tasks"][(spec["unit_id"], spec["target"])]
        ctx = {
            "experiment_id": base_frozen["manifest"]["experiment_id"],
            "task_id": task["id"],
            "trial_id": retry["trial_id"],
            "run_id": retry["run_id"],
            "attempt": 2,
            "workspace_version": retry["workspace_version"],
            "workspace_digest": retry["workspace_digest"],
            "snapshot_digest": retry["final_digest"],
            "contract_sha256": kr._data_digest(task["checks"]),
            "reference_sha256": kr._data_digest(task["reference"]),
        }
        wrong_ref = _r5cr2_write_doc(
            directory,
            "f04-wrong-identity.json",
            _r5cr2_assertion_doc(ctx, "wrong_additional_assertion"),
        )
        first["annotations"] = [
            {"kind": "wrong_additional_assertion", "evidence_refs": [wrong_ref]}
        ]
    elif variant == "delete_first_failure_tags":
        del first["failure_tags"]
    elif variant == "delete_first_both":
        del first["annotations"]
        del first["failure_tags"]
    elif variant == "first_failure_tags_null":
        first["failure_tags"] = None
    elif variant == "first_failure_tags_bad_element":
        first["failure_tags"] = ["external_unavailable", "unattributed", 7]
    elif variant == "first_drop_unattributed":
        first["failure_tags"] = ["external_unavailable"]
    elif variant == "delete_effective_annotations":
        del retry["annotations"]
    elif variant == "effective_forged_tags":
        retry["failure_tags"] = ["unattributed"]
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    assert main["eligible_groups"] == []
    codes = {item["code"] for item in main["evidence_errors"]}
    assert expected_code in codes, (variant, main["evidence_errors"])
    retry_sensitive = {
        "delete_first_failure_tags",
        "delete_first_both",
        "first_failure_tags_null",
        "first_failure_tags_bad_element",
    }
    if variant not in retry_sensitive:
        assert codes <= attribution_codes, (variant, codes)
    matched = [
        item
        for item in main["evidence_errors"]
        if item["code"] == expected_code
        and item["attempt"] == expected_attempt
        and item["trial_id"] == R5CR3_TRIAL
        and item.get("field")
    ]
    assert matched, main["evidence_errors"]
    checked = _r5cr3_assertions(main)
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert full["candidates"]["eligible_groups"] == []
    full_codes = violation_codes(full)
    assert full_codes, variant
    if variant not in retry_sensitive:
        # The retry remains valid; only taxonomy/attribution evidence is rejected.
        assert checked["effective_attempt"] == 2
        assert checked["trusted_B"] == 176
        assert (checked["request_usd"], checked["resource_usd"], checked["total"]) == (
            6518,
            1233,
            7751,
        )
        assert full["effective_attempts"][R5CR3_TRIAL] == 2
        assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7751
        # Effective-only sensitivity must not absorb a non-selected first failure's unknown tag.
        assert R5CR3_TRIAL not in main["attribution_sensitivity"]["unknown_trials"]
        assert R5CR3_TRIAL not in full["attribution_sensitivity"]["unknown_trials"]


# ---------------------------------------------------------------------------
# R5-A-R1: raw trust/completion consistency and batch-stop veto scope
# ---------------------------------------------------------------------------


def _r5ar1_candidate_main(base, directory, pilot, rows, journal=None):
    return _main_candidate(
        base, directory, pilot, rows, base["journal"] if journal is None else journal
    )


def _r5ar1_g01_check(base, tmp_path, name):
    directory, pilot = make_case(base, tmp_path / name)
    return directory, pilot


def test_r5ar1_g01_trust_is_derived_and_invalid_completion_is_located(base_frozen, tmp_path):
    # Normal trusted delivery: both paths keep the clean candidate and denominator.
    directory, pilot = _r5ar1_g01_check(base_frozen, tmp_path, "normal")
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, base_frozen["rows"])
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == ["B"]
    assert all(main["groups"][g]["trusted"] == 176 for g in "ABCD")
    assert all(full["groups"][g]["trusted"] == 176 for g in "ABCD")
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744

    # Case 1: verified/succeeded decision references a failed required check.
    directory, pilot = _r5ar1_g01_check(base_frozen, tmp_path, "legal-known-cause")
    index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "D")
    rows, _doc, _path = _failed_supplementary_row(base_frozen, index, directory)
    rows[index]["completion_status"] = "verified"
    rows[index]["completions"] = [copy.deepcopy(base_frozen["rows"][index]["completions"][-1])]
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows)
    full = run_full(directory, pilot)
    trial = rows[index]["trial_id"]
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert any(
        item["code"] == "completion_evidence_not_verified"
        and item["trial_id"] == trial
        and item["attempt"] == 1
        and item["field"] == "completions"
        for item in main["evidence_errors"]
    )
    assert "completion_evidence_not_verified" in violation_codes(full)
    assert any(item["scope"] == f"{trial}:attempt-1" for item in full["violations"])
    for report in (main, full):
        assert report["groups"]["D"]["trusted"] == 175
        assert report["groups"]["D"]["solved_not_delivered"] == 1
        assert [report["groups"][g]["trusted"] for g in "ABCD"] == [176, 176, 176, 175]
        assert report["attribution_sensitivity"]["unknown_trials"] == []
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert full["verified"] is False

    # Case 2: only the stored bool is cleared; raw checks must keep A at 176 and
    # the 1695/176 B cost boundary must not qualify on the corrupted denominator.
    directory, pilot = _r5ar1_g01_check(base_frozen, tmp_path, "trusted-boolean-only")
    rows = copy.deepcopy(base_frozen["rows"])
    a_n = next(row for row in rows if row["group"] == "A" and row["stratum"] == "N")
    b_row = next(row for row in rows if row["group"] == "B")
    a_n["trusted_evidence"] = False
    b_row["resource_cost_micro_usd"] += 287
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows)
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert main["groups"]["A"]["trusted"] == full["groups"]["A"]["trusted"] == 176
    assert any(
        item["code"] == "trusted_evidence_summary_mismatch"
        and item["trial_id"] == a_n["trial_id"]
        and item["field"] == "trusted_evidence"
        for item in main["evidence_errors"]
    )
    assert "trusted_evidence_summary_mismatch" in violation_codes(full)
    assert full["verified"] is False
    assert main["attribution_sensitivity"]["would_qualify"]["original"] == []
    assert full["attribution_sensitivity"]["would_qualify"]["original"] == []
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == 8031
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 8031
    assert main["comprehensive_cost"]["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1695,
        "C": 2112,
        "D": 2112,
    }
    assert full["comprehensive_cost"]["by_group_total_micro_usd"] == {
        "A": 2112,
        "B": 1695,
        "C": 2112,
        "D": 2112,
    }
    assert main["attribution_sensitivity"]["unknown_trials"] == []
    assert full["attribution_sensitivity"]["unknown_trials"] == []
    assert main["groups"]["A"]["solved_not_delivered"] == 0
    assert full["groups"]["A"]["solved_not_delivered"] == 0


def test_r5ar1_g01_self_consistent_wrong_assertion_and_result_fact_only(base_frozen, tmp_path):
    directory, pilot = _r5ar1_g01_check(base_frozen, tmp_path, "self-consistent")
    index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "D")
    rows, _doc, _path = _failed_supplementary_row(base_frozen, index, directory)
    write_jsonl(directory / "attempts.jsonl", rows)
    assert rows[index]["completion_status"] == "unverified"
    assert rows[index]["completions"][-1]["status"] == "unverified"
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows)
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == ["B"]
    assert main["evidence_errors"] == []
    assert full["verified"] is True and full["violations"] == []
    for report in (main, full):
        assert report["groups"]["D"]["trusted"] == 175
        assert report["groups"]["D"]["solved_not_delivered"] == 1
        assert report["groups"]["D"]["judged_internal_successes"] == 176
        assert report["attribution_sensitivity"]["unknown_trials"] == []
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
    trial_report = next(
        item for item in full["trials"] if item["trial_id"] == rows[index]["trial_id"]
    )
    assert "wrong_additional_assertion" in trial_report["failure_tags"]
    assert "solved_not_delivered" in trial_report["failure_tags"]

    directory, pilot = _r5ar1_g01_check(base_frozen, tmp_path, "result-fact-only")
    rows = copy.deepcopy(base_frozen["rows"])
    a_n = next(row for row in rows if row["group"] == "A" and row["stratum"] == "N")
    a_n.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=True,
        checks=[],
        completions=[],
        failure_tags=["solved_not_delivered", "unattributed"],
        annotations=[],
    )
    a_n["external_checks"] = [{**check, "passed": True} for check in a_n["external_checks"]]
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows)
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == ["B"]
    assert main["evidence_errors"] == []
    assert full["verified"] is True and full["violations"] == []
    for report in (main, full):
        assert report["groups"]["A"]["trusted"] == 175
        assert report["groups"]["A"]["solved_not_delivered"] == 1
        assert report["groups"]["A"]["false_successes"] == 0
        assert report["attribution_sensitivity"]["unknown_trials"] == [a_n["trial_id"]]
        assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744


def _r5ar1_degraded_case(base, tmp_path, name, group, status, kind, *, candidates=0, sources=()):
    directory, pilot = make_case(base, tmp_path / name)
    rows = copy.deepcopy(base["rows"])
    index = next(i for i, row in enumerate(rows) if row["group"] == group)
    query = next(q for q in rows[index]["retrieval"] if q["kind"] == kind)
    query.update(status=status, candidates=candidates, sources=list(sources))
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5ar1_candidate_main(base, directory, pilot, rows)
    return rows[index], main, run_full(directory, pilot)


def test_r5ar1_g03_batch_stop_is_global_but_unavailable_is_local(base_frozen, tmp_path):
    for group, kind in (("B", "rag"), ("C", "memory"), ("D", "rag")):
        row, main, full = _r5ar1_degraded_case(
            base_frozen, tmp_path, f"fallback-{group}", group, "fallback", kind
        )
        assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
        assert main["evidence_errors"] == []
        assert full["verified"] is True and full["violations"] == []
        assert main["batch_stop_present"] is True
        assert full["batch_stop_present"] is True
        assert main["batch_stop_faults"] == full["batch_stop_faults"]
        assert [
            (item["group"], item["status"], item["trial_id"]) for item in main["batch_stop_faults"]
        ] == [(group, "fallback", row["trial_id"])]
        assert "batch_stop_fault_present" in full["candidates"]["groups"]["B"]["reasons"]
        for report in (main, full):
            assert report["attribution_sensitivity"]["would_qualify"]["original"] == []
            assert report["attribution_sensitivity"]["promotion_blocked"] is True
            assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == 7744
            assert [report["groups"][g]["trusted"] for g in "ABCD"] == [176, 176, 176, 176]
            assert report["groups"][group]["retrieval_failures"] == 1
            assert report["attribution_sensitivity"]["unknown_trials"] == []

    row, main, full = _r5ar1_degraded_case(
        base_frozen,
        tmp_path,
        "scope-violation-D",
        "D",
        "scope_violation",
        "memory",
        candidates=1,
    )
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert main["batch_stop_present"] is True and full["batch_stop_present"] is True
    assert main["batch_stop_faults"] == full["batch_stop_faults"]
    assert main["batch_stop_faults"][0]["status"] == "scope_violation"
    assert main["batch_stop_faults"][0]["group"] == "D"
    assert full["verified"] is True and full["violations"] == []
    assert "batch_stop_fault_present" in full["candidates"]["groups"]["B"]["reasons"]
    assert main["attribution_sensitivity"]["would_qualify"]["original"] == []
    assert full["attribution_sensitivity"]["would_qualify"]["original"] == []

    # Ordinary unavailable is local: B's own degradation blocks B, while D's does not veto B.
    _row, main_b, full_b = _r5ar1_degraded_case(
        base_frozen, tmp_path, "unavailable-B", "B", "unavailable", "rag"
    )
    assert main_b["eligible_groups"] == full_b["candidates"]["eligible_groups"] == []
    assert main_b["batch_stop_present"] is False and full_b["batch_stop_present"] is False
    assert main_b["batch_stop_faults"] == full_b["batch_stop_faults"] == []
    assert "retrieval_failures_present" in full_b["candidates"]["groups"]["B"]["reasons"]
    assert full_b["verified"] is True and full_b["violations"] == []
    _row, main_d, full_d = _r5ar1_degraded_case(
        base_frozen, tmp_path, "unavailable-D", "D", "unavailable", "rag"
    )
    assert main_d["eligible_groups"] == full_d["candidates"]["eligible_groups"] == ["B"]
    assert main_d["batch_stop_present"] is False and full_d["batch_stop_present"] is False
    assert main_d["batch_stop_faults"] == full_d["batch_stop_faults"] == []
    assert full_d["groups"]["D"]["retrieval_failures"] == 1
    assert "batch_stop_fault_present" not in full_d["candidates"]["groups"]["B"]["reasons"]
    assert main_d["evidence_errors"] == []
    assert full_d["verified"] is True and full_d["violations"] == []
    assert main_d["attribution_sensitivity"]["would_qualify"]["original"] == ["B"]
    assert full_d["attribution_sensitivity"]["would_qualify"]["original"] == ["B"]

    _row, main_ok, full_ok = _r5ar1_degraded_case(
        base_frozen, tmp_path, "ok-empty-D", "D", "ok_empty", "rag"
    )
    assert main_ok["eligible_groups"] == full_ok["candidates"]["eligible_groups"] == ["B"]
    assert main_ok["batch_stop_faults"] == full_ok["batch_stop_faults"] == []
    assert full_ok["groups"]["D"]["retrieval_failures"] == 0


def test_r5ar1_g03_batch_stop_vetoes_sensitivity_corners_and_non_effective_attempt(
    base_frozen, tmp_path
):
    directory, pilot = make_case(base_frozen, tmp_path / "batch-plus-unknown")
    rows = copy.deepcopy(base_frozen["rows"])
    a_n = next(row for row in rows if row["group"] == "A" and row["stratum"] == "N")
    a_n.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=True,
        checks=[],
        completions=[],
        failure_tags=["solved_not_delivered", "unattributed"],
        annotations=[],
    )
    a_n["external_checks"] = [{**check, "passed": True} for check in a_n["external_checks"]]
    d_index = next(i for i, row in enumerate(rows) if row["group"] == "D")
    d_query = next(q for q in rows[d_index]["retrieval"] if q["kind"] == "rag")
    d_query.update(status="fallback", candidates=0, sources=[])
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows)
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert main["batch_stop_present"] is True and full["batch_stop_present"] is True
    assert main["attribution_sensitivity"]["unknown_trials"] == [a_n["trial_id"]]
    assert full["attribution_sensitivity"]["unknown_trials"] == [a_n["trial_id"]]
    for sensitivity in (main["attribution_sensitivity"], full["attribution_sensitivity"]):
        assert all(value == [] for value in sensitivity["would_qualify"].values())
        assert sensitivity["corners"]
        assert all(corner["would_qualify"] == [] for corner in sensitivity["corners"])
        assert sensitivity["promotion_blocked"] is True

    # A non-effective first attempt still supplies the batch-stop state.
    directory, pilot = make_case(base_frozen, tmp_path / "non-effective-fallback")
    d_index = next(i for i, row in enumerate(base_frozen["rows"]) if row["group"] == "D")
    rows, _bundle = make_retry_rows(base_frozen, directory, d_index)
    first = next(row for row in rows if row["attempt"] == 1 and row["group"] == "D")
    first_query = next(q for q in first["retrieval"] if q["kind"] == "rag")
    first_query.update(status="fallback", candidates=0, sources=[])
    write_jsonl(directory / "attempts.jsonl", rows)
    journal = rebuild_journal(rows)
    write_jsonl(directory / "budget.jsonl", journal)
    main = _r5ar1_candidate_main(base_frozen, directory, pilot, rows, journal)
    full = run_full(directory, pilot)
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert main["batch_stop_present"] is True and full["batch_stop_present"] is True
    assert {(item["attempt"], item["status"]) for item in main["batch_stop_faults"]} == {
        (1, "fallback")
    }
    assert main["batch_stop_faults"] == full["batch_stop_faults"]
    assert main["attribution_sensitivity"]["would_qualify"]["original"] == []
    assert full["attribution_sensitivity"]["would_qualify"]["original"] == []


# ---------------------------------------------------------------------------
# R5-C-R4: explicit unknown claims must be verified, not exempted (G-04)
# ---------------------------------------------------------------------------


G04_TRIAL_705 = "formal/formal-R-31/t0/B"
G04_BAD_VARIANTS = (
    "unknown_empty_refs",
    "unknown_missing_file",
    "unknown_digest_mismatch",
    "unknown_cross_identity",
    "kind_list",
    "kind_object",
    "kind_null",
    "kind_int",
)


def _g04_context(base, row):
    spec = next(s for s in base["manifest"]["schedule"] if s["trial_id"] == row["trial_id"])
    task = base["tasks"][(spec["unit_id"], spec["target"])]
    return {
        "experiment_id": base["manifest"]["experiment_id"],
        "task_id": task["id"],
        "trial_id": row["trial_id"],
        "run_id": row["run_id"],
        "attempt": row["attempt"],
        "workspace_version": row.get("workspace_version", 0),
        "workspace_digest": row["workspace_digest"],
        "snapshot_digest": row["final_digest"],
        "contract_sha256": kr._data_digest(task["checks"]),
        "reference_sha256": kr._data_digest(task["reference"]),
    }


def _g04_unknown_ref(base, directory, row, name):
    return _r5cr2_write_doc(
        directory, name, _r5cr2_assertion_doc(_g04_context(base, row), "unknown")
    )


def _g04_selected_failed_case(base, tmp_path):
    directory, pilot = make_case(base, tmp_path / "g04-selected")
    rows = copy.deepcopy(base["rows"])
    a_n = next(i for i, row in enumerate(rows) if row["group"] == "A" and row["stratum"] == "N")
    row = rows[a_n]
    row.update(
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        external_resolved=True,
        checks=[],
        completions=[],
        external_checks=[{**c, "passed": True} for c in row["external_checks"]],
        failure_tags=["solved_not_delivered", "unattributed"],
        annotations=[],
    )
    journal = rebuild_journal(rows)
    write_jsonl(directory / "attempts.jsonl", rows)
    write_jsonl(directory / "budget.jsonl", journal)
    return directory, pilot, rows, journal, row


def _g04_case(base, tmp_path, target):
    if target == "705_first":
        directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base, tmp_path)
        return directory, pilot, rows, journal, first, retry, 7751
    directory, pilot, rows, journal, row = _g04_selected_failed_case(base, tmp_path)
    return directory, pilot, rows, journal, row, None, 7744


def _g04_annotations(base, directory, target, row, other, variant):
    valid_ref = _g04_unknown_ref(base, directory, row, "g04-valid-unknown.json")
    if variant == "kind_list":
        return [{"kind": [], "evidence_refs": [valid_ref]}]
    if variant == "kind_object":
        return [{"kind": {}, "evidence_refs": [valid_ref]}]
    if variant == "kind_null":
        return [{"kind": None, "evidence_refs": [valid_ref]}]
    if variant == "kind_int":
        return [{"kind": 7, "evidence_refs": [valid_ref]}]
    if variant == "unknown_empty_refs":
        return [{"kind": "unknown", "evidence_refs": []}]
    if variant == "unknown_missing_file":
        return [{"kind": "unknown", "evidence_refs": ["attributions/g04-missing.json#" + "0" * 64]}]
    if variant == "unknown_digest_mismatch":
        return [
            {"kind": "unknown", "evidence_refs": [valid_ref.rsplit("#", 1)[0] + "#" + "0" * 64]}
        ]
    if variant == "unknown_cross_identity":
        if other is not None:
            other_ctx = _g04_context(base, other)
        else:
            other_ctx = {
                **_g04_context(base, row),
                "run_id": "g04-other-run",
                "attempt": row["attempt"] + 1,
            }
        other_ref = _r5cr2_write_doc(
            directory,
            "g04-other-identity.json",
            _r5cr2_assertion_doc(other_ctx, "unknown"),
        )
        return [{"kind": "unknown", "evidence_refs": [other_ref]}]
    if variant == "valid_unknown":
        return [{"kind": "unknown", "evidence_refs": [valid_ref]}]
    raise AssertionError(variant)


@pytest.mark.parametrize("target", ["705_first", "selected_failed"])
def test_g04_empty_and_valid_explicit_unknown_annotations_remain_legal(
    base_frozen, tmp_path, target
):
    directory, pilot, rows, journal, row, other, total = _g04_case(base_frozen, tmp_path, target)
    trial = row["trial_id"]
    baseline = run_full(directory, pilot)
    assert baseline["verified"] is True
    assert baseline["candidates"]["eligible_groups"] == ["B"]
    row["annotations"] = _g04_annotations(
        base_frozen, directory, target, row, other, "valid_unknown"
    )
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    assert main["eligible_groups"] == ["B"]
    assert main["evidence_errors"] == []
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == total
    full = run_full(directory, pilot)
    assert full["verified"] is True, full["violations"]
    assert full["candidates"]["eligible_groups"] == ["B"]
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == total
    assert (
        full["attribution_sensitivity"]["unknown_trials"]
        == (main["attribution_sensitivity"]["unknown_trials"])
    )
    assert main["effective_attempts"][trial] == (2 if target == "705_first" else 1)


@pytest.mark.parametrize("target", ["705_first", "selected_failed"])
@pytest.mark.parametrize("variant", G04_BAD_VARIANTS)
def test_g04_bad_explicit_unknown_is_structurally_rejected_by_both_paths(
    base_frozen, tmp_path, target, variant
):
    directory, pilot, rows, journal, row, other, total = _g04_case(base_frozen, tmp_path, target)
    trial = row["trial_id"]
    row["annotations"] = _g04_annotations(base_frozen, directory, target, row, other, variant)
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    assert main["eligible_groups"] == []
    codes = {item["code"] for item in main["evidence_errors"]}
    assert codes == {"attribution_claim_rejected"}, (variant, main["evidence_errors"])
    assert any(
        item["code"] == "attribution_claim_rejected"
        and item["trial_id"] == trial
        and item["attempt"] == row["attempt"]
        and item["field"] == "annotations"
        for item in main["evidence_errors"]
    )
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert full["candidates"]["eligible_groups"] == []
    full_codes = violation_codes(full)
    expected_full_code = (
        "invalid_attribution_claim" if variant.startswith("kind_") else "attribution_claim_rejected"
    )
    assert expected_full_code in full_codes, (variant, full["violations"])
    assert full["comprehensive_cost"]["comprehensive_total_micro_usd"] == total
    assert main["comprehensive_cost"]["comprehensive_total_micro_usd"] == total
    assert main["effective_attempts"][trial] == (2 if target == "705_first" else 1)
    assert full["effective_attempts"][trial] == (2 if target == "705_first" else 1)
    assert main["groups"]["B"]["trusted"] == 176
    assert full["groups"]["B"]["trusted"] == 176


@pytest.mark.parametrize("target", ["705_first", "selected_failed"])
@pytest.mark.parametrize("variant", ["unknown_empty_refs", "kind_list", "kind_object"])
def test_g04_full_cli_rejects_with_structured_json_and_nonzero_exit(
    base_frozen, tmp_path, target, variant
):
    directory, pilot, rows, journal, row, other, total = _g04_case(base_frozen, tmp_path, target)
    row["annotations"] = _g04_annotations(base_frozen, directory, target, row, other, variant)
    write_jsonl(directory / "attempts.jsonl", rows)
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "evals.knowledge_recompute",
            "--output-root",
            str(directory.parent),
            "--experiment-id",
            directory.name,
            "--full",
            "--pilot-dir",
            str(pilot),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    assert process.returncode == 1
    assert "Traceback" not in process.stderr
    parsed = json.loads(process.stdout)
    assert parsed["verified"] is False
    assert parsed["candidates"]["eligible_groups"] == []
    codes = {item["code"] for item in parsed["violations"]}
    assert (
        "invalid_attribution_claim" if variant.startswith("kind_") else "attribution_claim_rejected"
    ) in codes


@pytest.mark.parametrize("variant", ["row", "decision", "check", "retry", "first"])
def test_r5ar2_workspace_evidence(base_frozen, tmp_path, variant):
    retry_case = variant in {"retry", "first"}
    if retry_case:
        directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base_frozen, tmp_path)
        row = first if variant == "first" else retry
    else:
        directory, pilot = make_case(base_frozen, tmp_path)
        rows, journal = copy.deepcopy(base_frozen["rows"]), base_frozen["journal"]
        row = next(r for r in rows if r["trial_id"] == R5CR3_TRIAL)
    if variant == "first":
        row["completions"] = [{"workspace_version": 2, "status": "unverified", "allowed": False}]
    elif variant == "decision":
        row["completions"][-1]["workspace_version"] = 2
    elif variant == "check":
        row["checks"][0]["workspace_version"] = 2
    else:
        row["workspace_version"] = 2
        assert row["workspace_digest"] == row["completions"][-1]["workspace_digest"]
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    full = run_full(directory, pilot)
    trial = next(t for t in full["trials"] if t["trial_id"] == R5CR3_TRIAL)
    assert full["verified"] is False
    assert "evidence_integrity_violations" in full["candidates"]["groups"]["B"]["reasons"]
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    conflict = variant != "check"
    code = "workspace_version_conflict" if conflict else "completion_evidence_not_verified"
    field = "workspace_version" if conflict else "completions"
    assert any(e["code"] == code and e["field"] == field for e in main["evidence_errors"])
    for report in (main, full):
        assert any(
            e["code"] == code and e["scope"] == f"{R5CR3_TRIAL}:attempt-{row['attempt']}"
            for e in report["violations"]
        )
        assert ("workspace_version_conflict" in violation_codes(report)) == conflict
        assert report["effective_attempts"][R5CR3_TRIAL] == (2 if retry_case else 1)
        stats = report["groups"]["B"]
        assert stats["trusted"] == (176 if variant == "first" else 175)
        assert stats["externally_passed"] == 176
        assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == (
            7751 if retry_case else 7744
        )
        assert stats["unit_cost_micro_usd"] == (1238 if retry_case else 1232) / stats["trusted"]
        if conflict:
            assert stats["judged_internal_successes"] == stats["trusted"]
            assert stats["solved_not_delivered"] == 0
            assert report["missing"] == ([] if variant == "first" else [R5CR3_TRIAL])
            assert report["attribution_sensitivity"]["unknown_trials"] == []
        if variant in {"row", "retry"}:
            assert violation_codes(report) == {code}
    assert trial["internal_evidence_verified"] is (variant == "first")
    assert trial["internal_success"] is (variant == "first")
    if conflict and variant != "first":
        assert trial["trusted_delivery"] is None
        assert code in trial["missing_reasons"]


@pytest.mark.parametrize(
    ("target", "value", "code"),
    [
        ("normal", None, "missing_evidence_field"),
        ("first", None, "missing_evidence_field"),
        ("retry", None, "missing_evidence_field"),
        ("normal", False, "trusted_evidence_summary_mismatch"),
        ("failed", True, "trusted_evidence_summary_mismatch"),
        *[
            ("normal", v, "invalid_trusted_evidence_claim")
            for v in (None, 0, 1, "true", "false", [], {})
        ],
    ],
)
def test_r5ar2_required_trust_summary(base_frozen, tmp_path, target, value, code):
    retry_case = target in {"first", "retry"}
    if retry_case:
        directory, pilot, rows, journal, first, retry = _r5cr3_705_case(base_frozen, tmp_path)
        row = first if target == "first" else retry
    elif target == "failed":
        directory, pilot, rows, journal, row = _g04_selected_failed_case(base_frozen, tmp_path)
    else:
        directory, pilot = make_case(base_frozen, tmp_path)
        rows, journal = copy.deepcopy(base_frozen["rows"]), base_frozen["journal"]
        row = next(r for r in rows if r["trial_id"] == R5CR3_TRIAL)
    if code == "missing_evidence_field":
        del row["trusted_evidence"]
    else:
        row["trusted_evidence"] = value
    write_jsonl(directory / "attempts.jsonl", rows)
    main = _r5cr3_main(base_frozen, directory, pilot, rows, journal)
    full = run_full(directory, pilot)
    assert full["verified"] is False
    assert main["eligible_groups"] == full["candidates"]["eligible_groups"] == []
    assert any(e["field"] == "trusted_evidence" for e in main["evidence_errors"])
    trial = row["trial_id"]
    for report in (main, full):
        assert [
            e["code"]
            for e in report["violations"]
            if e["scope"] == f"{trial}:attempt-{row['attempt']}"
            and e["code"]
            in {
                "missing_evidence_field",
                "invalid_trusted_evidence_claim",
                "trusted_evidence_summary_mismatch",
            }
        ] == [code]
        assert report["groups"][row["group"]]["trusted"] == (
            175 if target in {"first", "failed"} else 176
        )
        assert report["effective_attempts"][trial] == (2 if target == "retry" else 1)
        assert report["comprehensive_cost"]["comprehensive_total_micro_usd"] == (
            7751 if retry_case else 7744
        )
        if target in {"normal", "retry"}:
            assert not report["missing"]
            assert not report["attribution_sensitivity"]["unknown_trials"]
            assert report["attribution_sensitivity"]["promotion_blocked"] is False
