"""P2-01: verified failure attribution, six offline fixture classes and sensitivity."""

from __future__ import annotations

import hashlib
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from evals.graders import CheckResult
from evals.knowledge_analysis import analyze, judged
from evals.knowledge_attribution import (
    SCHEMA,
    assertion_failure_kind,
    digest,
    record_input,
    verify_annotation,
)
from evals.knowledge_experiment import outcome_from_evidence, schedule
from evals.runner import _external_resolution


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def record(target, files, diff, exit_code, result):
    rec = {
        "files": {path: sha(text) for path, text in files.items()},
        "diff_sha256": sha(diff),
        "target": target,
        "exit_code": exit_code,
        "result": result,
    }
    rec["input_sha256"] = record_input(rec)
    return rec


def check(kind, rec):
    return {
        "name": rec["target"],
        "kind": kind,
        "input_sha256": rec["input_sha256"],
        "exit_code": rec["exit_code"],
        "result": rec["result"],
    }


RELEVANCE = {"relevant_rag": ["guide.md"], "relevant_memory": []}
RETRIEVAL = [
    {
        "run_id": "run-1",
        "seq": 1,
        "kind": "rag",
        "channel": "ground",
        "status": "ok_empty",
        "candidates": 0,
        "query_sha256": sha("compatibility"),
        "source_ids": [],
    }
]
REQUESTS = [{"run_id": "run-1", "seq": 2, "state": "returned", "source_ids": []}]


def context(**overrides):
    base = {
        "experiment_id": "eval-004-000000000001",
        "task_id": "u1/t1",
        "trial_id": "formal/u1/t1/B",
        "run_id": "run-1",
        "attempt": 1,
        "workspace_version": 3,
        "workspace_digest": "b" * 64,
        "snapshot_digest": "a" * 64,
        "contract_sha256": "c" * 64,
        "reference_sha256": "d" * 64,
        "relevance_sha256": digest(RELEVANCE),
        "retrieval_sha256": digest(RETRIEVAL),
        "requests_sha256": digest(REQUESTS),
    }
    base.update(overrides)
    return base


def empty_document(ctx=None, **overrides):
    ctx = ctx or context()
    original = record(
        "tests/test_public.py", {"tests/test_public.py": "assert answer() == 42\n"}, "", 0, "passed"
    )
    doc = {
        "schema": SCHEMA,
        "kind": "wrong_additional_assertion",
        "stage": "supplementary_test",
        **{key: ctx[key] for key in ctx},
        "check": check("original_test", original),
        "tests": {"original": original, "supplementary": None, "external": None},
        "assertion": None,
        "timeline": None,
    }
    doc.update(overrides)
    return doc


def supplementary_wrong(ctx):
    supp = record(
        "tests/test_added.py",
        {"tests/test_added.py": "assert answer() == -1\n"},
        "+def test_added(): assert answer() == -1\n",
        1,
        "failed",
    )
    original = empty_document(ctx)["tests"]["original"]
    external = record("hidden:external-grader", {}, "", 0, "passed")
    comparison = {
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
    return empty_document(
        ctx,
        kind="wrong_additional_assertion",
        stage="supplementary_test",
        check=check("supplementary_test", supp),
        tests={"original": original, "supplementary": supp, "external": external},
        assertion={"reference_passed": False, "tested_passed": False},
        support={"comparison": comparison},
    )


def supplementary_correct(ctx):
    supp = record(
        "tests/test_added.py",
        {"tests/test_added.py": "assert answer() == 42\n"},
        "+def test_added(): assert answer() == 42\n",
        1,
        "failed",
    )
    original = empty_document(ctx)["tests"]["original"]
    external = record("hidden:external-grader", {}, "", 1, "failed")
    comparison = {
        "assertion_input_sha256": supp["input_sha256"],
        "reference": {
            "implementation_sha256": ctx["reference_sha256"],
            "input_sha256": supp["input_sha256"],
            "result": "passed",
            "exit_code": 0,
        },
        "tested": {
            "implementation_sha256": ctx["workspace_digest"],
            "input_sha256": supp["input_sha256"],
            "result": "failed",
            "exit_code": 1,
        },
    }
    return empty_document(
        ctx,
        kind="correct_assertion",
        stage="implementation",
        check=check("supplementary_test", supp),
        tests={"original": original, "supplementary": supp, "external": external},
        assertion={"reference_passed": True, "tested_passed": False},
        support={"comparison": comparison},
    )


def original_failure(ctx):
    failed = record(
        "tests/test_public.py", {"tests/test_public.py": "assert answer() == 42\n"}, "", 1, "failed"
    )
    return empty_document(
        ctx,
        kind="original_test",
        stage="original_test",
        check=check("original_test", failed),
        tests={**empty_document(ctx)["tests"], "original": failed},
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


def external_edit(ctx):
    return empty_document(
        ctx,
        kind="stale_workspace",
        stage="workspace",
        timeline=[
            {"version": 2, "digest": "1" * 64},
            {"version": 3, "digest": ctx["workspace_digest"]},
        ],
        support={
            "external_source": {
                "source": "workspace_watcher",
                "event_sha256": sha("external-change-event"),
                "changed_paths": ["src/source.py"],
                "workspace_version": ctx["workspace_version"],
                "workspace_digest": ctx["workspace_digest"],
            }
        },
    )


def retrieval_error(ctx):
    failed = record("retrieval:ground", {}, "", 1, "failed")
    return empty_document(
        ctx,
        kind="retrieval",
        stage="retrieval",
        check=check("external_grader", failed),
        tests={**empty_document(ctx)["tests"], "external": failed},
        support={
            "relevant": RELEVANCE,
            "retrieval": RETRIEVAL,
            "requests": REQUESTS,
            "missed": ["guide.md"],
        },
    )


def grader_fault(ctx):
    unavailable = record("hidden:external-grader", {}, "", None, "unavailable")
    return empty_document(
        ctx,
        kind="unknown",
        stage="grading",
        check=check("external_grader", unavailable),
        tests={**empty_document(ctx)["tests"], "external": unavailable},
    )


def write_document(root: Path, name: str, doc: dict) -> str:
    path = root / "attributions" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    path.write_bytes(raw)
    return f"attributions/{name}#{hashlib.sha256(raw).hexdigest()}"


def claim(kind, *refs):
    return {"kind": kind, "evidence_refs": list(refs)}


def test_fixture_correct_implementation_with_wrong_supplementary_test(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    ref = write_document(root, "wrong.json", supplementary_wrong(ctx))
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[claim("wrong_additional_assertion", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert row["external_resolved"] is True
    assert row["trusted_evidence"] is False
    assert set(row["failure_tags"]) == {"wrong_additional_assertion", "solved_not_delivered"}
    assert row["primary_failure_stage"] == "supplementary_test"
    assert row["failure_stages"] == ["supplementary_test"]
    assert row["attribution"]["claims"][0]["verified"] is True
    assert row["attribution"]["claims"][0]["refs"][0]["verified"] is True
    assert row["attribution"]["claims"][0]["refs"][0]["sha256"] == ref.split("#")[1]
    # The raw claim is kept separately from the verified attribution.
    assert row["annotations"][0]["evidence_refs"] == [ref]


def test_fixture_wrong_implementation_with_correct_supplementary_test(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    ref = write_document(root, "correct.json", supplementary_correct(ctx))
    row = outcome_from_evidence(
        status="succeeded",
        completion_status="verified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=False,
        annotations=[claim("correct_assertion", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert row["external_resolved"] is False
    assert {"implementation_failure", "false_success"} <= set(row["failure_tags"])
    assert "unattributed" not in row["failure_tags"]
    assert row["primary_failure_stage"] == "implementation"


def test_fixture_original_test_failure_is_not_a_new_test_failure(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    doc = original_failure(ctx)
    ref = write_document(root, "original.json", doc)
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=False,
        annotations=[claim("original_test", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert set(row["failure_tags"]) == {"original_test_failure"}
    assert row["primary_failure_stage"] == "original_test"
    verified = row["attribution"]["claims"][0]["refs"][0]
    assert verified["verified"] is True
    # The original test and the supplementary test are recorded separately.
    original = doc["tests"]["original"]
    supplementary = doc["tests"]["supplementary"]
    assert original["result"] == "failed" and supplementary is None
    assert original["files"] == {"tests/test_public.py": sha("assert answer() == 42\n")}


def test_fixture_external_edit_invalidates_old_version_evidence(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    doc = external_edit(ctx)
    ref = write_document(root, "external.json", doc)
    old_checks = [
        {
            "evidence_id": "check-old",
            "check_id": "required",
            "source": "harness",
            "status": "passed",
            "exit_code": 0,
            "isolation": "readonly",
            "workspace_version": 2,
            "files_digest": "1" * 64,
        }
    ]
    old_completions = [
        {
            "status": "verified",
            "allowed": True,
            "evidence_ids": ["check-old"],
            "workspace_version": 2,
            "workspace_digest": "1" * 64,
        }
    ]
    row = outcome_from_evidence(
        status="succeeded",
        completion_status="verified",
        final_digest=ctx["snapshot_digest"],
        completions=old_completions,
        checks=old_checks,
        external_resolved=True,
        annotations=[claim("stale_workspace", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert row["trusted_evidence"] is False  # old completion evidence for version 2 is invalid
    assert "external_modification" in row["failure_tags"]
    assert row["primary_failure_stage"] == "workspace"
    # A stale document that itself points at the old version no longer verifies.
    stale_ctx = context(workspace_version=2, workspace_digest="1" * 64)
    result = verify_annotation(root, claim("stale_workspace", ref), stale_ctx)
    assert result["verified"] is False


def test_fixture_retrieval_error_and_wrong_supplementary_test_coexist(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    docs = {
        "retrieval.json": retrieval_error(ctx),
        "wrong.json": supplementary_wrong(ctx),
    }
    refs = []
    for name, doc in docs.items():
        refs.append(write_document(root, name, doc))
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[
            claim("retrieval", refs[0]),
            claim("wrong_additional_assertion", refs[1]),
        ],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    tags = set(row["failure_tags"])
    assert {"retrieval_failure", "wrong_additional_assertion"} <= tags
    assert "solved_not_delivered" in tags
    assert row["primary_failure_stage"] == "retrieval"
    assert set(row["failure_stages"]) == {"retrieval", "supplementary_test"}
    assert [c["verified"] for c in row["attribution"]["claims"]] == [True, True]


def test_fixture_grader_fault_is_unknown_external_not_solved_failure(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    ref = write_document(root, "fault.json", grader_fault(ctx))
    checks = [
        {
            "evidence_id": "check-current",
            "check_id": "required",
            "source": "harness",
            "status": "passed",
            "exit_code": 0,
            "isolation": "readonly",
            "workspace_version": ctx["workspace_version"],
            "files_digest": ctx["workspace_digest"],
        }
    ]
    completions = [
        {
            "status": "verified",
            "allowed": True,
            "evidence_ids": ["check-current"],
            "workspace_version": ctx["workspace_version"],
            "workspace_digest": ctx["workspace_digest"],
        }
    ]
    row = outcome_from_evidence(
        status="succeeded",
        completion_status="verified",
        final_digest=ctx["snapshot_digest"],
        completions=completions,
        checks=checks,
        external_resolved=None,
        annotations=[claim("unknown", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert row["trusted_evidence"] is True
    assert row["external_resolved"] is None
    assert set(row["failure_tags"]) == {"external_unavailable", "unattributed"}
    assert row["primary_failure_stage"] == "grading"
    # external grading unknown: missing, neither a solved failure nor a zero hit.
    assert judged(row) is None
    assert "retrieval" not in row


def test_nonempty_evidence_refs_without_original_document_are_not_trusted(tmp_path):
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest="a" * 64,
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[claim("wrong_additional_assertion", "attributions/missing.json#" + "0" * 64)],
        human_required=False,
        safety_events=[],
    )
    assert "wrong_additional_assertion" not in row["failure_tags"]
    assert "unattributed" in row["failure_tags"]
    assert row["attribution"]["rejected"] == 1
    assert row["attribution"]["claims"][0]["verified"] is False


# ---------------------------------------------------------------------------
# Reference verification controls
# ---------------------------------------------------------------------------

IDENTITY_MUTATIONS = {
    "experiment_id": "eval-004-000000000002",
    "task_id": "u2/t1",
    "trial_id": "formal/u2/t1/B",
    "run_id": "run-2",
    "attempt": 2,
    "workspace_version": 4,
    "workspace_digest": "9" * 64,
    "snapshot_digest": "8" * 64,
    "contract_sha256": "7" * 64,
    "reference_sha256": "6" * 64,
}


@pytest.mark.parametrize("field", sorted(IDENTITY_MUTATIONS))
def test_attribution_document_must_match_every_trial_identity_field(field, tmp_path):
    ctx = context()
    doc = supplementary_wrong(ctx)
    doc[field] = IDENTITY_MUTATIONS[field]
    root = tmp_path / "evidence"
    ref = write_document(root, "t.json", doc)
    result = verify_annotation(root, claim("wrong_additional_assertion", ref), ctx)
    assert result["verified"] is False
    assert result["tags"] == []


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("check", "name"),
        ("check", "input_sha256"),
        ("check", "exit_code"),
        ("check", "result"),
    ],
)
def test_attribution_check_identity_input_and_result_are_verified(tmp_path, path, value):
    ctx = context()
    doc = supplementary_wrong(ctx)
    if value == "name":
        doc["check"]["name"] = "tests/test_other.py"
    elif value == "input_sha256":
        doc["check"]["input_sha256"] = "f" * 64
    elif value == "exit_code":
        doc["check"]["exit_code"] = 0
    else:
        doc["check"]["result"] = "passed"
    root = tmp_path / "evidence"
    ref = write_document(root, "bad.json", doc)
    result = verify_annotation(root, claim("wrong_additional_assertion", ref), ctx)
    assert result["verified"] is False


def test_attribution_document_must_prove_its_claim(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    # A passing supplementary test does not prove a wrong additional assertion.
    doc = supplementary_wrong(ctx)
    doc["tests"]["supplementary"].update(result="passed", exit_code=0)
    doc["check"].update(result="passed", exit_code=0)
    result = verify_annotation(
        root, claim("wrong_additional_assertion", write_document(root, "a.json", doc)), ctx
    )
    assert result["verified"] is False
    # Swapped reference/tested outcome does not prove an implementation failure.
    doc = supplementary_correct(ctx)
    doc["assertion"] = {"reference_passed": False, "tested_passed": False}
    result = verify_annotation(
        root, claim("correct_assertion", write_document(root, "b.json", doc)), ctx
    )
    assert result["verified"] is False
    # A document of a different kind cannot be substituted for the claim.
    doc = supplementary_correct(ctx)
    result = verify_annotation(
        root, claim("wrong_additional_assertion", write_document(root, "c.json", doc)), ctx
    )
    assert result["verified"] is False


def test_attribution_reference_rejects_missing_digest_changed_and_traversal(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    doc = supplementary_wrong(ctx)
    ref = write_document(root, "t.json", doc)
    good = claim("wrong_additional_assertion", ref)
    assert verify_annotation(root, good, ctx)["verified"] is True
    # missing original
    missing = claim("wrong_additional_assertion", "attributions/missing.json#" + "0" * 64)
    assert verify_annotation(root, missing, ctx)["verified"] is False
    # declared digest changed
    changed = claim("wrong_additional_assertion", ref.split("#")[0] + "#" + "f" * 64)
    assert verify_annotation(root, changed, ctx)["verified"] is False
    # original changed after the reference was recorded
    path = root / "attributions" / "t.json"
    before = path.read_bytes()
    path.write_bytes(before + b" ")
    assert verify_annotation(root, good, ctx)["verified"] is False
    path.write_bytes(before)
    # traversal / absolute / backslash / colon / bad digest / duplicate refs
    for bad in (
        "../outside.json#" + "0" * 64,
        "attributions/../../outside.json#" + "0" * 64,
        "/abs.json#" + "0" * 64,
        "attributions\\t.json#" + "0" * 64,
        "C:attributions/t.json#" + "0" * 64,
        "attributions/t.json#" + "z" * 64,
        "attributions/t.json",
    ):
        result = verify_annotation(root, claim("wrong_additional_assertion", bad), ctx)
        assert result["verified"] is False
    duplicate = claim("wrong_additional_assertion", ref, ref)
    assert verify_annotation(root, duplicate, ctx)["verified"] is False
    empty = {"kind": "wrong_additional_assertion", "evidence_refs": []}
    assert verify_annotation(root, empty, ctx)["verified"] is False
    bogus = {"kind": "bogus", "evidence_refs": [ref]}
    assert verify_annotation(root, bogus, ctx)["verified"] is False
    bad_ref = claim("wrong_additional_assertion", {"x": 1})
    assert verify_annotation(root, bad_ref, ctx)["verified"] is False


def test_attribution_reference_rejects_linked_replacement(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    doc = supplementary_wrong(ctx)
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf8")
    (outside / "t.json").write_bytes(raw)
    ref = f"attributions/t.json#{hashlib.sha256(raw).hexdigest()}"
    link = root / "attributions"
    if link.exists():
        raise AssertionError("unexpected existing attributions")
    if __import__("os").name == "nt":
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            pytest.skip("junction creation unavailable")
    else:
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError:
            pytest.skip("symlink creation unavailable")
    try:
        result = verify_annotation(root, claim("wrong_additional_assertion", ref), ctx)
        assert result["verified"] is False
    finally:
        if link.exists():
            if __import__("os").name == "nt":
                subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True)
            else:
                link.unlink()


def test_attribution_rejects_forged_kind_and_wrong_assertion_direction():
    assert assertion_failure_kind("failed", False, False) == "wrong_additional_assertion"
    assert assertion_failure_kind("failed", True, False) == "correct_assertion"
    # passing assertion, unavailable execution or contradictory outcomes do not prove a claim
    assert assertion_failure_kind("passed", True, False) is None
    assert assertion_failure_kind("unavailable", False, False) is None
    assert assertion_failure_kind("timeout", True, False) is None
    assert assertion_failure_kind("failed", True, True) is None


def test_definite_failure_mixed_with_timeout_still_has_verified_label(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    ref = write_document(root, "orig.json", original_failure(ctx))
    spec_fail = {"type": "tests_pass"}
    spec_timeout = {"type": "python", "code": "assert True"}
    verdict = _external_resolution(
        [spec_fail, spec_timeout],
        [
            CheckResult("tests_pass", False, "failed"),
            CheckResult("python", False, "timeout", unavailable=True),
        ],
    )
    assert verdict is False
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=verdict,
        annotations=[claim("original_test", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert "original_test_failure" in row["failure_tags"]
    assert "unattributed" not in row["failure_tags"]


def test_grade_terminal_raw_verdict_drives_verified_attribution(tmp_path, monkeypatch):
    from agent.config import Settings
    from evals import experiment_grading
    from evals.knowledge_experiment import grade_terminal

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "answer.py").write_text("def answer():\n    return 42\n", encoding="utf8")
    digest = experiment_grading.fingerprint(workspace)
    task = {
        "id": "p2-01",
        "checks": [{"type": "tests_intact"}, {"type": "tests_pass"}, {"type": "python"}],
    }
    outcomes = {}

    def check(spec, view, result, **kwargs):
        kind = spec["type"]
        if kind == "tests_intact":
            return CheckResult("tests_intact", True)
        if kind == "tests_pass":
            return CheckResult("tests_pass", outcomes["public_passed"])
        return CheckResult(
            "python(hidden)",
            outcomes["hidden_passed"],
            "",
            unavailable=outcomes["hidden_unavailable"],
        )

    monkeypatch.setattr(experiment_grading, "run_check", check)
    settings = Settings.model_construct(sandbox="docker")
    outcomes = {"public_passed": True, "hidden_passed": True, "hidden_unavailable": False}
    verdict, evidence = grade_terminal(task, tmp_path, digest, settings)
    assert verdict is True and [item["passed"] for item in evidence] == [True, True, True]

    # A hidden check that is unavailable leaves the external verdict unknown.
    outcomes = {"public_passed": True, "hidden_passed": False, "hidden_unavailable": True}
    verdict, evidence = grade_terminal(task, tmp_path, digest, settings)
    assert verdict is None and evidence[-1].get("unavailable") is True
    ctx = context(snapshot_digest=digest, workspace_digest=digest)
    root = tmp_path / "evidence"
    ref = write_document(root, "fault.json", grader_fault(ctx))
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=digest,
        completions=[],
        checks=[],
        external_resolved=verdict,
        annotations=[claim("unknown", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=digest,
        evidence_dir=root,
        context=ctx,
    )
    assert set(row["failure_tags"]) == {"external_unavailable", "unattributed"}
    assert row["attribution"]["claims"][0]["verified"] is True

    # A correct additional assertion fails on the tested implementation: raw verdict False.
    outcomes = {"public_passed": False, "hidden_passed": False, "hidden_unavailable": False}
    verdict, evidence = grade_terminal(task, tmp_path, digest, settings)
    assert verdict is False and any(item["passed"] is False for item in evidence)
    ref = write_document(root, "correct.json", supplementary_correct(ctx))
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=digest,
        completions=[],
        checks=[],
        external_resolved=verdict,
        annotations=[claim("correct_assertion", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=digest,
        evidence_dir=root,
        context=ctx,
    )
    assert "implementation_failure" in row["failure_tags"]
    assert "unattributed" not in row["failure_tags"]


def test_attribution_documents_are_data_not_commands(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    marker = tmp_path / "marker"
    doc = supplementary_wrong(ctx)
    doc["command"] = f"echo pwned > {marker}"
    doc["tests"]["supplementary"]["command"] = f"echo pwned > {marker}"
    ref = write_document(root, "cmd.json", doc)
    result = verify_annotation(root, claim("wrong_additional_assertion", ref), ctx)
    assert result["verified"] is True
    assert not marker.exists()


# ---------------------------------------------------------------------------
# Unknown attribution sensitivity
# ---------------------------------------------------------------------------


def outcome(spec, **overrides):
    row = {
        "trial_id": spec["trial_id"],
        "attempt": 1,
        "status": "succeeded",
        "completion_status": "verified",
        "final_digest": "a" * 64,
        "trusted_evidence": True,
        "external_resolved": True,
        "human_required": False,
        "safety_events": [],
        "retrieval": [],
        "latency_ms": 10,
        "cost_micro_usd": 0,
    }
    row.update(overrides)
    return row


def formal_plan():
    units = [
        dict(id=f"{s}{i}", stratum=s, targets=["t1", "t2"] if s in ("M", "RM") else ["t1"])
        for s in ("R", "M", "RM", "N")
        for i in range(16 if s == "N" else 32)
    ]
    return schedule(units, "formal")


def formal_rows(plan):
    return [
        dict(
            outcome(spec, cost_micro_usd=7 if spec["group"] == "B" else 10),
            experiment_id="eval-004-000000000000",
            resource_cost_micro_usd=1 if spec["group"] == "B" else 2,
        )
        for spec in plan
    ]


def write_zero_one_off_cost(directory, experiment_id="eval-004-000000000000"):
    doc = {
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
    (directory / "comprehensive-cost.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def cost_journal(rows):
    journal = [{"kind": "start", "at": 0}]
    for index, row in enumerate(rows):
        journal.append(
            {
                "kind": "reserve",
                "id": f"j{index}",
                "trial": row["trial_id"],
                "attempt": 1,
                "amount": row["cost_micro_usd"],
            }
        )
        journal.append(
            {
                "kind": "settle",
                "id": f"j{index}",
                "trial": row["trial_id"],
                "attempt": 1,
                "amount": row["cost_micro_usd"],
            }
        )
    journal.append({"kind": "end", "seconds": 1})
    return journal


def failed_unattributed(spec, row):
    return dict(
        row,
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        failure_tags=["unattributed"],
    )


def test_unknown_attribution_sensitivity_blocks_harm_and_gain_flip():
    plan = formal_plan()
    rows = formal_rows(plan)
    assert analyze(plan, rows)["attribution_sensitivity"]["promotion_blocked"] is False
    # Unknown attribution covers every failed D row: failure end shows harm,
    # success end is all-pass; the conclusion may flip so promotion is blocked.
    broken = deepcopy(rows)
    targets = [i for i, spec in enumerate(plan) if spec["group"] == "D"]
    for index in targets:
        broken[index] = failed_unattributed(plan[index], broken[index])
    report = analyze(plan, broken)
    sensitivity = report["attribution_sensitivity"]
    assert sensitivity["unknown_trials"] == sorted(plan[i]["trial_id"] for i in targets)
    assert sensitivity["promotion_blocked"] is True
    assert "rag" in sensitivity["flips"]["harm"]
    # The raw statistics are preserved unchanged.
    for name in ("estimate", "interval", "decision"):
        assert report["effects"]["rag"][name] == sensitivity["original"]["rag"][name]
    # Failure end equals the reported statistic; success end flips it.
    assert sensitivity["failure_end"]["rag"]["estimate"] == report["effects"]["rag"]["estimate"]
    assert sensitivity["success_end"]["rag"]["estimate"] == 0
    assert report["eligible_groups"] == []
    # A failed control group turns a gain into no gain when it might have succeeded.
    flipped = deepcopy(rows)
    for index, spec in enumerate(plan):
        if spec["group"] == "A":
            flipped[index] = failed_unattributed(spec, flipped[index])
    gain = analyze(plan, flipped)["attribution_sensitivity"]
    assert gain["promotion_blocked"] is True
    assert "rag_only" in gain["flips"]["gain"]


def test_unknown_attribution_sensitivity_blocks_combination_selection_flip(tmp_path):
    plan = formal_plan()
    rows = formal_rows(plan)
    write_zero_one_off_cost(tmp_path)
    journal = cost_journal(rows)
    baseline = analyze(plan, rows, journal=journal, frozen_dir=tmp_path)["attribution_sensitivity"]
    assert baseline["promotion_blocked"] is False
    assert baseline["would_qualify"]["original"] == ["B"]
    broken = deepcopy(rows)
    n_rows = [i for i, spec in enumerate(plan) if spec["stratum"] == "N" and spec["group"] == "B"]
    for index in n_rows[:2]:
        broken[index] = failed_unattributed(plan[index], broken[index])
    report = analyze(plan, broken, journal=journal, frozen_dir=tmp_path)
    sensitivity = report["attribution_sensitivity"]
    assert sensitivity["promotion_blocked"] is True
    assert sensitivity["flips"]["selection"]
    assert report["eligible_groups"] == []
    assert sensitivity["would_qualify"]["original"] == []
    assert sensitivity["would_qualify"]["success"] == ["B"]


# ---------------------------------------------------------------------------
# R5-C: facts are not causes; category-specific support is required
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "stage", "claimed_tag"),
    [
        ("retrieval", "retrieval", "retrieval_failure"),
        ("wrong_application", "application", "wrong_application"),
        ("not_submitted", "submission", "submission_or_recovery_failure"),
    ],
)
def test_plain_failed_external_grader_cannot_masquerade_as_cause(
    tmp_path, kind, stage, claimed_tag
):
    ctx = context()
    root = tmp_path / "evidence"
    failed = record("external:grader", {}, "", 1, "failed")
    doc = empty_document(
        ctx,
        kind=kind,
        stage=stage,
        check=check("external_grader", failed),
    )
    doc["tests"]["external"] = failed
    doc["support"] = None
    ref = write_document(root, "disguised.json", doc)
    result = verify_annotation(root, claim(kind, ref), ctx)
    assert result["verified"] is False
    assert result["tags"] == []
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=False,
        annotations=[claim(kind, ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert claimed_tag not in row["failure_tags"]
    assert "unattributed" in row["failure_tags"]


@pytest.mark.parametrize(
    "builder",
    [supplementary_wrong, supplementary_correct, original_failure, external_edit, retrieval_error],
)
def test_causal_claims_require_category_specific_support(tmp_path, builder):
    ctx = context()
    doc = builder(ctx)
    doc.pop("support", None)
    root = tmp_path / "evidence"
    ref = write_document(root, "missing-support.json", doc)
    result = verify_annotation(root, claim(doc["kind"], ref), ctx)
    assert result["verified"] is False
    assert result["tags"] == []


def test_result_fact_alone_adds_unattributed_and_enters_sensitivity():
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest="a" * 64,
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[],
        human_required=False,
        safety_events=[],
    )
    assert set(row["failure_tags"]) == {"solved_not_delivered", "unattributed"}
    plan = formal_plan()
    rows = formal_rows(plan)
    index = next(i for i, spec in enumerate(plan) if spec["group"] == "D")
    rows[index] = outcome(
        plan[index],
        status="failed",
        completion_status="unverified",
        trusted_evidence=False,
        failure_tags=row["failure_tags"],
    )
    sensitivity = analyze(plan, rows)["attribution_sensitivity"]
    assert plan[index]["trial_id"] in sensitivity["unknown_trials"]


def test_reference_timeout_cannot_prove_wrong_additional_assertion(tmp_path):
    ctx = context()
    doc = supplementary_wrong(ctx)
    doc["support"]["comparison"]["reference"].update(result="timeout", exit_code=None)
    root = tmp_path / "evidence"
    ref = write_document(root, "timeout.json", doc)
    result = verify_annotation(root, claim("wrong_additional_assertion", ref), ctx)
    assert result["verified"] is False
    assert result["tags"] == []
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[claim("wrong_additional_assertion", ref)],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    assert "wrong_additional_assertion" not in row["failure_tags"]
    assert "unattributed" in row["failure_tags"]


def test_conflicting_causes_are_unattributed_not_guessed(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    wrong_ref = write_document(root, "wrong.json", supplementary_wrong(ctx))
    correct_ref = write_document(root, "correct.json", supplementary_correct(ctx))
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest=ctx["snapshot_digest"],
        completions=[],
        checks=[],
        external_resolved=True,
        annotations=[
            claim("wrong_additional_assertion", wrong_ref),
            claim("correct_assertion", correct_ref),
        ],
        human_required=False,
        safety_events=[],
        workspace_digest=ctx["workspace_digest"],
        evidence_dir=root,
        context=ctx,
    )
    tags = set(row["failure_tags"])
    assert "unattributed" in tags
    assert "wrong_additional_assertion" not in tags
    assert "implementation_failure" not in tags
    assert "solved_not_delivered" in tags
    assert row["attribution"]["conflicts"] == [["correct_assertion", "wrong_additional_assertion"]]
    assert all(c["verified"] for c in row["attribution"]["claims"])


def test_valid_not_injected_support_requires_recall_request_difference(tmp_path):
    recalled = [dict(RETRIEVAL[0], status="ok_hit", candidates=1, source_ids=["guide.md"])]
    empty_request = [dict(REQUESTS[0], source_ids=[])]
    ctx = context(
        retrieval_sha256=digest(recalled),
        requests_sha256=digest(empty_request),
    )
    doc = empty_document(
        ctx,
        kind="not_injected",
        stage="injection",
        support={
            "retrieval": recalled,
            "requests": empty_request,
            "recalled": ["guide.md"],
            "not_in_request": ["guide.md"],
            "pruning_basis": "context_budget",
        },
    )
    root = tmp_path / "evidence"
    ref = write_document(root, "not-injected.json", doc)
    result = verify_annotation(root, claim("not_injected", ref), ctx)
    assert result["verified"] is True
    assert result["tags"] == ["injection_failure"]
    # If the recalled material is present in the returned request, the loss claim is rejected.
    injected_request = [dict(REQUESTS[0], source_ids=["guide.md"])]
    bad_ctx = context(
        retrieval_sha256=digest(recalled),
        requests_sha256=digest(injected_request),
    )
    bad = json.loads(json.dumps(doc))
    bad.update({key: bad_ctx[key] for key in ("retrieval_sha256", "requests_sha256")})
    bad["support"]["requests"] = injected_request
    bad_ref = write_document(root, "not-injected-bad.json", bad)
    assert verify_annotation(root, claim("not_injected", bad_ref), bad_ctx)["verified"] is False


def test_g04_explicit_unknown_requires_verifiable_refs(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    good_ref = write_document(root, "unknown.json", grader_fault(ctx))
    good = verify_annotation(root, claim("unknown", good_ref), ctx)
    assert good["verified"] is True
    assert good["tags"] == ["unattributed"]
    assert good["reasons"] == []

    bad_claims = [
        claim("unknown"),
        claim("unknown", "attributions/missing.json#" + "0" * 64),
        claim("unknown", good_ref.rsplit("#", 1)[0] + "#" + "0" * 64),
    ]
    for bad in bad_claims:
        result = verify_annotation(root, bad, ctx)
        assert result["verified"] is False
        assert result["tags"] == []
        assert result["reasons"]
    wrong_identity = verify_annotation(
        root, claim("unknown", good_ref), {**ctx, "run_id": "g04-other-run"}
    )
    assert wrong_identity["verified"] is False
    assert wrong_identity["reasons"]


@pytest.mark.parametrize("kind", [[], {}, None, 7, True])
def test_g04_non_text_annotation_kind_is_rejected_without_raising(tmp_path, kind):
    ctx = context()
    root = tmp_path / "evidence"
    ref = write_document(root, "unknown.json", grader_fault(ctx))
    result = verify_annotation(root, {"kind": kind, "evidence_refs": [ref]}, ctx)
    assert result["verified"] is False
    assert result["tags"] == []
    assert result["kind"] is None
    assert result["reasons"]


def test_g04_non_text_original_kind_is_rejected_without_raising(tmp_path):
    ctx = context()
    root = tmp_path / "evidence"
    doc = grader_fault(ctx)
    doc["kind"] = []
    ref = write_document(root, "unknown-bad-kind.json", doc)
    result = verify_annotation(root, claim("unknown", ref), ctx)
    assert result["verified"] is False
    assert result["tags"] == []
    assert result["reasons"]


def test_valid_wrong_application_requires_injected_material_and_contract(tmp_path):
    injected = [dict(REQUESTS[0], source_ids=["guide.md"])]
    ctx = context(requests_sha256=digest(injected))
    doc = empty_document(
        ctx,
        kind="wrong_application",
        stage="application",
        support={
            "requests": injected,
            "material_ids": ["guide.md"],
            "contract_sha256": ctx["contract_sha256"],
            "implementation_sha256": ctx["workspace_digest"],
            "conflict": "the implementation contradicts the injected contract clause",
        },
    )
    root = tmp_path / "evidence"
    ref = write_document(root, "wrong-application.json", doc)
    result = verify_annotation(root, claim("wrong_application", ref), ctx)
    assert result["verified"] is True
    assert result["tags"] == ["wrong_application"]
    bad = json.loads(json.dumps(doc))
    bad["support"]["material_ids"] = ["not-injected-source"]
    bad_ref = write_document(root, "wrong-application-bad.json", bad)
    assert verify_annotation(root, claim("wrong_application", bad_ref), ctx)["verified"] is False
