"""EVAL-004 failure attribution: verified evidence references and six fixture classes.

An annotation is only a raw claim.  A claim contributes a failure tag only when
every one of its references resolves to an immutable original document inside
the controlled evidence directory and that document proves the claim for the
frozen trial, run, attempt and terminal snapshot being classified.  Documents
are data: this module never executes commands or tests found in them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

SCHEMA = "eval-004-attribution-v1"
SHA256 = re.compile(r"[0-9a-f]{64}")
RESULTS = ("passed", "failed", "timeout", "unavailable")
CHECK_KINDS = ("original_test", "supplementary_test", "external_grader")
STAGE_PRIORITY = (
    "workspace",
    "retrieval",
    "original_test",
    "supplementary_test",
    "implementation",
    "injection",
    "application",
    "submission",
    "grading",
)
IDENTITY_FIELDS = (
    "experiment_id",
    "task_id",
    "trial_id",
    "run_id",
    "attempt",
    "workspace_version",
    "workspace_digest",
    "snapshot_digest",
    "contract_sha256",
    "reference_sha256",
)
FAILURE_TAGS = {
    "wrong_additional_assertion": "wrong_additional_assertion",
    "correct_assertion": "implementation_failure",
    "original_test": "original_test_failure",
    "stale_workspace": "external_modification",
    "retrieval": "retrieval_failure",
    "not_injected": "injection_failure",
    "wrong_application": "wrong_application",
    "not_submitted": "submission_or_recovery_failure",
    "unknown": "unattributed",
}
FACT_TAGS = frozenset(
    {"solved_not_delivered", "external_unavailable", "false_success", "human_required"}
)
CAUSE_TAGS = frozenset(tag for tag in FAILURE_TAGS.values() if tag != "unattributed")
CONFLICTING_KINDS = (
    frozenset({"wrong_additional_assertion", "correct_assertion"}),
    frozenset({"wrong_additional_assertion", "original_test"}),
)
MAX_DOCUMENT_BYTES = 1_048_576


class AttributionError(ValueError):
    """An attribution claim or its original document did not verify."""


def digest(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(value.encode("utf8")).hexdigest()


def record_input(record):
    """Digest of the executed test input: file digests, diff and execution target."""
    return digest(
        {
            "files": record["files"],
            "diff_sha256": record["diff_sha256"],
            "target": record["target"],
        }
    )


def assertion_failure_kind(result, reference_passed, tested_passed):
    """Classify a new assertion run against the reference and tested implementations.

    Only a definite failed execution proves an assertion.  A conflict with the
    reference is a wrong additional assertion; a correct assertion fails only on
    the tested implementation.  Timeouts or unavailable executions prove nothing.
    """
    if result != "failed":
        return None
    if reference_passed is False:
        return "wrong_additional_assertion"
    if reference_passed is True and tested_passed is False:
        return "correct_assertion"
    return None


def _sha(value, field):
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise AttributionError(f"invalid sha256 for {field}")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise AttributionError(f"invalid {field}")


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise AttributionError(f"invalid {field}")


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise AttributionError("unsafe evidence reference path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or any(
            part in ("", ".", "..") or part.startswith(".") or part.rstrip(" .") != part
            for part in path.parts
        )
    ):
        raise AttributionError("unsafe evidence reference path")
    return path


def _split_ref(ref):
    if not isinstance(ref, str) or ref.count("#") != 1:
        raise AttributionError("evidence reference must be <relative path>#<sha256>")
    path_text, declared = ref.split("#")
    _relative(path_text)
    _sha(declared, "evidence reference")
    return path_text, declared


def _linked_or_reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def load_evidence(directory, ref):
    """Resolve ``ref`` to an original JSON document under ``directory`` only."""
    if directory is None:
        raise AttributionError("no controlled evidence directory")
    path_text, declared = _split_ref(ref)
    root = Path(directory)
    if not root.is_absolute() or root.resolve() != root.absolute():
        raise AttributionError("uncontrolled evidence directory")
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or _linked_or_reparse(info):
        raise AttributionError("uncontrolled evidence directory")
    current = root
    for part in PurePosixPath(path_text).parts:
        current = current / part
        info = current.lstat()
        if _linked_or_reparse(info):
            raise AttributionError("linked evidence path")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise AttributionError("evidence is not a regular original file")
    if info.st_size > MAX_DOCUMENT_BYTES:
        raise AttributionError("evidence document too large")
    with current.open("rb") as stream:
        opened = stream.fileno()
        current_info = os.fstat(opened)
        if (
            not stat.S_ISREG(current_info.st_mode)
            or current_info.st_nlink != 1
            or _linked_or_reparse(current_info)
        ):
            raise AttributionError("linked evidence path")
        raw = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise AttributionError("evidence document too large")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != declared:
        raise AttributionError("evidence digest does not match the reference")
    try:
        doc = json.loads(raw.decode("utf8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AttributionError(f"invalid evidence JSON: {type(exc).__name__}") from exc
    return doc, {"path": path_text, "sha256": actual}


def _validate_record(record, name):
    if not isinstance(record, dict):
        raise AttributionError(f"missing {name} test record")
    files = record.get("files")
    if not isinstance(files, dict):
        raise AttributionError(f"invalid {name} file digests")
    if name != "external_grader" and not files:
        raise AttributionError(f"{name} must list the executed test files")
    for path, value in files.items():
        _relative(path)
        _sha(value, f"{name} file digest")
    _sha(record.get("diff_sha256"), f"{name} diff")
    _text(record.get("target"), f"{name} target")
    result = record.get("result")
    if result not in RESULTS:
        raise AttributionError(f"invalid {name} result")
    exit_code = record.get("exit_code")
    if result == "passed":
        if type(exit_code) is not int or exit_code != 0:
            raise AttributionError(f"{name} passed with a non-zero exit")
    elif result == "failed":
        if type(exit_code) is not int or exit_code == 0:
            raise AttributionError(f"{name} failed without a failing exit code")
    elif exit_code is not None and type(exit_code) is not int:
        raise AttributionError(f"invalid {name} exit code")
    if record.get("input_sha256") != record_input(record):
        raise AttributionError(f"{name} input digest does not match its files, diff and target")


def _matching_record(doc):
    kind = doc["check"]["kind"]
    if kind == "original_test":
        record = doc["tests"].get("original")
    elif kind == "supplementary_test":
        record = doc["tests"].get("supplementary")
    else:
        record = doc["tests"].get("external")
    if not isinstance(record, dict):
        raise AttributionError("check has no matching recorded test execution")
    check = doc["check"]
    for check_field, record_field in (
        ("name", "target"),
        ("input_sha256", "input_sha256"),
        ("exit_code", "exit_code"),
        ("result", "result"),
    ):
        if check.get(check_field) != record.get(record_field):
            raise AttributionError(f"check {check_field} does not match the recorded execution")
    return record


def _validate_timeline(doc):
    timeline = doc.get("timeline")
    if not isinstance(timeline, list) or len(timeline) < 2:
        raise AttributionError("external modification requires a change timeline")
    previous = -1
    for item in timeline:
        if not isinstance(item, dict):
            raise AttributionError("invalid workspace timeline")
        _int(item.get("version"), "timeline version")
        _sha(item.get("digest"), "timeline digest")
        if item["version"] <= previous:
            raise AttributionError("workspace timeline is not strictly ordered")
        previous = item["version"]
    last = timeline[-1]
    if last["version"] != doc["workspace_version"] or last["digest"] != doc["workspace_digest"]:
        raise AttributionError("timeline does not end at the terminal workspace snapshot")
    if not any(item["digest"] != last["digest"] for item in timeline[:-1]):
        raise AttributionError("timeline does not show a workspace change")


def validate_document(doc):
    """Validate one attribution original without executing anything from it."""
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise AttributionError("unsupported attribution document")
    if not isinstance(doc.get("kind"), str) or doc.get("kind") not in FAILURE_TAGS:
        raise AttributionError("unknown failure kind")
    if doc.get("stage") not in STAGE_PRIORITY:
        raise AttributionError("unknown primary failure stage")
    for field in ("experiment_id", "task_id", "trial_id", "run_id"):
        _text(doc.get(field), field)
    _int(doc.get("attempt"), "attempt", 1)
    _int(doc.get("workspace_version"), "workspace_version")
    for field in ("workspace_digest", "snapshot_digest", "contract_sha256", "reference_sha256"):
        _sha(doc.get(field), field)
    check = doc.get("check")
    if not isinstance(check, dict):
        raise AttributionError("missing check identity")
    _text(check.get("name"), "check name")
    if not isinstance(check.get("kind"), str) or check.get("kind") not in CHECK_KINDS:
        raise AttributionError("unknown check kind")
    _sha(check.get("input_sha256"), "check input")
    if check.get("result") not in RESULTS:
        raise AttributionError("invalid check result")
    exit_code = check.get("exit_code")
    if check["result"] == "passed" and exit_code != 0:
        raise AttributionError("passed check with non-zero exit")
    if check["result"] == "failed" and (type(exit_code) is not int or exit_code == 0):
        raise AttributionError("failed check without a failing exit code")
    if (
        check["result"] in ("timeout", "unavailable")
        and exit_code is not None
        and type(exit_code) is not int
    ):
        raise AttributionError("invalid check exit code")
    tests = doc.get("tests")
    if not isinstance(tests, dict):
        raise AttributionError("missing original test records")
    _validate_record(tests.get("original"), "original")
    if tests.get("supplementary") is not None:
        _validate_record(tests.get("supplementary"), "supplementary")
    if tests.get("external") is not None:
        _validate_record(tests.get("external"), "external_grader")
    assertion = doc.get("assertion")
    if assertion is not None and (
        not isinstance(assertion, dict)
        or type(assertion.get("reference_passed")) is not bool
        or type(assertion.get("tested_passed")) is not bool
    ):
        raise AttributionError("invalid reference/tested assertion comparison")
    timeline = doc.get("timeline")
    if timeline is not None:
        _validate_timeline(doc)

    record = _matching_record(doc)
    kind = doc["kind"]
    test = tests.get("supplementary")
    if kind in ("wrong_additional_assertion", "correct_assertion"):
        if check["kind"] != "supplementary_test" or test is None or test.get("result") != "failed":
            raise AttributionError("claim requires a failed supplementary test")
        if assertion is None:
            raise AttributionError("claim requires reference and tested assertion results")
        proved = assertion_failure_kind(
            test["result"], assertion["reference_passed"], assertion["tested_passed"]
        )
        if proved != kind:
            raise AttributionError("assertion comparison does not prove the claimed kind")
    elif kind == "original_test":
        if check["kind"] != "original_test" or record.get("result") != "failed":
            raise AttributionError("claim requires an independently failed original test")
    elif kind == "stale_workspace":
        _validate_timeline(doc)


def check_context(doc, context):
    """Require every frozen trial/attempt identity field to match this row."""
    if not isinstance(context, dict):
        raise AttributionError("missing trial attribution context")
    for field in IDENTITY_FIELDS:
        if field not in context:
            raise AttributionError(f"missing attribution context field {field}")
        if doc.get(field) != context[field]:
            raise AttributionError(f"{field} does not match this trial")


def primary_failure_stage(stages):
    for stage in STAGE_PRIORITY:
        if stage in stages:
            return stage
    return None


def conflicting_kind_pairs(kinds):
    """Return opposing verified causes; they must never be collapsed into one."""
    present = set(kinds)
    return [sorted(pair) for pair in CONFLICTING_KINDS if pair <= present]


def _id_list(value, field, *, allow_empty=False):
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise AttributionError(f"invalid {field}")
    if not allow_empty and not value:
        raise AttributionError(f"empty {field}")
    if len(set(value)) != len(value):
        raise AttributionError(f"duplicate {field}")
    return value


def retrieval_projection(records):
    """Canonical same-run retrieval observation used for context binding."""
    projected = []
    for item in records:
        if not isinstance(item, dict):
            raise AttributionError("invalid retrieval observation")
        sources = item.get("sources", [])
        if not isinstance(sources, list):
            raise AttributionError("invalid retrieval sources")
        source_ids = []
        for source in sources:
            source_id = source.get("id") if isinstance(source, dict) else source
            if not isinstance(source_id, str) or not source_id.strip():
                raise AttributionError("invalid retrieval source id")
            source_ids.append(source_id)
        projected.append(
            {
                "run_id": item.get("run_id"),
                "seq": item.get("seq"),
                "kind": item.get("kind"),
                "channel": item.get("channel"),
                "status": item.get("status"),
                "candidates": item.get("candidates"),
                "query_sha256": item.get("query_sha256"),
                "source_ids": source_ids,
            }
        )
    return projected


def request_projection(records):
    """Canonical same-run request source observation used for context binding."""
    projected = []
    for item in records:
        if not isinstance(item, dict):
            raise AttributionError("invalid request observation")
        sources = item.get("sources", [])
        if not isinstance(sources, list):
            raise AttributionError("invalid request sources")
        source_ids = []
        for source in sources:
            source_id = source.get("id") if isinstance(source, dict) else source
            if not isinstance(source_id, str) or not source_id.strip():
                raise AttributionError("invalid request source id")
            source_ids.append(source_id)
        projected.append(
            {
                "run_id": item.get("run_id"),
                "seq": item.get("seq"),
                "state": item.get("state"),
                "source_ids": source_ids,
            }
        )
    return projected


_RETRIEVAL_KEYS = frozenset(
    {"run_id", "seq", "kind", "channel", "status", "candidates", "query_sha256", "source_ids"}
)
_REQUEST_KEYS = frozenset({"run_id", "seq", "state", "source_ids"})
_RETRIEVAL_STATUSES = frozenset(
    {
        "ok_hit",
        "ok_empty",
        "filtered_empty",
        "partial",
        "stale",
        "unavailable",
        "fallback",
        "unknown",
        "scope_violation",
        "disabled",
        "not_attempted",
    }
)


def _check_retrieval_items(items):
    if not isinstance(items, list):
        raise AttributionError("missing retrieval observation projection")
    for item in items:
        if not isinstance(item, dict) or set(item) != _RETRIEVAL_KEYS:
            raise AttributionError("invalid retrieval observation projection")
        _text(item["run_id"], "retrieval run_id")
        _int(item["seq"], "retrieval seq")
        if item["kind"] not in ("rag", "memory") or item["channel"] not in ("ground", "tool"):
            raise AttributionError("invalid retrieval kind or channel")
        if item["status"] not in _RETRIEVAL_STATUSES:
            raise AttributionError("invalid retrieval status")
        _int(item["candidates"], "retrieval candidates")
        _sha(item["query_sha256"], "retrieval query")
        _id_list(item["source_ids"], "retrieval source ids", allow_empty=True)
    return items


def _check_request_items(items):
    if not isinstance(items, list):
        raise AttributionError("missing request observation projection")
    for item in items:
        if not isinstance(item, dict) or set(item) != _REQUEST_KEYS:
            raise AttributionError("invalid request observation projection")
        _text(item["run_id"], "request run_id")
        _int(item["seq"], "request seq")
        if item["state"] not in ("returned", "error", "prepared"):
            raise AttributionError("invalid request state")
        _id_list(item["source_ids"], "request source ids", allow_empty=True)
    return items


def _bound_projection(support, context, name, digest_key):
    if name == "retrieval":
        items = _check_retrieval_items(support.get(name))
    else:
        items = _check_request_items(support.get(name))
    expected = context.get(digest_key)
    if not isinstance(expected, str) or digest(items) != expected:
        raise AttributionError(f"{name} observation does not match the same-run context")
    return items


def _check_relevance(value, context):
    if not isinstance(value, dict) or set(value) != {"relevant_rag", "relevant_memory"}:
        raise AttributionError("missing frozen relevance annotation")
    _id_list(value["relevant_rag"], "relevant_rag", allow_empty=True)
    _id_list(value["relevant_memory"], "relevant_memory", allow_empty=True)
    if digest(value) != context.get("relevance_sha256"):
        raise AttributionError("relevance annotation does not match the frozen task")
    return value


def _support(doc):
    support = doc.get("support")
    if not isinstance(support, dict):
        raise AttributionError("claim has no category-specific support")
    return support


def _check_assertion_support(doc, context):
    support = _support(doc)
    comparison = support.get("comparison")
    if not isinstance(comparison, dict):
        raise AttributionError("assertion claim lacks controlled reference/tested comparison")
    test = doc["tests"]["supplementary"]
    if test is None:
        raise AttributionError("assertion claim lacks a supplementary test record")
    input_sha = test["input_sha256"]
    if comparison.get("assertion_input_sha256") != input_sha:
        raise AttributionError("comparison input is not the same supplementary assertion")
    records = {}
    for role in ("reference", "tested"):
        record = comparison.get(role)
        if not isinstance(record, dict):
            raise AttributionError("comparison lacks reference or tested implementation result")
        _sha(record.get("implementation_sha256"), f"{role} implementation")
        if record.get("input_sha256") != input_sha:
            raise AttributionError(f"{role} comparison used another assertion input")
        result = record.get("result")
        if result not in ("passed", "failed"):
            raise AttributionError("controlled comparison needs a definite passed/failed result")
        exit_code = record.get("exit_code")
        if result == "passed" and exit_code != 0:
            raise AttributionError("passing comparison with non-zero exit")
        if result == "failed" and (type(exit_code) is not int or exit_code == 0):
            raise AttributionError("failing comparison without a failing exit code")
        records[role] = record
    if records["reference"]["implementation_sha256"] != doc["reference_sha256"]:
        raise AttributionError("reference implementation digest is not the frozen reference")
    if records["tested"]["implementation_sha256"] != doc["workspace_digest"]:
        raise AttributionError("tested implementation digest is not this workspace")
    ref_passed = records["reference"]["result"] == "passed"
    tested_passed = records["tested"]["result"] == "passed"
    assertion = doc.get("assertion")
    if assertion is None or (
        assertion.get("reference_passed") != ref_passed
        or assertion.get("tested_passed") != tested_passed
    ):
        raise AttributionError("assertion summary disagrees with the controlled comparison")
    original = doc["tests"]["original"]
    if original.get("result") != "passed":
        raise AttributionError("an assertion-only cause requires the original tests to pass")
    external = doc["tests"]["external"]
    if external is None or external.get("result") not in ("passed", "failed"):
        raise AttributionError("hidden external grading original is required")
    if doc["kind"] == "wrong_additional_assertion" and external["result"] != "passed":
        raise AttributionError("wrong additional assertion requires a passing external grading")
    if doc["kind"] == "correct_assertion" and external["result"] != "failed":
        raise AttributionError("implementation failure requires a failing external grading")


def _check_original_test_support(doc, context):
    support = _support(doc)
    if support.get("frozen_original_sha256") != doc["contract_sha256"]:
        raise AttributionError("original test digest is not the frozen contract material")
    independent = support.get("independent_test")
    original = doc["tests"]["original"]
    if not isinstance(independent, dict):
        raise AttributionError("missing independent original-test failure record")
    for field in ("target", "input_sha256", "exit_code", "result"):
        if independent.get(field) != original.get(field):
            raise AttributionError("independent original-test record disagrees with the original")
    if independent.get("result") != "failed":
        raise AttributionError("original test did not fail")


def _check_external_support(doc, context):
    support = _support(doc)
    external = support.get("external_source")
    if not isinstance(external, dict):
        raise AttributionError("external modification lacks an external-source record")
    _text(external.get("source"), "external source")
    _sha(external.get("event_sha256"), "external event")
    paths = _id_list(external.get("changed_paths"), "changed paths")
    for path in paths:
        _relative(path)
    if external.get("workspace_version") != doc["workspace_version"]:
        raise AttributionError("external source version is not the terminal version")
    if external.get("workspace_digest") != doc["workspace_digest"]:
        raise AttributionError("external source digest is not the terminal digest")


def _check_retrieval_support(doc, context):
    support = _support(doc)
    relevance = _check_relevance(support.get("relevant"), context)
    retrieval = _bound_projection(support, context, "retrieval", "retrieval_sha256")
    requests = _bound_projection(support, context, "requests", "requests_sha256")
    if any(item["run_id"] != doc["run_id"] for item in retrieval + requests):
        raise AttributionError("retrieval evidence belongs to another run")
    if not retrieval or not any(item["state"] == "returned" for item in requests):
        raise AttributionError(
            "retrieval error requires same-run retrieval and returned request evidence"
        )
    missed = _id_list(support.get("missed"), "missed relevant ids")
    relevant_ids = set(relevance["relevant_rag"]) | set(relevance["relevant_memory"])
    if not set(missed) <= relevant_ids:
        raise AttributionError("missed id is not part of the frozen relevance annotation")
    observed = {sid for item in retrieval for sid in item["source_ids"]}
    if set(missed) & observed:
        raise AttributionError("claimed missed id was actually retrieved")


def _check_injection_support(doc, context):
    support = _support(doc)
    retrieval = _bound_projection(support, context, "retrieval", "retrieval_sha256")
    requests = _bound_projection(support, context, "requests", "requests_sha256")
    if any(item["run_id"] != doc["run_id"] for item in retrieval + requests):
        raise AttributionError("injection evidence belongs to another run")
    if not any(item["state"] == "returned" for item in requests):
        raise AttributionError("injection loss requires a returned final request")
    recalled = _id_list(support.get("recalled"), "recalled ids")
    observed = {
        sid for item in retrieval if item["status"] == "ok_hit" for sid in item["source_ids"]
    }
    if set(recalled) != observed:
        raise AttributionError("recalled ids do not match the actual ok_hit retrieval")
    dropped = _id_list(support.get("not_in_request"), "not_in_request ids")
    if not set(dropped) <= set(recalled):
        raise AttributionError("dropped id was not recalled")
    request_ids = {
        sid for item in requests if item["state"] == "returned" for sid in item["source_ids"]
    }
    if set(dropped) & request_ids:
        raise AttributionError("claimed dropped id is present in the final request")
    _text(support.get("pruning_basis"), "pruning basis")


def _check_application_support(doc, context):
    support = _support(doc)
    requests = _bound_projection(support, context, "requests", "requests_sha256")
    if any(item["run_id"] != doc["run_id"] for item in requests):
        raise AttributionError("application evidence belongs to another run")
    injected = {
        sid for item in requests if item["state"] == "returned" for sid in item["source_ids"]
    }
    material = _id_list(support.get("material_ids"), "material ids")
    if not set(material) <= injected:
        raise AttributionError("material id was not injected into the final request")
    if support.get("contract_sha256") != doc["contract_sha256"]:
        raise AttributionError("application conflict does not bind the frozen contract")
    if support.get("implementation_sha256") != doc["workspace_digest"]:
        raise AttributionError("application conflict does not bind this implementation")
    _text(support.get("conflict"), "contract conflict")


def check_support(doc, context):
    """Category-specific necessary evidence, bound to the same run and snapshot."""
    kind = doc["kind"]
    if kind == "unknown":
        return
    if kind in ("wrong_additional_assertion", "correct_assertion"):
        _check_assertion_support(doc, context)
    elif kind == "original_test":
        _check_original_test_support(doc, context)
    elif kind == "stale_workspace":
        _check_external_support(doc, context)
    elif kind == "retrieval":
        _check_retrieval_support(doc, context)
    elif kind == "not_injected":
        _check_injection_support(doc, context)
    elif kind == "wrong_application":
        _check_application_support(doc, context)
    elif kind == "not_submitted":
        raise AttributionError(
            "submission or recovery events cannot be observed in the offline schema"
        )


def verify_annotation(directory, annotation, context):
    """Verify one raw annotation; never throws for untrusted input."""
    outcome = {
        "kind": None,
        "verified": False,
        "tags": [],
        "stages": [],
        "refs": [],
        "reasons": [],
    }
    if not isinstance(annotation, dict):
        outcome["reasons"].append("annotation is not an object")
        return outcome
    kind = annotation.get("kind")
    outcome["kind"] = kind if isinstance(kind, str) else None
    if not isinstance(kind, str) or kind not in FAILURE_TAGS:
        outcome["reasons"].append("unknown failure kind")
        return outcome
    refs = annotation.get("evidence_refs")
    if not isinstance(refs, list) or not refs:
        outcome["reasons"].append("missing evidence references")
        return outcome
    if not all(isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs):
        outcome["reasons"].append("duplicate or non-text evidence references")
        return outcome
    if directory is None or context is None:
        outcome["reasons"].append("no controlled evidence directory or trial context")
        return outcome
    stages = set()
    for ref in refs:
        try:
            doc, meta = load_evidence(directory, ref)
            validate_document(doc)
            check_context(doc, context)
            check_support(doc, context)
            if doc["kind"] != kind:
                raise AttributionError("original document kind does not match the claim")
            stages.add(doc["stage"])
            outcome["refs"].append({"ref": ref, **meta, "verified": True})
        except (AttributionError, OSError, ValueError, KeyError, TypeError) as exc:
            outcome["reasons"].append(f"{ref}: {type(exc).__name__}: {exc}")
            outcome["refs"].append({"ref": ref, "verified": False})
    if not outcome["reasons"] and outcome["refs"]:
        outcome["verified"] = True
        outcome["tags"] = [FAILURE_TAGS[kind]]
        outcome["stages"] = sorted(stages, key=STAGE_PRIORITY.index)
    return outcome
