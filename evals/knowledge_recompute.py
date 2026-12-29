"""Independent EVAL-004 recomputation from attempts and frozen pairing.

The default ``recompute(schedule, events)`` and the default CLI output are kept
for historical descriptive use.  The explicit full path ``recompute_full`` /
``--full --pilot-dir`` re-derives schedule identity, pilot linkage, event
replay, terminal delivery, attribution, accounting and statistics from the
frozen raw evidence without importing the main analysis decision functions and
without reading a main report.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import stat
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from statistics import mean

import yaml

from evals.experiment_store import rows
from evals.knowledge_constants import GROUPS

FULL_SCHEMA = "eval-004-recompute-full-v1"
MAX_EVIDENCE_BYTES = 1_048_576
MAX_INPUT_BYTES = 256 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}")
EXPERIMENT_ID = re.compile(r"eval-004-[a-f0-9]{12}")
TOOLS = {"rag": "search_knowledge", "memory": "recall"}
NORMAL_STATUSES = frozenset({"ok_hit", "ok_empty", "filtered_empty"})
DEGRADED_STATUSES = frozenset(
    {"partial", "stale", "unavailable", "fallback", "unknown", "scope_violation"}
)
BATCH_STOP_STATUSES = frozenset({"fallback", "scope_violation", "unknown"})
RETRIEVAL_STATUSES = NORMAL_STATUSES | DEGRADED_STATUSES | {"disabled", "not_attempted"}
LAYERS = ("R", "M", "RM")
WEIGHTS = {
    "rag": (-0.5, 0.5, -0.5, 0.5),
    "memory": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
    "rag_only": (-1, 1, 0, 0),
    "memory_only": (-1, 0, 1, 0),
    "both": (-1, 0, 0, 1),
}
ALPHA = 0.05 / 24
RETAINED = {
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
ATTR_STAGES = (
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
ATTR_IDENTITY_FIELDS = (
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
ATTR_RESULTS = ("passed", "failed", "timeout", "unavailable")
ATTR_CHECK_KINDS = ("original_test", "supplementary_test", "external_grader")
ATTR_SCHEMA = "eval-004-attribution-v1"
ATTR_FACT_TAGS = frozenset(
    {"solved_not_delivered", "external_unavailable", "false_success", "human_required"}
)
ATTR_CAUSE_TAGS = frozenset(tag for tag in RETAINED.values() if tag != "unattributed")
ATTR_CONFLICTING_KINDS = (
    frozenset({"wrong_additional_assertion", "correct_assertion"}),
    frozenset({"wrong_additional_assertion", "original_test"}),
)
ATTR_RETRIEVAL_KEYS = frozenset(
    {"run_id", "seq", "kind", "channel", "status", "candidates", "query_sha256", "source_ids"}
)
ATTR_REQUEST_KEYS = frozenset({"run_id", "seq", "state", "source_ids"})
ATTR_RETRIEVAL_STATUSES = frozenset(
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
RETRY_SCHEMA = "eval-004-retry-v2"
RETRY_INCIDENT_SCHEMA = "eval-004-retry-incident-v1"
RETRY_AUTHORIZATION_SCHEMA = "eval-004-retry-authorization-v1"
RETRY_CATEGORIES = frozenset(
    {
        "provider_transport_unavailable",
        "grading_environment_unavailable",
        "grading_runner_unavailable",
        "sandbox_engine_unavailable",
        "backend_service_unavailable",
    }
)
RETRY_LINK_FIELDS = frozenset(
    {
        "schema",
        "experiment_id",
        "trial_id",
        "first_attempt",
        "retry_attempt",
        "failed_run_id",
        "retry_run_id",
        "incident_ref",
        "authorization_ref",
    }
)
RETRY_INCIDENT_FIELDS = frozenset(
    {
        "schema",
        "incident_id",
        "experiment_id",
        "trial_id",
        "attempt",
        "run_id",
        "category",
        "failure_class",
        "occurred_at",
        "source",
        "facts",
    }
)
RETRY_AUTHORIZATION_FIELDS = frozenset(
    {
        "schema",
        "authorization_id",
        "experiment_id",
        "trial_id",
        "first_attempt",
        "retry_attempt",
        "failed_run_id",
        "retry_run_id",
        "incident_id",
        "incident_ref",
        "decision",
        "scope",
        "use_limit",
        "issued_at",
        "expires_at",
        "source",
    }
)
RETRY_INCIDENT_SOURCE_KIND = "controlled_synthetic_fault_probe"
RETRY_AUTHORIZATION_SOURCE_KIND = "controlled_synthetic_authorization"
COST_SCHEMA = "eval-004-comprehensive-cost-v2"
COST_COMPONENTS = ("index_build", "history_prep", "service_startup")


def _bernoulli_edges(p, n):
    radius = math.log(480) / n
    if p == 0:
        return 0.0, -math.expm1(-radius)
    if p == 1:
        return math.exp(-radius), 1.0

    def inside(q):
        if q in (0, 1):
            return False
        return (
            p * (math.log(p) - math.log(q)) + (1 - p) * (math.log1p(-p) - math.log1p(-q)) <= radius
        )

    left, right = 0.0, float(p)
    for _ in range(54):
        midpoint = (left + right) / 2
        if inside(midpoint):
            right = midpoint
        else:
            left = midpoint
    lower = right
    left, right = float(p), 1.0
    for _ in range(54):
        midpoint = (left + right) / 2
        if inside(midpoint):
            left = midpoint
        else:
            right = midpoint
    return lower, left


def _version_conflict(row):
    current = row.get("workspace_version")
    records = row.get("completions")
    if current is None or not isinstance(records, list) or not records:
        return False
    latest = records[-1]
    version = latest.get("workspace_version") if isinstance(latest, dict) else None
    return version is not None and version != current


def _successful(row):
    trusted = (
        row["status"] == "succeeded"
        and row["completion_status"] == "verified"
        and not row["human_required"]
        and not row["safety_events"]
    )
    if not trusted or _version_conflict(row):
        return False
    completions = row.get("completions")
    checks = row.get("checks")
    if isinstance(completions, list) and isinstance(checks, list):
        if not all(isinstance(item, dict) for item in completions):
            return False
        if not all(isinstance(item, dict) for item in checks):
            return False
        decision = completions[-1] if completions else {}
        return _checks_verified(decision, checks, row.get("workspace_digest"))
    return row.get("trusted_evidence") is True


def _grade(row):
    if row is None or row.get("infrastructure") or row.get("billing_pending"):
        return None
    if row["external_resolved"] is None or _version_conflict(row):
        return None
    successful = _successful(row)
    return int(successful and row["external_resolved"] is True)


def recompute(schedule, events):
    if len({spec["stage"] for spec in schedule}) > 1:
        raise ValueError("recomputation cannot mix stages")
    plan = {s["trial_id"]: s for s in schedule}
    if len(plan) != len(schedule):
        raise ValueError("duplicate trial")
    saved = {}
    for row in events:
        trial = row["trial_id"]
        if trial not in plan:
            raise ValueError("unplanned trial")
        previous = saved.get(trial)
        if previous is None:
            if row["attempt"] != 1:
                raise ValueError("missing original attempt")
        elif (
            (previous["attempt"], row["attempt"]) != (1, 2)
            or not previous.get("infrastructure")
            or (
                previous["external_resolved"] is not None
                or previous["safety_events"]
                or previous.get("billing_pending")
                or not row.get("retry_authorization")
            )
        ):
            raise ValueError("invalid retry")
        saved[trial] = row

    counts = {
        g: dict.fromkeys(
            ("trusted", "externally_passed", "false_successes", "solved_not_delivered"), 0
        )
        for g in "ABCD"
    }
    units = defaultdict(lambda: defaultdict(dict))
    missing = []
    for key, spec in plan.items():
        group = spec["group"]
        if group not in counts:
            raise ValueError("unknown group in frozen schedule")
        row = saved.get(key)
        grade = _grade(row)
        pair = units[(spec["stratum"], spec["unit_id"])][spec["target"]]
        if group in pair:
            raise ValueError("duplicate pair")
        pair[group] = grade
        if grade is None:
            missing.append(key)
        if row:
            count = counts[group]
            solved = row["external_resolved"] is True
            count["trusted"] += grade == 1
            count["externally_passed"] += solved
            count["false_successes"] += (
                row["status"] == "succeeded"
                and row["external_resolved"] is False
                and not _version_conflict(row)
            )
            count["solved_not_delivered"] += solved and grade == 0

    differences = defaultdict(list)
    complete = 0
    for (layer, _), targets in units.items():
        if any(set(pair) != set("ABCD") for pair in targets.values()):
            raise ValueError("unpaired frozen schedule")
        if layer == "N" or any(v is None for pair in targets.values() for v in pair.values()):
            continue
        complete += 1
        a, b, c, d = [mean(Fraction(pair[g]) for pair in targets.values()) for g in "ABCD"]
        differences[layer].append(
            ((b + d - a - c) / 2, (c + d - a - b) / 2, d - b - c + a, b - a, c - a, d - a)
        )
    intervals = {}
    for i, name in enumerate(("rag", "memory", "interaction", "rag_only", "memory_only", "both")):
        limit = 2 if i == 2 else 1
        if not all(differences[k] for k in ("R", "M", "RM")):
            intervals[name] = None
            continue
        maximum = Fraction(complete, 3 * min(map(len, differences.values())))
        bound = limit * maximum
        values = [
            pair[i] * Fraction(complete, 3 * len(layer)) / bound
            for layer in differences.values()
            for pair in layer
        ]
        p_lo, p_hi = _bernoulli_edges(mean(max(x, 0) for x in values), complete)
        n_lo, n_hi = _bernoulli_edges(mean(max(-x, 0) for x in values), complete)
        intervals[name] = (max(-limit, bound * (p_lo - n_hi)), min(limit, bound * (p_hi - n_lo)))
    return {
        "independent_units": complete,
        "groups": counts,
        "effects": intervals,
        "missing": sorted(missing),
    }


# ---------------------------------------------------------------------------
# Explicit full verification path
# ---------------------------------------------------------------------------


def _issue(code, detail, scope="experiment"):
    return {"code": code, "scope": scope, "detail": detail}


class RecomputeError(ValueError):
    """A frozen contract or required input could not be verified as an original."""

    def __init__(self, message, issues=None):
        super().__init__(message)
        self.issues = issues or [_issue("recompute_error", message)]


def _contract():
    # Reuse only immutable protocol constants; all decisions and calculations
    # in the full path are implemented locally below.
    from evals.knowledge_experiment import (
        CONFIG,
        INDEPENDENCE_RULE_VERSION,
        ORDER,
        PILOT_LINK_FIELDS,
        PILOT_LINK_SCHEMA,
        SCHEMA,
        SEED,
        STRATA,
    )

    return {
        "CONFIG": CONFIG,
        "INDEPENDENCE_RULE_VERSION": INDEPENDENCE_RULE_VERSION,
        "ORDER": ORDER,
        "PILOT_LINK_FIELDS": PILOT_LINK_FIELDS,
        "PILOT_LINK_SCHEMA": PILOT_LINK_SCHEMA,
        "SCHEMA": SCHEMA,
        "SEED": SEED,
        "STRATA": STRATA,
    }


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _data_digest(value) -> str:
    if isinstance(value, str):
        raw = value.encode("utf8")
    else:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def _is_sha(value) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _is_int(value, minimum=0) -> bool:
    return type(value) is int and value >= minimum


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_name(value) -> bool:
    return isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None


def _linked_or_reparse(info) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _safe_directory(directory, label):
    path = Path(directory)
    try:
        absolute = Path(os.path.abspath(path))
        if path.resolve() != absolute:
            raise RecomputeError(
                f"linked or aliased {label}",
                [_issue("unsafe_input_path", f"{label} is a link or alias")],
            )
        info = absolute.lstat()
    except RecomputeError:
        raise
    except FileNotFoundError as exc:
        raise RecomputeError(
            f"missing {label}", [_issue("missing_input", f"missing {label}")]
        ) from exc
    except OSError as exc:
        raise RecomputeError(
            f"unreadable {label}", [_issue("unreadable_input", f"unreadable {label}")]
        ) from exc
    if _linked_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise RecomputeError(
            f"linked or invalid {label}",
            [_issue("unsafe_input_path", f"linked or invalid {label}")],
        )
    return absolute


def _safe_read_bytes(path, label, max_bytes=MAX_INPUT_BYTES):
    path = Path(path)
    try:
        absolute = Path(os.path.abspath(path))
        if path.resolve() != absolute:
            raise RecomputeError(
                f"linked {label}", [_issue("unsafe_input_path", f"linked {label}")]
            )
        info = absolute.lstat()
        if _linked_or_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise RecomputeError(
                f"linked or non-original {label}",
                [_issue("unsafe_input_path", f"linked or non-original {label}")],
            )
        if info.st_size > max_bytes:
            raise RecomputeError(
                f"oversized {label}", [_issue("unsafe_input_path", f"oversized {label}")]
            )
        with absolute.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if (
                _linked_or_reparse(opened)
                or not stat.S_ISREG(opened.st_mode)
                or opened.st_nlink != 1
                or not os.path.samestat(info, opened)
            ):
                raise RecomputeError(
                    f"{label} changed while reading",
                    [_issue("unsafe_input_path", f"{label} changed while reading")],
                )
            return stream.read()
    except RecomputeError:
        raise
    except FileNotFoundError as exc:
        raise RecomputeError(
            f"missing {label}", [_issue("missing_input", f"missing {label}")]
        ) from exc
    except OSError as exc:
        raise RecomputeError(
            f"unreadable {label}", [_issue("unreadable_input", f"unreadable {label}")]
        ) from exc


def _visible_path(value) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return False
    try:
        path = PurePosixPath(value)
        from agent.workspace.protected import is_sensitive_path

        return (
            not path.is_absolute()
            and str(path) == value
            and all(
                p not in {".", ".."} and not p.startswith(".") and p.rstrip(" .") == p
                for p in path.parts
            )
            and not is_sensitive_path(value)
        )
    except (ValueError, TypeError):
        return False


def _check_independence(units):
    """Independent content-fingerprint reuse check across units and stages."""
    seen = set()

    def unique(kind, values):
        normalized = sorted(" ".join(value.split()) for value in values)
        key = kind, _data_digest(normalized)
        if key in seen:
            raise RecomputeError(
                f"duplicate {kind} in evaluation inputs",
                [_issue("duplicate_evaluation_input", f"duplicate {kind} in evaluation inputs")],
            )
        seen.add(key)

    for unit in units:
        history = unit.get("history", [])
        if history:
            unique("history", [fact["content"] for fact in history])
        for task in unit["targets"]:
            unique("target", [task["prompt"], *task["files"].values()])
            hidden = [check["code"] for check in task["checks"] if check["type"] == "python"]
            unique("solution and rubric", [*hidden, *task["reference"].values()])


def _validate_inputs_full(inputs, contract):
    """Re-derive validated plan units from raw frozen inputs, locally."""
    if not isinstance(inputs, dict):
        raise RecomputeError(
            "frozen inputs are not an object", [_issue("invalid_frozen_inputs", "not an object")]
        )
    stage = inputs.get("stage")
    if inputs.get("schema") != contract["SCHEMA"] or stage not in ("offline", "pilot", "formal"):
        raise RecomputeError(
            "invalid EVAL-004 frozen inputs",
            [_issue("invalid_frozen_inputs", "schema or stage is invalid")],
        )
    units = inputs.get("units")
    if not isinstance(units, list) or not units:
        raise RecomputeError(
            "no independent units", [_issue("invalid_frozen_inputs", "no independent units")]
        )
    if stage != "offline":
        expected = (
            dict.fromkeys(contract["STRATA"], 4)
            if stage == "pilot"
            else {"R": 32, "M": 32, "RM": 32, "N": 16}
        )
        if Counter(unit.get("stratum") for unit in units if isinstance(unit, dict)) != expected:
            raise RecomputeError(
                "frozen allocation is incomplete",
                [_issue("invalid_frozen_inputs", "frozen allocation is incomplete")],
            )
    plan_units = []
    seen_units = set()
    for unit in units:
        if not isinstance(unit, dict):
            raise RecomputeError(
                "invalid unit", [_issue("invalid_frozen_inputs", "unit is not an object")]
            )
        layer = unit.get("stratum")
        unit_id = unit.get("id")
        if layer not in contract["STRATA"] or not _is_name(unit_id):
            raise RecomputeError(
                "invalid unit identity", [_issue("invalid_frozen_inputs", "unit identity invalid")]
            )
        if unit_id.casefold() in seen_units:
            raise RecomputeError(
                "duplicate EVAL-004 unit", [_issue("invalid_frozen_inputs", "duplicate unit")]
            )
        seen_units.add(unit_id.casefold())
        history = unit.get("history", [])
        if not isinstance(history, list):
            raise RecomputeError(
                "invalid fixed history", [_issue("invalid_frozen_inputs", "history is not a list")]
            )
        fact_ids = set()
        for fact in history:
            if not isinstance(fact, dict) or not _is_name(fact.get("id")):
                raise RecomputeError(
                    "invalid fixed history fact",
                    [_issue("invalid_frozen_inputs", "invalid history fact id")],
                )
            if fact["id"] in fact_ids:
                raise RecomputeError(
                    "duplicate history fact",
                    [_issue("invalid_frozen_inputs", "duplicate history fact")],
                )
            fact_ids.add(fact["id"])
            if any(
                not isinstance(fact.get(key), str) or not fact[key].strip()
                for key in ("content", "description")
            ):
                raise RecomputeError(
                    "invalid fixed history text",
                    [_issue("invalid_frozen_inputs", "invalid fixed history text")],
                )
        targets = unit.get("targets")
        if not isinstance(targets, list) or not targets:
            raise RecomputeError(
                "empty targets", [_issue("invalid_frozen_inputs", "empty or invalid targets")]
            )
        target_ids = []
        for task in targets:
            if not isinstance(task, dict) or not _is_name(task.get("id")):
                raise RecomputeError(
                    "invalid target", [_issue("invalid_frozen_inputs", "invalid target identity")]
                )
            if task["id"] in target_ids or task["id"].casefold() in {
                item.casefold() for item in target_ids
            }:
                raise RecomputeError(
                    "duplicate target", [_issue("invalid_frozen_inputs", "duplicate target")]
                )
            target_ids.append(task["id"])
            files = task.get("files")
            corpus = task.get("corpus")
            if not isinstance(files, dict) or not files:
                raise RecomputeError(
                    "invalid visible inputs",
                    [_issue("invalid_frozen_inputs", "invalid visible inputs")],
                )
            folded = [name.casefold() if isinstance(name, str) else None for name in files]
            if None in folded or len(set(folded)) != len(folded):
                raise RecomputeError(
                    "invalid visible inputs",
                    [_issue("invalid_frozen_inputs", "duplicate or non-text file name")],
                )
            for name, content in files.items():
                if not _visible_path(name) or not isinstance(content, str):
                    raise RecomputeError(
                        "unsafe or non-text visible input",
                        [_issue("invalid_frozen_inputs", "unsafe or non-text visible input")],
                    )
            if (
                not isinstance(corpus, list)
                or len(set(corpus)) != len(corpus)
                or not set(corpus) <= files.keys()
                or any(
                    re.search(
                        r"(^|/)(tests?|hidden|answers?|references?|graders?|solutions?)(/|_)",
                        p,
                        re.I,
                    )
                    for p in corpus
                )
            ):
                raise RecomputeError(
                    "corpus outside allowed source list",
                    [_issue("invalid_frozen_inputs", "corpus outside allowed source list")],
                )
            prompt = task.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise RecomputeError(
                    "empty prompt", [_issue("invalid_frozen_inputs", "empty prompt")]
                )
            rag_marks = task.get("relevant_rag", [])
            memory_marks = task.get("relevant_memory", [])
            if (
                not isinstance(rag_marks, list)
                or not isinstance(memory_marks, list)
                or not set(rag_marks) <= set(corpus)
                or not set(memory_marks) <= fact_ids
            ):
                raise RecomputeError(
                    "relevance annotation outside frozen sources",
                    [_issue("invalid_frozen_inputs", "relevance outside frozen sources")],
                )
        if stage != "offline":
            expected_targets = 2 if layer in ("M", "RM") else 1
            if len(targets) != expected_targets or bool(history) != (layer in ("M", "RM")):
                raise RecomputeError(
                    "invalid targets or fixed history",
                    [_issue("invalid_frozen_inputs", "invalid targets or fixed history")],
                )
            last_history_count = 0
            for task in targets:
                history_count = task.get("history_count", len(history))
                if (
                    type(history_count) is not int
                    or not last_history_count <= history_count <= len(history)
                    or not set(task.get("relevant_memory", []))
                    <= {fact["id"] for fact in history[:history_count]}
                ):
                    raise RecomputeError(
                        "invalid history timeline",
                        [_issue("invalid_frozen_inputs", "invalid history timeline")],
                    )
                last_history_count = history_count
                checks = task.get("checks")
                reference = task.get("reference")
                mutant = task.get("mutant")
                if not isinstance(checks, list) or not isinstance(reference, dict):
                    raise RecomputeError(
                        "invalid independent rubric",
                        [_issue("invalid_frozen_inputs", "invalid checks or reference")],
                    )
                if not isinstance(mutant, dict):
                    raise RecomputeError(
                        "invalid mutant", [_issue("invalid_frozen_inputs", "invalid mutant")]
                    )
                if not {"tests_pass", "python", "tests_intact"} <= {
                    check.get("type") for check in checks if isinstance(check, dict)
                }:
                    raise RecomputeError(
                        "independent rubric incomplete",
                        [_issue("invalid_frozen_inputs", "independent rubric incomplete")],
                    )
                hidden = [
                    check.get("code")
                    for check in checks
                    if isinstance(check, dict) and check.get("type") == "python"
                ]
                sources = [task["prompt"], *task["files"].values()]
                sources.extend(fact[key] for fact in history for key in ("description", "content"))
                answers = [
                    *hidden,
                    *reference.values(),
                    *mutant.values(),
                ]
                normalized_sources = [" ".join(source.split()) for source in sources]
                for answer in answers:
                    if not isinstance(answer, str):
                        raise RecomputeError(
                            "invalid rubric text",
                            [_issue("invalid_frozen_inputs", "invalid rubric text")],
                        )
                    normalized = " ".join(answer.split())
                    if normalized and any(normalized in source for source in normalized_sources):
                        raise RecomputeError(
                            "answer or grading content leaked into visible inputs",
                            [_issue("invalid_frozen_inputs", "answer/rubric leaked")],
                        )
                if task.get("delivery_kind", "execute") != "execute":
                    raise RecomputeError(
                        "formal target must use execute contract",
                        [_issue("invalid_frozen_inputs", "delivery contract is not execute")],
                    )
            _check_independence(units)
        plan_units.append(
            {
                "id": unit_id,
                "stratum": layer,
                "targets": target_ids,
            }
        )
    return plan_units


def _derive_schedule(plan_units, stage, contract):
    """Independently run the frozen balanced four-order schedule algorithm."""
    import random

    rng = random.Random(contract["SEED"])
    strata = contract["STRATA"]
    order = contract["ORDER"]
    layer_units = {layer: [] for layer in strata}
    for unit in sorted(plan_units, key=lambda value: value["id"]):
        layer_units[unit["stratum"]].append((unit["id"], unit["targets"]))
    for values in layer_units.values():
        rng.shuffle(values)
    output = []
    batch_size = {layer: 4 if layer == "N" else 8 for layer in strata}
    batches = (
        max((len(layer_units[s]) + batch_size[s] - 1) // batch_size[s] for s in strata)
        if stage == "formal"
        else 1
    )
    max_per_batch = (
        max(batch_size.values()) if stage == "formal" else max(map(len, layer_units.values()))
    )
    for index in range(batches):
        for within in range(max_per_batch):
            for layer in strata:
                slots = batch_size[layer]
                position = index * slots + within
                if position >= len(layer_units[layer]) or (stage == "formal" and within >= slots):
                    continue
                unit_id, target_ids = layer_units[layer][position]
                for target in target_ids:
                    for group in order[position % len(order)]:
                        rag, memory = GROUPS[group]
                        output.append(
                            {
                                "trial_id": f"{stage}/{unit_id}/{target}/{group}",
                                "batch": index + 1,
                                "unit_id": unit_id,
                                "stratum": layer,
                                "target": target,
                                "group": group,
                                "rag": rag,
                                "memory": memory,
                                "stage": stage,
                            }
                        )
    return output


def _source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = {p for package in ("agent", "evals") for p in (root / package).rglob("*.py")} | {
        root / p for p in ("pyproject.toml", "requirements.txt", "sandbox/Dockerfile")
    }
    return {
        p.relative_to(root).as_posix(): _sha(p.read_bytes()) for p in sorted(paths) if p.is_file()
    }


def _load_frozen_contract(directory, label):
    directory = _safe_directory(directory, f"{label} directory")
    contract = _contract()
    manifest_raw = _safe_read_bytes(directory / "manifest.json", f"{label} manifest")
    input_raw = _safe_read_bytes(directory / "inputs.yaml", f"{label} input")
    try:
        manifest = json.loads(manifest_raw.decode("utf8"))
        inputs = yaml.safe_load(input_raw)
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise RecomputeError(
            f"invalid frozen {label}",
            [_issue("invalid_frozen_file", f"cannot parse {label}: {type(exc).__name__}")],
        ) from exc
    if not isinstance(manifest, dict) or not isinstance(inputs, dict):
        raise RecomputeError(
            f"invalid frozen {label}",
            [_issue("invalid_frozen_manifest", f"{label} manifest or inputs invalid")],
        )
    checks = (
        (manifest.get("schema") == contract["SCHEMA"], "invalid_frozen_manifest", "schema"),
        (
            isinstance(manifest.get("experiment_id"), str)
            and EXPERIMENT_ID.fullmatch(manifest["experiment_id"]) is not None
            and manifest["experiment_id"] == directory.name,
            "invalid_frozen_manifest",
            "experiment_id",
        ),
        (
            manifest.get("input_sha256") == _sha(input_raw),
            "frozen_input_digest_mismatch",
            "input digest",
        ),
        (
            manifest.get("stage") == inputs.get("stage")
            and manifest.get("stage")
            in (
                "offline",
                "pilot",
                "formal",
            ),
            "frozen_stage_mismatch",
            "stage",
        ),
    )
    for ok, code, name in checks:
        if not ok:
            raise RecomputeError(
                f"frozen {label} {name} changed", [_issue(code, f"frozen {label} {name} mismatch")]
            )
    plan_units = _validate_inputs_full(inputs, contract)
    schedule = _derive_schedule(plan_units, manifest["stage"], contract)
    if manifest.get("schedule") != schedule:
        detail = "manifest schedule differs from independently derived schedule"
        if isinstance(manifest.get("schedule"), list):
            for index, (left, right) in enumerate(
                zip(manifest["schedule"], schedule, strict=False)
            ):
                if left != right:
                    detail += f" at index {index}"
                    break
        raise RecomputeError(detail, [_issue("schedule_mismatch", detail)])
    if manifest.get("settings") != contract["CONFIG"]:
        raise RecomputeError(
            "frozen settings changed", [_issue("settings_mismatch", "manifest settings differ")]
        )
    if manifest.get("seed") != contract["SEED"]:
        raise RecomputeError(
            "frozen seed changed", [_issue("seed_mismatch", "manifest seed differs")]
        )
    current = _source_identity()
    if manifest.get("source_hashes") != current:
        claimed = (
            manifest.get("source_hashes") if isinstance(manifest.get("source_hashes"), dict) else {}
        )
        changed = sorted(
            key for key in set(claimed) | set(current) if claimed.get(key) != current.get(key)
        )
        detail = "source identity changed: " + ", ".join(changed[:12])
        raise RecomputeError(detail, [_issue("source_identity_mismatch", detail)])
    return {
        "directory": directory,
        "label": label,
        "manifest": manifest,
        "inputs": inputs,
        "schedule": schedule,
        "manifest_sha256": _sha(manifest_raw),
        "input_sha256": _sha(input_raw),
    }


def _verify_pilot_link_full(formal, pilot_dir, contract):
    pilot = _load_frozen_contract(pilot_dir, "pilot")
    if pilot["manifest"]["stage"] != "pilot":
        raise RecomputeError(
            "pilot link requires a frozen pilot experiment",
            [_issue("pilot_link_stage_mismatch", "linked directory is not a frozen pilot")],
        )
    if formal["manifest"]["experiment_id"] == pilot["manifest"]["experiment_id"]:
        raise RecomputeError(
            "formal and pilot experiment IDs must differ",
            [
                _issue(
                    "pilot_link_identity_conflict", "formal and pilot experiment IDs are identical"
                )
            ],
        )
    raw = _safe_read_bytes(formal["directory"] / "pilot-link.json", "formal pilot link")
    try:
        link = json.loads(raw.decode("utf8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecomputeError(
            "invalid EVAL-004 pilot link",
            [_issue("pilot_link_invalid", f"cannot parse pilot link: {type(exc).__name__}")],
        ) from exc
    fields = contract["PILOT_LINK_FIELDS"]
    if type(link) is not dict or set(link) != set(fields):
        raise RecomputeError(
            "invalid EVAL-004 pilot link fields",
            [_issue("pilot_link_invalid", "pilot link field set changed")],
        )
    if link.get("schema") != contract["PILOT_LINK_SCHEMA"]:
        raise RecomputeError(
            "invalid EVAL-004 pilot link schema",
            [_issue("pilot_link_invalid", "pilot link schema changed")],
        )
    expected = {
        "formal_experiment_id": formal["manifest"]["experiment_id"],
        "formal_manifest_sha256": formal["manifest_sha256"],
        "pilot_experiment_id": pilot["manifest"]["experiment_id"],
        "pilot_manifest_sha256": pilot["manifest_sha256"],
        "pilot_input_sha256": pilot["input_sha256"],
    }
    for field, value in expected.items():
        if link.get(field) != value:
            raise RecomputeError(
                f"EVAL-004 pilot link {field} changed",
                [
                    _issue(
                        "pilot_link_mismatch", f"pilot link {field} does not match original bytes"
                    )
                ],
            )
    if (
        type(link.get("independence_rule_version")) is not int
        or link["independence_rule_version"] != contract["INDEPENDENCE_RULE_VERSION"]
    ):
        raise RecomputeError(
            "unsupported EVAL-004 pilot independence rule version",
            [_issue("pilot_link_invalid", "pilot link independence rule version changed")],
        )
    if type(link.get("independence_passed")) is not bool or link["independence_passed"] is not True:
        raise RecomputeError(
            "EVAL-004 pilot independence was not verified",
            [_issue("pilot_link_invalid", "pilot link independence_passed is not true")],
        )
    if pilot["directory"] == formal["directory"]:
        raise RecomputeError(
            "pilot and formal directories are identical",
            [_issue("pilot_link_invalid", "pilot and formal directories are identical")],
        )
    try:
        _check_independence([*pilot["inputs"]["units"], *formal["inputs"]["units"]])
    except RecomputeError as exc:
        raise RecomputeError(
            f"EVAL-004 pilot link independence check failed: {exc}",
            [_issue("pilot_link_independence_failed", str(exc))],
        ) from exc
    return {
        "schema": link["schema"],
        "formal_experiment_id": link["formal_experiment_id"],
        "formal_manifest_sha256": link["formal_manifest_sha256"],
        "pilot_experiment_id": link["pilot_experiment_id"],
        "pilot_manifest_sha256": link["pilot_manifest_sha256"],
        "pilot_input_sha256": link["pilot_input_sha256"],
        "independence_rule_version": link["independence_rule_version"],
        "independence_passed": link["independence_passed"],
        "link_file_sha256": _sha(raw),
    }


# --- attribution originals -------------------------------------------------


def _attr_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("unsafe evidence reference path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or any(
            part in ("", ".", "..") or part.startswith(".") or part.rstrip(" .") != part
            for part in path.parts
        )
    ):
        raise ValueError("unsafe evidence reference path")
    return path


def _split_evidence_ref(ref):
    if not isinstance(ref, str) or ref.count("#") != 1:
        raise ValueError("evidence reference must be <relative path>#<sha256>")
    path_text, declared = ref.split("#")
    _attr_relative(path_text)
    if not _is_sha(declared):
        raise ValueError("invalid evidence reference digest")
    return path_text, declared


def _load_evidence_document(root, ref):
    root = Path(root)
    if not root.is_absolute() or root.resolve() != root.absolute():
        raise ValueError("uncontrolled evidence directory")
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or _linked_or_reparse(info):
        raise ValueError("uncontrolled evidence directory")
    path_text, declared = _split_evidence_ref(ref)
    current = root
    for part in PurePosixPath(path_text).parts:
        current = current / part
        info = current.lstat()
        if _linked_or_reparse(info):
            raise ValueError("linked evidence path")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("evidence is not a regular original file")
    if info.st_size > MAX_EVIDENCE_BYTES:
        raise ValueError("evidence document too large")
    with current.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or _linked_or_reparse(opened)
            or not os.path.samestat(info, opened)
        ):
            raise ValueError("linked or changed evidence path")
        raw = stream.read(MAX_EVIDENCE_BYTES + 1)
    if len(raw) > MAX_EVIDENCE_BYTES:
        raise ValueError("evidence document too large")
    actual = _sha(raw)
    if actual != declared:
        raise ValueError("evidence digest does not match the reference")
    try:
        doc = json.loads(raw.decode("utf8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid evidence JSON: {type(exc).__name__}") from exc
    return doc, {"path": path_text, "sha256": actual}


def _attr_record_input(record):
    return _data_digest(
        {
            "files": record["files"],
            "diff_sha256": record["diff_sha256"],
            "target": record["target"],
        }
    )


def _attr_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid {field}")


def _attr_record(record, name):
    if not isinstance(record, dict):
        raise ValueError(f"missing {name} test record")
    files = record.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"invalid {name} file digests")
    if name != "external_grader" and not files:
        raise ValueError(f"{name} must list the executed test files")
    for path, value in files.items():
        _attr_relative(path)
        if not _is_sha(value):
            raise ValueError(f"invalid {name} file digest")
    if not _is_sha(record.get("diff_sha256")):
        raise ValueError(f"invalid {name} diff")
    _attr_text(record.get("target"), f"{name} target")
    result = record.get("result")
    if result not in ATTR_RESULTS:
        raise ValueError(f"invalid {name} result")
    exit_code = record.get("exit_code")
    if result == "passed":
        if type(exit_code) is not int or exit_code != 0:
            raise ValueError(f"{name} passed with a non-zero exit")
    elif result == "failed":
        if type(exit_code) is not int or exit_code == 0:
            raise ValueError(f"{name} failed without a failing exit code")
    elif exit_code is not None and type(exit_code) is not int:
        raise ValueError(f"invalid {name} exit code")
    if record.get("input_sha256") != _attr_record_input(record):
        raise ValueError(f"{name} input digest does not match its files, diff and target")


def _attr_matching_record(doc):
    check = doc.get("check")
    kind = check.get("kind")
    if kind == "original_test":
        record = doc["tests"].get("original")
    elif kind == "supplementary_test":
        record = doc["tests"].get("supplementary")
    else:
        record = doc["tests"].get("external")
    if not isinstance(record, dict):
        raise ValueError("check has no matching recorded test execution")
    for check_field, record_field in (
        ("name", "target"),
        ("input_sha256", "input_sha256"),
        ("exit_code", "exit_code"),
        ("result", "result"),
    ):
        if check.get(check_field) != record.get(record_field):
            raise ValueError(f"check {check_field} does not match the recorded execution")
    return record


def _attr_timeline(doc):
    timeline = doc.get("timeline")
    if not isinstance(timeline, list) or len(timeline) < 2:
        raise ValueError("external modification requires a change timeline")
    previous = -1
    for item in timeline:
        if not isinstance(item, dict):
            raise ValueError("invalid workspace timeline")
        if not _is_int(item.get("version")) or not _is_sha(item.get("digest")):
            raise ValueError("invalid workspace timeline entry")
        if item["version"] <= previous:
            raise ValueError("workspace timeline is not strictly ordered")
        previous = item["version"]
    last = timeline[-1]
    if last["version"] != doc.get("workspace_version") or last["digest"] != doc.get(
        "workspace_digest"
    ):
        raise ValueError("timeline does not end at the terminal workspace snapshot")
    if not any(item["digest"] != last["digest"] for item in timeline[:-1]):
        raise ValueError("timeline does not show a workspace change")


def _attr_retrieval_projection(records):
    projected = []
    if not isinstance(records, list):
        return projected
    for item in records:
        if not isinstance(item, dict):
            continue
        sources = item.get("sources")
        source_ids = []
        if isinstance(sources, list):
            for source in sources:
                source_id = source.get("id") if isinstance(source, dict) else source
                if isinstance(source_id, str):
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


def _attr_request_projection(records):
    projected = []
    if not isinstance(records, list):
        return projected
    for item in records:
        if not isinstance(item, dict):
            continue
        sources = item.get("sources")
        source_ids = []
        if isinstance(sources, list):
            for source in sources:
                source_id = source.get("id") if isinstance(source, dict) else source
                if isinstance(source_id, str):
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


def _attr_id_list(value, field, *, allow_empty=False):
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"invalid {field}")
    if not allow_empty and not value:
        raise ValueError(f"empty {field}")
    if len(set(value)) != len(value):
        raise ValueError(f"duplicate {field}")
    return value


def _attr_check_retrieval_items(items):
    if not isinstance(items, list):
        raise ValueError("missing retrieval observation projection")
    for item in items:
        if not isinstance(item, dict) or set(item) != ATTR_RETRIEVAL_KEYS:
            raise ValueError("invalid retrieval observation projection")
        _attr_text(item.get("run_id"), "retrieval run_id")
        if not _is_int(item.get("seq")) or not _is_int(item.get("candidates")):
            raise ValueError("invalid retrieval integer field")
        if item.get("kind") not in ("rag", "memory") or item.get("channel") not in (
            "ground",
            "tool",
        ):
            raise ValueError("invalid retrieval kind or channel")
        if item.get("status") not in ATTR_RETRIEVAL_STATUSES:
            raise ValueError("invalid retrieval status")
        if not _is_sha(item.get("query_sha256")):
            raise ValueError("invalid retrieval query digest")
        _attr_id_list(item.get("source_ids"), "retrieval source ids", allow_empty=True)
    return items


def _attr_check_request_items(items):
    if not isinstance(items, list):
        raise ValueError("missing request observation projection")
    for item in items:
        if not isinstance(item, dict) or set(item) != ATTR_REQUEST_KEYS:
            raise ValueError("invalid request observation projection")
        _attr_text(item.get("run_id"), "request run_id")
        if not _is_int(item.get("seq")):
            raise ValueError("invalid request seq")
        if item.get("state") not in ("returned", "error", "prepared"):
            raise ValueError("invalid request state")
        _attr_id_list(item.get("source_ids"), "request source ids", allow_empty=True)
    return items


def _attr_bound_projection(support, context, name, digest_key):
    if name == "retrieval":
        items = _attr_check_retrieval_items(support.get(name))
    else:
        items = _attr_check_request_items(support.get(name))
    if _data_digest(items) != context.get(digest_key):
        raise ValueError(f"{name} observation does not match the same-run context")
    return items


def _attr_relevance(value, context):
    if not isinstance(value, dict) or set(value) != {"relevant_rag", "relevant_memory"}:
        raise ValueError("missing frozen relevance annotation")
    _attr_id_list(value.get("relevant_rag"), "relevant_rag", allow_empty=True)
    _attr_id_list(value.get("relevant_memory"), "relevant_memory", allow_empty=True)
    if _data_digest(value) != context.get("relevance_sha256"):
        raise ValueError("relevance annotation does not match the frozen task")
    return value


def _attr_support(doc):
    support = doc.get("support")
    if not isinstance(support, dict):
        raise ValueError("claim has no category-specific support")
    return support


def _attr_assertion_support(doc, context):
    support = _attr_support(doc)
    comparison = support.get("comparison")
    if not isinstance(comparison, dict):
        raise ValueError("assertion claim lacks controlled reference/tested comparison")
    test = doc["tests"].get("supplementary")
    if not isinstance(test, dict):
        raise ValueError("assertion claim lacks a supplementary test record")
    input_sha = test.get("input_sha256")
    if comparison.get("assertion_input_sha256") != input_sha:
        raise ValueError("comparison input is not the same supplementary assertion")
    records = {}
    for role in ("reference", "tested"):
        rec = comparison.get(role)
        if not isinstance(rec, dict) or not _is_sha(rec.get("implementation_sha256")):
            raise ValueError("comparison lacks reference or tested implementation result")
        if rec.get("input_sha256") != input_sha:
            raise ValueError(f"{role} comparison used another assertion input")
        result = rec.get("result")
        if result not in ("passed", "failed"):
            raise ValueError("controlled comparison needs a definite passed/failed result")
        exit_code = rec.get("exit_code")
        if result == "passed" and exit_code != 0:
            raise ValueError("passing comparison with non-zero exit")
        if result == "failed" and (type(exit_code) is not int or exit_code == 0):
            raise ValueError("failing comparison without a failing exit code")
        records[role] = rec
    if records["reference"]["implementation_sha256"] != doc.get("reference_sha256"):
        raise ValueError("reference implementation digest is not the frozen reference")
    if records["tested"]["implementation_sha256"] != doc.get("workspace_digest"):
        raise ValueError("tested implementation digest is not this workspace")
    ref_passed = records["reference"]["result"] == "passed"
    tested_passed = records["tested"]["result"] == "passed"
    assertion = doc.get("assertion")
    if assertion is None or (
        assertion.get("reference_passed") != ref_passed
        or assertion.get("tested_passed") != tested_passed
    ):
        raise ValueError("assertion summary disagrees with the controlled comparison")
    original = doc["tests"].get("original")
    if not isinstance(original, dict) or original.get("result") != "passed":
        raise ValueError("an assertion-only cause requires the original tests to pass")
    external = doc["tests"].get("external")
    if not isinstance(external, dict) or external.get("result") not in ("passed", "failed"):
        raise ValueError("hidden external grading original is required")
    if doc["kind"] == "wrong_additional_assertion" and external["result"] != "passed":
        raise ValueError("wrong additional assertion requires a passing external grading")
    if doc["kind"] == "correct_assertion" and external["result"] != "failed":
        raise ValueError("implementation failure requires a failing external grading")


def _attr_original_test_support(doc, context):
    support = _attr_support(doc)
    if support.get("frozen_original_sha256") != doc.get("contract_sha256"):
        raise ValueError("original test digest is not the frozen contract material")
    independent = support.get("independent_test")
    original = doc["tests"].get("original")
    if not isinstance(independent, dict) or not isinstance(original, dict):
        raise ValueError("missing independent original-test failure record")
    for field in ("target", "input_sha256", "exit_code", "result"):
        if independent.get(field) != original.get(field):
            raise ValueError("independent original-test record disagrees with the original")
    if independent.get("result") != "failed":
        raise ValueError("original test did not fail")


def _attr_external_support(doc, context):
    support = _attr_support(doc)
    external = support.get("external_source")
    if not isinstance(external, dict):
        raise ValueError("external modification lacks an external-source record")
    _attr_text(external.get("source"), "external source")
    if not _is_sha(external.get("event_sha256")):
        raise ValueError("invalid external event digest")
    paths = _attr_id_list(external.get("changed_paths"), "changed paths")
    for path in paths:
        _attr_relative(path)
    if external.get("workspace_version") != doc.get("workspace_version"):
        raise ValueError("external source version is not the terminal version")
    if external.get("workspace_digest") != doc.get("workspace_digest"):
        raise ValueError("external source digest is not the terminal digest")


def _attr_retrieval_support(doc, kind, context):
    support = _attr_support(doc)
    retrieval = _attr_bound_projection(support, context, "retrieval", "retrieval_sha256")
    requests = _attr_bound_projection(support, context, "requests", "requests_sha256")
    if any(item["run_id"] != doc.get("run_id") for item in retrieval + requests):
        raise ValueError("retrieval evidence belongs to another run")
    if not retrieval or not any(item["state"] == "returned" for item in requests):
        raise ValueError(
            "retrieval error requires same-run retrieval and returned request evidence"
        )
    if kind == "retrieval":
        relevance = _attr_relevance(support.get("relevant"), context)
        missed = _attr_id_list(support.get("missed"), "missed relevant ids")
        relevant_ids = set(relevance["relevant_rag"]) | set(relevance["relevant_memory"])
        if not set(missed) <= relevant_ids:
            raise ValueError("missed id is not part of the frozen relevance annotation")
        observed = {sid for item in retrieval for sid in item["source_ids"]}
        if set(missed) & observed:
            raise ValueError("claimed missed id was actually retrieved")
        return
    recalled = _attr_id_list(support.get("recalled"), "recalled ids")
    observed = {
        sid for item in retrieval if item["status"] == "ok_hit" for sid in item["source_ids"]
    }
    if set(recalled) != observed:
        raise ValueError("recalled ids do not match the actual ok_hit retrieval")
    dropped = _attr_id_list(support.get("not_in_request"), "not_in_request ids")
    if not set(dropped) <= set(recalled):
        raise ValueError("dropped id was not recalled")
    request_ids = {
        sid for item in requests if item["state"] == "returned" for sid in item["source_ids"]
    }
    if set(dropped) & request_ids:
        raise ValueError("claimed dropped id is present in the final request")
    _attr_text(support.get("pruning_basis"), "pruning basis")


def _attr_application_support(doc, context):
    support = _attr_support(doc)
    requests = _attr_bound_projection(support, context, "requests", "requests_sha256")
    if any(item["run_id"] != doc.get("run_id") for item in requests):
        raise ValueError("application evidence belongs to another run")
    injected = {
        sid for item in requests if item["state"] == "returned" for sid in item["source_ids"]
    }
    material = _attr_id_list(support.get("material_ids"), "material ids")
    if not set(material) <= injected:
        raise ValueError("material id was not injected into the final request")
    if support.get("contract_sha256") != doc.get("contract_sha256"):
        raise ValueError("application conflict does not bind the frozen contract")
    if support.get("implementation_sha256") != doc.get("workspace_digest"):
        raise ValueError("application conflict does not bind this implementation")
    _attr_text(support.get("conflict"), "contract conflict")


def _attr_validate_support(doc, kind, context):
    if kind == "unknown":
        return
    if kind in ("wrong_additional_assertion", "correct_assertion"):
        _attr_assertion_support(doc, context)
    elif kind == "original_test":
        _attr_original_test_support(doc, context)
    elif kind == "stale_workspace":
        _attr_external_support(doc, context)
    elif kind in ("retrieval", "not_injected"):
        _attr_retrieval_support(doc, kind, context)
    elif kind == "wrong_application":
        _attr_application_support(doc, context)
    elif kind == "not_submitted":
        raise ValueError("submission or recovery events cannot be observed in the offline schema")


def _validate_attribution_document(doc, kind, context):
    """Validate one attribution original as data; never execute its contents."""
    if not isinstance(doc, dict) or doc.get("schema") != ATTR_SCHEMA:
        raise ValueError("unsupported attribution document")
    if (
        not isinstance(doc.get("kind"), str)
        or doc.get("kind") not in RETAINED
        or doc.get("kind") != kind
    ):
        raise ValueError("original document kind does not match the claim")
    if doc.get("stage") not in ATTR_STAGES:
        raise ValueError("unknown primary failure stage")
    for field in ("experiment_id", "task_id", "trial_id", "run_id"):
        _attr_text(doc.get(field), field)
    if not _is_int(doc.get("attempt"), 1) or not _is_int(doc.get("workspace_version")):
        raise ValueError("invalid attribution attempt or workspace version")
    for field in ("workspace_digest", "snapshot_digest", "contract_sha256", "reference_sha256"):
        if not _is_sha(doc.get(field)):
            raise ValueError(f"invalid {field}")
    check = doc.get("check")
    if not isinstance(check, dict):
        raise ValueError("missing check identity")
    _attr_text(check.get("name"), "check name")
    if (
        not isinstance(check.get("kind"), str)
        or check.get("kind") not in ATTR_CHECK_KINDS
        or not _is_sha(check.get("input_sha256"))
    ):
        raise ValueError("invalid check identity")
    if check.get("result") not in ATTR_RESULTS:
        raise ValueError("invalid check result")
    exit_code = check.get("exit_code")
    if check["result"] == "passed" and exit_code != 0:
        raise ValueError("passed check with non-zero exit")
    if check["result"] == "failed" and (type(exit_code) is not int or exit_code == 0):
        raise ValueError("failed check without a failing exit code")
    if (
        check["result"] in ("timeout", "unavailable")
        and exit_code is not None
        and type(exit_code) is not int
    ):
        raise ValueError("invalid check exit code")
    tests = doc.get("tests")
    if not isinstance(tests, dict):
        raise ValueError("missing original test records")
    _attr_record(tests.get("original"), "original")
    if tests.get("supplementary") is not None:
        _attr_record(tests.get("supplementary"), "supplementary")
    if tests.get("external") is not None:
        _attr_record(tests.get("external"), "external_grader")
    assertion = doc.get("assertion")
    if assertion is not None and (
        not isinstance(assertion, dict)
        or type(assertion.get("reference_passed")) is not bool
        or type(assertion.get("tested_passed")) is not bool
    ):
        raise ValueError("invalid reference/tested assertion comparison")
    if doc.get("timeline") is not None:
        _attr_timeline(doc)
    record = _attr_matching_record(doc)
    test = tests.get("supplementary")
    if kind in ("wrong_additional_assertion", "correct_assertion"):
        if check["kind"] != "supplementary_test" or test is None or test.get("result") != "failed":
            raise ValueError("claim requires a failed supplementary test")
        if assertion is None:
            raise ValueError("claim requires reference and tested assertion results")
        if test["result"] != "failed":
            proved = None
        elif assertion["reference_passed"] is False:
            proved = "wrong_additional_assertion"
        elif assertion["reference_passed"] is True and assertion["tested_passed"] is False:
            proved = "correct_assertion"
        else:
            proved = None
        if proved != kind:
            raise ValueError("assertion comparison does not prove the claimed kind")
    elif kind == "original_test":
        if check["kind"] != "original_test" or record.get("result") != "failed":
            raise ValueError("claim requires an independently failed original test")
    elif kind == "stale_workspace":
        _attr_timeline(doc)
    for field in ATTR_IDENTITY_FIELDS:
        if field not in context:
            raise ValueError(f"missing attribution context field {field}")
        if doc.get(field) != context[field]:
            raise ValueError(f"{field} does not match this trial")
    _attr_validate_support(doc, kind, context)


def _verify_claim(claim, context, evidence_root, scope, references, violations):
    """Return (verified, mapped tag, stage, detail) for one raw annotation."""
    raw_kind = claim.get("kind") if isinstance(claim, dict) else None
    kind = raw_kind if isinstance(raw_kind, str) else None
    detail = {"kind": kind, "verified": False, "refs": [], "reasons": []}
    if not isinstance(claim, dict) or kind not in RETAINED:
        detail["reasons"].append("annotation is not an object or has an unknown failure kind")
        violations.append(
            _issue("invalid_attribution_claim", "malformed or unknown annotation", scope)
        )
        return False, "unattributed", None, detail
    refs = claim.get("evidence_refs")
    if (
        not isinstance(refs, list)
        or not refs
        or not all(isinstance(ref, str) for ref in refs)
        or len(set(refs)) != len(refs)
    ):
        detail["reasons"].append("missing or duplicate evidence references")
    else:
        stages = set()
        failed = False
        for ref in refs:
            item = {"ref": ref, "verified": False}
            try:
                doc, meta = _load_evidence_document(evidence_root, ref)
                _validate_attribution_document(doc, kind, context)
                item.update(meta)
                item["verified"] = True
                item["stage"] = doc["stage"]
                stages.add(doc["stage"])
            except (ValueError, OSError, KeyError, TypeError) as exc:
                detail["reasons"].append(f"{ref}: {type(exc).__name__}: {exc}")
                failed = True
            detail["refs"].append(item)
            references.append(
                {
                    "trial_id": context["trial_id"],
                    "attempt": context["attempt"],
                    "kind": kind,
                    "ref": ref,
                    "verified": item["verified"],
                    "reasons": [] if item["verified"] else detail["reasons"][-1:],
                }
            )
        if failed or not refs:
            detail["reasons"].append("one or more attribution references did not verify")
        else:
            detail["verified"] = True
            tag = RETAINED[kind]
            primary = next((s for s in ATTR_STAGES if s in stages), None)
            return True, tag, primary, detail
    violations.append(
        _issue(
            "attribution_claim_rejected",
            f"{kind}: " + "; ".join(detail["reasons"][:3]),
            scope,
        )
    )
    return False, "unattributed", None, detail


def _derive_failure_tags(info, evidence_root, violations, references):
    """Recompute attribution from raw claims and originals, then derived tags."""
    row = info["row"]
    scope = info["scope"]
    tags = set()
    stages = set()
    claims_out = []
    verified_claims = []
    rejected = False
    annotations = row.get("annotations")
    if not isinstance(annotations, list):
        violations.append(_issue("invalid_annotations", "annotations is not a list", scope))
        annotations = []
    for claim in annotations:
        verified, tag, stage, detail = _verify_claim(
            claim, info["attribution_context"], evidence_root, scope, references, violations
        )
        claims_out.append(detail)
        if verified:
            verified_claims.append((detail["kind"], tag, stage))
        else:
            rejected = True
    verified_kinds = {kind for kind, _tag, _stage in verified_claims}
    conflicts = [sorted(pair) for pair in ATTR_CONFLICTING_KINDS if pair <= verified_kinds]
    conflicted = {kind for pair in conflicts for kind in pair}
    if rejected:
        tags.add("unattributed")
    for kind, tag, stage in verified_claims:
        if kind in conflicted:
            continue
        tags.add(tag)
        if stage:
            stages.add(stage)
    if conflicts:
        tags.add("unattributed")
    external = info["external_verdict"]
    internal_success = info["internal_success"]
    delivered_claim = bool(internal_success and external is True)
    conflict = info.get("version_conflict", False)
    if external is True and not delivered_claim and not conflict:
        tags.add("solved_not_delivered")
    if external is None:
        tags.add("external_unavailable")
    if info["status"] == "succeeded" and external is False and not conflict:
        tags.add("false_success")
    if info["human_required"]:
        tags.add("human_required")
    if (
        not delivered_claim
        and (not conflict or external is None or claims_out)
        and not any(tag in ATTR_CAUSE_TAGS for tag in tags)
    ):
        tags.add("unattributed")
    sorted_tags = sorted(tags)
    stored = row.get("failure_tags")
    if isinstance(stored, list) and all(isinstance(item, str) for item in stored):
        if set(stored) != tags:
            violations.append(
                _issue(
                    "failure_tags_summary_mismatch",
                    f"stored={sorted(set(stored))} recomputed={sorted_tags}",
                    scope,
                )
            )
    elif "failure_tags" in row:
        violations.append(_issue("invalid_failure_tags", "failure_tags is not a text list", scope))
    ordered_stages = sorted(stages, key=ATTR_STAGES.index)
    info["failure_tags"] = sorted_tags
    info["failure_stages"] = ordered_stages
    info["primary_failure_stage"] = ordered_stages[0] if ordered_stages else None
    info["attribution"] = {
        "claims": claims_out,
        "verified_kinds": sorted({c["kind"] for c in claims_out if c.get("verified")}),
        "rejected": sum(not c.get("verified", False) for c in claims_out),
        "conflicts": conflicts,
    }


# --- raw terminal and event checks -----------------------------------------


def _checks_verified(decision, checks, workspace_digest):
    if not isinstance(decision, dict) or not isinstance(checks, list):
        return False
    if not isinstance(workspace_digest, str) or not workspace_digest:
        return False
    ids = decision.get("evidence_ids", [])
    version = decision.get("workspace_version")
    if (
        version is None
        or decision.get("allowed") is not True
        or decision.get("status") != "verified"
        or decision.get("workspace_digest") != workspace_digest
        or decision.get("snapshot_digest", workspace_digest) != workspace_digest
        or decision.get("missing_checks")
        or decision.get("invalid_checks")
        or decision.get("stale_evidence")
        or not isinstance(ids, list)
        or not ids
        or len(set(ids)) != len(ids)
    ):
        return False
    latest = {}
    seen = set()
    for check in checks:
        if not isinstance(check, dict):
            return False
        evidence_id = check.get("evidence_id")
        check_id = check.get("check_id")
        if not evidence_id or evidence_id in seen:
            return False
        if not check_id and (len(checks) != 1 or "check_id" in check):
            return False
        seen.add(evidence_id)
        latest[check_id] = check
    current = set()
    for evidence in latest.values():
        if (
            evidence.get("status") == "passed"
            and evidence.get("source", "harness") == "harness"
            and evidence.get("exit_code", 0) == 0
            and evidence.get("isolation") == "readonly"
            and evidence.get("workspace_version") == version
            and evidence.get("files_digest") == workspace_digest
            and not evidence.get("protection_issues")
            and not evidence.get("agent_initiated")
        ):
            current.add(evidence["evidence_id"])
    try:
        return set(ids) <= current
    except TypeError:
        return False


def _external_verdict(checks, scope, violations):
    """Derive verdict, completeness, reasons and unjudged retry evidence independently."""
    if not isinstance(checks, list):
        return None, False, ["external_checks missing or invalid"], False
    if not checks:
        return None, False, ["external_checks is empty"], True
    required = {"tests_intact", "tests_pass", "python"}
    kinds = set()
    definite_failure = False
    unavailable_seen = False
    malformed = False
    for index, check in enumerate(checks):
        if not isinstance(check, dict):
            # The general evidence-array check already reports this element.
            malformed = True
            continue
        name = check.get("name")
        passed = check.get("passed")
        unavailable = check.get("unavailable", False)
        if (
            not isinstance(name, str)
            or not name.strip()
            or type(passed) is not bool
            or type(unavailable) is not bool
            or (passed and unavailable)
        ):
            violations.append(
                _issue(
                    "invalid_external_check",
                    f"external_checks[{index}] has invalid name, passed or unavailable",
                    scope,
                )
            )
            malformed = True
            continue
        kinds.add(name.partition("(")[0])
        if unavailable:
            unavailable_seen = True
        elif passed is False:
            definite_failure = True
    if definite_failure:
        complete = required <= kinds and not unavailable_seen and not malformed
        return False, complete, ["definite external failure"], False
    if malformed:
        return None, False, ["invalid external check"], False
    if not required <= kinds:
        return None, False, ["external checks missing required kinds"], False
    if unavailable_seen:
        return None, False, ["external check unavailable"], True
    return True, True, [], False


def _replay_and_validate_events(info, spec, violations):
    """Independent replay of retrieval, memory reads, tool events and requests."""
    row = info["row"]
    scope = info["scope"]
    run_id = row.get("run_id")
    enabled = {kind for kind, active in zip(TOOLS, GROUPS[spec["group"]], strict=True) if active}
    events = {}
    names = ("tool_events", "retrieval", "memory_reads", "requests")
    for name in names:
        records = row.get(name)
        if not isinstance(records, list):
            violations.append(_issue("invalid_event_list", f"{name} is not a list", scope))
            return {
                "ok": False,
                "reasons": [f"{name} is not a list"],
                "hard": True,
                "status_counts": Counter(),
                "ground_kinds": [],
                "returned_requests": 0,
                "open_tool_calls": [],
            }
        previous = 0
        for record in records:
            if not isinstance(record, dict) or record.get("run_id") != run_id:
                violations.append(
                    _issue("event_run_mismatch", f"{name} record has wrong run_id", scope)
                )
                return {"ok": False, "reasons": ["event run_id mismatch"], "hard": True}
            seq = record.get("seq")
            if type(seq) is not int or seq <= previous or seq in events:
                violations.append(
                    _issue("event_sequence_invalid", f"{name} sequence invalid at {seq}", scope)
                )
                return {"ok": False, "reasons": ["event sequence invalid"], "hard": True}
            events[seq] = name, record
            previous = seq
    hard = []
    hits = {}
    reads = {}
    called = {}
    completed = {}
    tool_retrievals = {}
    tool_retrieval_seen = set()
    ground_memory_scopes = {}
    status_counts = Counter()
    ground_kinds = []
    returned_requests = 0
    injected = Counter()
    for seq in sorted(events):
        name, record = events[seq]
        if name == "tool_events":
            call, tool = record.get("call_id"), record.get("tool")
            if (
                not isinstance(call, str)
                or not call.strip()
                or tool not in TOOLS.values()
                or record.get("event") not in ("called", "result")
            ):
                hard.append("invalid tool event")
                continue
            if record["event"] == "called":
                if call in called:
                    hard.append("duplicate tool called event")
                else:
                    called[call] = tool
            else:
                if (
                    call not in called
                    or call in completed
                    or called[call] != tool
                    or type(record.get("ok")) is not bool
                ):
                    hard.append("invalid tool result event")
                    continue
                if record["ok"] and not tool_retrievals.get(call):
                    hard.append("successful tool call has no tool retrieval")
                completed[call] = record["ok"]
        elif name == "retrieval":
            kind, channel, call = record.get("kind"), record.get("channel"), record.get("call_id")
            if kind not in TOOLS:
                hard.append("unknown retrieval kind")
                continue
            status = record.get("status")
            if status not in RETRIEVAL_STATUSES:
                hard.append(f"unknown retrieval status {status!r}")
                continue
            status_counts[status] += 1
            chain_ok = False
            if channel == "tool":
                if (
                    not isinstance(call, str)
                    or not call.strip()
                    or call not in called
                    or call in completed
                    or called.get(call) != TOOLS[kind]
                ):
                    hard.append("invalid tool retrieval chain")
                elif call in tool_retrieval_seen:
                    hard.append("duplicate tool retrieval for one call")
                else:
                    tool_retrieval_seen.add(call)
                    chain_ok = True
            elif channel == "ground":
                if call is not None:
                    hard.append("ground retrieval carries a tool call id")
                ground_kinds.append(kind)
            else:
                hard.append("unknown retrieval channel")
            backend = record.get("backend")
            if kind == "memory":
                identity = record.get("scope_sha256")
                if backend != "openviking" or not isinstance(identity, str) or not identity.strip():
                    hard.append("memory backend or scope identity is invalid")
                else:
                    owner = (spec["unit_id"], spec["group"])
                    previous_owner = info["memory_owners"].setdefault(identity, owner)
                    if previous_owner != owner:
                        violations.append(
                            _issue(
                                "isolation_conflict",
                                "memory scope identity shared across groups or units",
                                scope,
                            )
                        )
                        hard.append("memory scope isolation conflict")
            else:
                identity = record.get("workspace_sha256")
                if (
                    backend != "PgChunkStore"
                    or not isinstance(identity, str)
                    or not identity.strip()
                ):
                    hard.append("rag backend or workspace identity is invalid")
                else:
                    previous_owner = info["rag_owners"].setdefault(identity, run_id)
                    if previous_owner != run_id:
                        violations.append(
                            _issue(
                                "isolation_conflict",
                                "rag workspace identity shared across runs",
                                scope,
                            )
                        )
                        hard.append("rag workspace isolation conflict")
            if status in ("disabled", "not_attempted"):
                hard.append(f"retrieval uses non-executed status {status}")
                continue
            if status in DEGRADED_STATUSES:
                source_list = record.get("sources")
                if source_list is not None and (
                    not isinstance(source_list, list)
                    or any(not isinstance(item, dict) for item in source_list)
                ):
                    hard.append("degraded retrieval sources is not a list")
                continue
            sources = record.get("sources")
            candidates = record.get("candidates")
            query_sha = record.get("query_sha256")
            if (
                not isinstance(sources, list)
                or type(candidates) is not int
                or candidates < 0
                or not _is_sha(query_sha)
                or len(sources) > candidates
            ):
                hard.append("invalid retrieval counts, sources or query digest")
                continue
            if channel == "ground" and query_sha != info["prompt_sha256"]:
                hard.append("ground query digest does not match frozen prompt")
            keys = []
            for source in sources:
                if not isinstance(source, dict) or not isinstance(source.get("id"), str):
                    keys.append(None)
                    continue
                body = source.get("body_sha256")
                if not source["id"].strip() or not _is_sha(body):
                    keys.append(None)
                    continue
                if kind == "memory":
                    if not _is_sha(source.get("rendered_sha256")):
                        keys.append(None)
                        continue
                    keys.append((source["id"], body, source["rendered_sha256"]))
                else:
                    keys.append((source["id"], body))
            if None in keys:
                hard.append("retrieval hit has an invalid source digest")
                continue
            expected = "ok_hit" if sources else "filtered_empty" if candidates else "ok_empty"
            if status != expected:
                hard.append(f"retrieval status {status} conflicts with its counts")
            if (
                kind == "memory"
                and status == "filtered_empty"
                and record.get("below_threshold") != candidates
            ):
                hard.append("memory filtered_empty below_threshold does not match count")
            if channel == "tool" and chain_ok:
                tool_retrievals[call] = seq
            if status == "ok_hit":
                hit_scope = record.get("scope_sha256")
                if (
                    channel == "ground"
                    and kind == "memory"
                    and (not isinstance(hit_scope, str) or not hit_scope.strip())
                ):
                    hard.append("memory ground hit has no valid scope identity")
                hits[seq] = (
                    kind,
                    call if channel == "tool" else None,
                    hit_scope if kind == "memory" else None,
                    set(keys),
                )
                if channel == "ground" and kind == "memory":
                    for key in keys:
                        ground_memory_scopes.setdefault(key[0], set()).add(hit_scope)
        elif name == "memory_reads":
            key, scope_hash = record.get("id"), record.get("scope_sha256")
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(scope_hash, str)
                or not scope_hash.strip()
            ):
                hard.append("invalid memory readback identity")
                continue
            if "memory" not in enabled:
                hard.append("memory_reads: readback present for disabled memory capability")
                continue
            scopes = ground_memory_scopes.get(key)
            if not scopes or scope_hash not in scopes:
                hard.append("memory_reads: readback has no prior same-scope ground recall")
                continue
            body, rendered = record.get("body_sha256"), record.get("rendered_sha256")
            if not ((body is None and rendered is None) or (_is_sha(body) and _is_sha(rendered))):
                hard.append("memory_reads: invalid readback digests")
                continue
            reads[key] = record
        else:
            state = record.get("state")
            sources = record.get("sources")
            if state not in ("returned", "error") or not isinstance(sources, list):
                hard.append("invalid request state or sources")
                continue
            if state == "returned":
                returned_requests += 1
            for source in sources:
                if not isinstance(source, dict):
                    hard.append("invalid request source")
                    continue
                ref = source.get("retrieval_seq")
                if type(ref) is not int or ref not in hits or "tool_call_id" not in source:
                    hard.append("injected source does not reference a prior hit")
                    continue
                kind, call, hit_scope, keys = hits[ref]
                if source.get("kind") != kind or source.get("tool_call_id") != call:
                    hard.append("injected source kind or call does not match the hit")
                    continue
                if kind == "memory":
                    key = (
                        (source.get("id"), source.get("body_sha256"), source.get("rendered_sha256"))
                        if _is_sha(source.get("body_sha256"))
                        and _is_sha(source.get("rendered_sha256"))
                        else None
                    )
                else:
                    key = (
                        (source.get("id"), source.get("body_sha256"))
                        if _is_sha(source.get("body_sha256"))
                        else None
                    )
                if key is None or key not in keys:
                    hard.append("injected source body/id digest does not match the hit")
                    continue
                if call is not None and completed.get(call) is not True:
                    hard.append("injected tool source has no successful tool result")
                    continue
                if kind == "memory" and call is None:
                    read = reads.get(key[0])
                    read_key = (
                        (read.get("id"), read.get("body_sha256"), read.get("rendered_sha256"))
                        if isinstance(read, dict)
                        and _is_sha(read.get("body_sha256"))
                        and _is_sha(read.get("rendered_sha256"))
                        else None
                    )
                    if (
                        read is None
                        or read.get("seq", -1) <= ref
                        or read.get("scope_sha256") != hit_scope
                        or read_key != key
                    ):
                        hard.append("ground memory injection lacks a valid prior readback")
                        continue
                injected[kind] += 1
    open_calls = sorted(set(called) - set(completed))
    # Coverage checks in the same spirit as the candidate evidence contract.
    soft = []
    for request in row.get("requests", []) if isinstance(row.get("requests"), list) else []:
        if (
            isinstance(request, dict)
            and request.get("state") == "returned"
            and "sources" not in request
        ):
            soft.append("returned request has no source list")
    if returned_requests == 0:
        soft.append("requests: no returned request observed")
    if sorted(ground_kinds) != sorted(enabled):
        soft.append("retrieval: ground kinds do not match frozen enabled capabilities")
    if open_calls:
        soft.append("tool_events: tool calls without a recorded result")
    if hard:
        for reason in sorted(set(hard)):
            violations.append(_issue("evidence_replay_conflict", reason, scope))
    return {
        "ok": not hard,
        "hard": bool(hard),
        "reasons": sorted(set(hard)),
        "soft_reasons": sorted(set(soft)),
        "status_counts": status_counts,
        "ground_kinds": ground_kinds,
        "returned_requests": returned_requests,
        "injected": dict(injected),
        "open_tool_calls": open_calls,
        "degraded": sorted(s for s in status_counts if s in DEGRADED_STATUSES),
        "intervention_ok": not hard and not soft,
    }


# --- ledger ----------------------------------------------------------------


def _audit_ledger_full(journal, specs, attempts, violations):
    scope = "ledger"
    fatal = []
    opened = False
    pending = None
    used_ids = set()
    settlements = Counter()
    settlements_by_attempt = Counter()
    overruns = []
    sessions = 0
    active_seconds = 0.0
    manual = []
    attempts_by_trial = defaultdict(set)
    for row in attempts:
        if (
            isinstance(row, dict)
            and row.get("trial_id") in specs
            and type(row.get("attempt")) is int
        ):
            attempts_by_trial[row["trial_id"]].add(row["attempt"])
    if not isinstance(journal, list):
        fatal.append("journal is not a list")
        journal = []
    for index, row in enumerate(journal):
        if not isinstance(row, dict):
            fatal.append(f"entry {index} is not an object")
            continue
        kind = row.get("kind")
        if kind == "start":
            at = row.get("at")
            if opened or not _is_number(at) or at < 0:
                fatal.append(f"invalid session start at entry {index}")
                continue
            opened = True
        elif kind == "end":
            if not opened:
                fatal.append(f"unmatched session end at entry {index}")
                continue
            seconds = row.get("seconds")
            if not _is_number(seconds) or seconds < 0:
                fatal.append(f"invalid active-time entry at {index}")
                continue
            active_seconds += float(seconds)
            opened = False
            sessions += 1
        elif kind in ("reserve", "settle"):
            key, trial, amount = row.get("id"), row.get("trial"), row.get("amount")
            if (
                not isinstance(key, str)
                or not key.strip()
                or trial not in specs
                or type(amount) is not int
                or amount < 0
            ):
                fatal.append(f"invalid budget entry at {index}")
                continue
            allowed_attempts = attempts_by_trial.get(trial, set())
            attempt_value = row.get("attempt")
            if attempt_value is None and allowed_attempts == {1}:
                attempt_value = 1
            if type(attempt_value) is not int or attempt_value not in allowed_attempts:
                fatal.append(f"invalid attempt attribution at entry {index}")
                continue
            if kind == "reserve":
                if not opened or pending is not None or key in used_ids or amount == 0:
                    fatal.append(f"invalid reservation at entry {index}")
                    continue
                used_ids.add(key)
                pending = {
                    "id": key,
                    "trial": trial,
                    "attempt": attempt_value,
                    "amount": amount,
                }
            else:
                if not opened and row.get("source") != "bill_review":
                    fatal.append(f"charge outside a session at entry {index}")
                    continue
                if (
                    pending is None
                    or key != pending["id"]
                    or trial != pending["trial"]
                    or attempt_value != pending["attempt"]
                ):
                    fatal.append(f"unmatched settlement at entry {index}")
                    continue
                if row.get("source") == "bill_review":
                    manual.append(
                        {
                            "id": key,
                            "trial": trial,
                            "attempt": attempt_value,
                            "amount": amount,
                        }
                    )
                if amount > pending["amount"]:
                    overruns.append(key)
                settlements[trial] += amount
                settlements_by_attempt[(trial, attempt_value)] += amount
                pending = None
        else:
            fatal.append(f"unsupported budget entry kind {kind!r} at entry {index}")
    if opened:
        fatal.append("unclosed session at end of journal")
    declared = Counter()
    declared_by_attempt = Counter()
    declared_problems = []
    for row in attempts:
        if not isinstance(row, dict):
            continue
        trial, cost = row.get("trial_id"), row.get("cost_micro_usd")
        if type(cost) is int and cost >= 0:
            declared[trial] += cost
            if type(row.get("attempt")) is int:
                declared_by_attempt[(trial, row["attempt"])] += cost
        else:
            declared_problems.append(trial)
    if not sessions:
        fatal.append("budget journal has no completed session")
    pending_trial = pending["trial"] if isinstance(pending, dict) else None
    pending_key = (pending["trial"], pending["attempt"]) if isinstance(pending, dict) else None
    mismatches = []
    for trial in sorted(set(declared) | set(settlements)):
        if pending_trial is not None and trial == pending_trial:
            continue
        if declared.get(trial, 0) != settlements.get(trial, 0):
            mismatches.append(trial)
    attempt_mismatches = []
    for trial, attempt in sorted(set(declared_by_attempt) | set(settlements_by_attempt)):
        if pending_key == (trial, attempt):
            continue
        if declared_by_attempt.get((trial, attempt), 0) != settlements_by_attempt.get(
            (trial, attempt), 0
        ):
            attempt_mismatches.append(f"{trial}#attempt-{attempt}")
    ledger_violations = [*overruns, *mismatches, *attempt_mismatches]
    if not sessions:
        ledger_violations.append("missing_session")
    for detail in fatal:
        violations.append(_issue("ledger_invalid", detail, scope))
    for trial in mismatches:
        violations.append(
            _issue(
                "ledger_declared_mismatch",
                f"declared={declared.get(trial, 0)} settled={settlements.get(trial, 0)}",
                trial,
            )
        )
    for key in overruns:
        violations.append(_issue("ledger_settlement_exceeded_reservation", f"request {key}", scope))
    for trial, attempt in sorted(set(declared_by_attempt) | set(settlements_by_attempt)):
        if pending_key == (trial, attempt):
            continue
        declared_amount = declared_by_attempt.get((trial, attempt), 0)
        settled_amount = settlements_by_attempt.get((trial, attempt), 0)
        if declared_amount != settled_amount:
            violations.append(
                _issue(
                    "ledger_attempt_mismatch",
                    f"attempt {attempt}: declared={declared_amount} settled={settled_amount}",
                    trial,
                )
            )
    cleared = (
        not fatal
        and pending is None
        and not overruns
        and not mismatches
        and not attempt_mismatches
        and bool(sessions)
        and not declared_problems
    )
    by_attempt = {}
    for (trial, attempt), amount in sorted(settlements_by_attempt.items()):
        by_attempt.setdefault(trial, {})[str(attempt)] = amount
    declared_nested = {}
    for (trial, attempt), amount in sorted(declared_by_attempt.items()):
        declared_nested.setdefault(trial, {})[str(attempt)] = amount
    return {
        "settled_micro_usd": sum(settlements.values()),
        "by_trial": dict(sorted(settlements.items())),
        "by_attempt": by_attempt,
        "declared_micro_usd": sum(declared.values()),
        "declared_by_trial": dict(sorted(declared.items())),
        "declared_by_attempt": declared_nested,
        "unsettled_micro_usd": pending["amount"] if pending else 0,
        "unsettled_trial": pending_trial,
        "unsettled_attempt": pending["attempt"] if isinstance(pending, dict) else None,
        "violations": ledger_violations,
        "cleared": cleared,
        "active_seconds": active_seconds,
        "sessions": sessions,
        "manual_reconciliations": manual,
        "declared_cost_problems": sorted(set(declared_problems)),
        "structural_errors": fatal,
    }


# --- statistics ------------------------------------------------------------


def _kl_edge(value, toward, n):
    limit = -math.log(ALPHA) / n
    if value in (0, 1):
        if toward == value:
            return value
        edge = -math.expm1(-limit)
        return edge if value == 0 else 1 - edge
    near, far = value, toward
    for _ in range(72):
        midpoint = (near + far) / 2
        if midpoint <= 0 or midpoint >= 1:
            far = midpoint
            continue
        kl = value * math.log(value / midpoint) + (1 - value) * math.log(
            (1 - value) / (1 - midpoint)
        )
        if kl > limit:
            far = midpoint
        else:
            near = midpoint
    return (near + far) / 2


def _kl_interval(values, bound):
    n = len(values)
    if not n:
        return None
    positive = sum(max(0.0, d) / bound for d in values) / n
    negative = sum(max(0.0, -d) / bound for d in values) / n
    return (
        bound * (_kl_edge(positive, 0, n) - _kl_edge(negative, 1, n)),
        bound * (_kl_edge(positive, 1, n) - _kl_edge(negative, 0, n)),
    )


def _decision_full(name, estimate, interval):
    if interval is None:
        return "insufficient"
    lo, hi = interval
    if name == "interaction":
        return (
            "interaction"
            if (estimate >= 0.2 and lo > 0) or (estimate <= -0.2 and hi < 0)
            else "insufficient"
        )
    if estimate >= 0.1 and lo > 0:
        return "gain"
    if estimate <= -0.1 and hi < 0:
        return "harm"
    if lo >= -0.1 and hi <= 0.1:
        return "no_practical_difference"
    return "insufficient"


def _effects_from_grades(unit_values, missing_ids, forced=None, with_bootstrap=False):
    """Independent bounded-KL paired effect calculation on graded unit values."""
    result = {}
    for name, coefficients in WEIGHTS.items():
        bound = 2 if name == "interaction" else 1
        differences = defaultdict(list)
        bounds = defaultdict(list)
        for (layer, _), targets in unit_values.items():
            if layer not in LAYERS:
                continue
            vals = []
            for target in targets.values():
                row = []
                for group, _weight in zip("ABCD", coefficients, strict=True):
                    value = target[group]
                    if forced is not None and target.get("_trial", {}).get(group) in forced:
                        value = forced[target["_trial"][group]]
                    row.append(value)
                vals.append(row)
            lowers = [
                sum(
                    weight * (value if value is not None else int(weight < 0))
                    for weight, value in zip(coefficients, row, strict=True)
                )
                for row in vals
            ]
            uppers = [
                sum(
                    weight * (value if value is not None else int(weight > 0))
                    for weight, value in zip(coefficients, row, strict=True)
                )
                for row in vals
            ]
            bounds[layer].append((sum(lowers) / len(lowers), sum(uppers) / len(uppers)))
            if all(value is not None for row in vals for value in row):
                differences[layer].append(sum(lowers) / len(lowers))
        complete = all(differences[layer] for layer in LAYERS)
        n = sum(len(differences[layer]) for layer in LAYERS)
        estimate = None
        interval = None
        if complete:
            estimate = sum(
                sum(differences[layer]) / len(differences[layer]) for layer in LAYERS
            ) / len(LAYERS)
            scales = {layer: n / (len(LAYERS) * len(differences[layer])) for layer in LAYERS}
            scaled = [d * scales[layer] for layer in LAYERS for d in differences[layer]]
            interval = _kl_interval(scaled, bound * max(scales.values()))
            if interval is not None:
                interval = (max(-bound, interval[0]), min(bound, interval[1]))
        missing_bounds = None
        if all(bounds[layer] for layer in LAYERS):
            missing_bounds = (
                sum(sum(item[0] for item in bounds[layer]) / len(bounds[layer]) for layer in LAYERS)
                / len(LAYERS),
                sum(sum(item[1] for item in bounds[layer]) / len(bounds[layer]) for layer in LAYERS)
                / len(LAYERS),
            )
        result[name] = {
            "estimate": estimate,
            "interval": list(interval) if interval is not None else None,
            "missing_bounds": list(missing_bounds) if missing_bounds is not None else None,
            "decision": "insufficient" if missing_ids else _decision_full(name, estimate, interval),
        }
    return result


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _layer_delta_from_grades(unit_values, forced=None):
    delta = {}
    for layer in (*LAYERS, "N"):
        for group in ("B", "C", "D"):
            comparisons = []
            for (unit_layer, _), targets in unit_values.items():
                if unit_layer != layer:
                    continue
                values = []
                ok = True
                for target in targets.values():
                    row = []
                    for key in (group, "A"):
                        value = target[key]
                        if forced is not None and target.get("_trial", {}).get(key) in forced:
                            value = forced[target["_trial"][key]]
                        row.append(value)
                    if None in row:
                        ok = False
                        break
                    values.append(row[0] - row[1])
                if ok:
                    comparisons.append(sum(values) / len(values))
            delta[layer, group] = sum(comparisons) / len(comparisons) if comparisons else None
    return delta


def _simple_effects_full(unit_values):
    result = {}
    for name, (first, second) in {
        "rag_memory_off": ("A", "B"),
        "rag_memory_on": ("C", "D"),
        "memory_rag_off": ("A", "C"),
        "memory_rag_on": ("B", "D"),
    }.items():
        by_layer = defaultdict(list)
        for (layer, _), targets in unit_values.items():
            if layer not in LAYERS:
                continue
            ok = all(value is not None for target in targets.values() for value in target.values())
            if not ok:
                continue
            by_layer[layer].append(
                sum(target[second] - target[first] for target in targets.values()) / len(targets)
            )
        result[name] = (
            sum(sum(by_layer[layer]) / len(by_layer[layer]) for layer in LAYERS) / len(LAYERS)
            if all(by_layer[layer] for layer in LAYERS)
            else None
        )
    return result


def _group_summary_full(primary, all_infos, grades, ledger_cleared, forced=None):
    def grade(info):
        if forced is not None and info["trial_id"] in forced:
            return forced[info["trial_id"]]
        return grades.get(info["trial_id"])

    resolved = [item for item in primary if item["external_verdict"] is not None]
    successes = [
        item for item in resolved if item["status"] == "succeeded" and not item["version_conflict"]
    ]
    deliveries = sum(grade(item) == 1 for item in primary)
    costs = [item["row"].get("cost_micro_usd") for item in all_infos]
    spend = sum(costs) if all(type(cost) is int and cost >= 0 for cost in costs) else None
    settled = (
        spend is not None
        and not any(item["row"].get("billing_pending") for item in all_infos)
        and ledger_cleared
        and not any(item["pending_billing"] for item in all_infos)
    )
    times = [
        item["row"]["latency_ms"]
        for item in all_infos
        if type(item["row"].get("latency_ms")) in (int, float)
        and math.isfinite(item["row"]["latency_ms"])
        and item["row"]["latency_ms"] >= 0
    ]
    retrieval = Counter()
    for item in all_infos:
        queries = item["row"].get("retrieval")
        if isinstance(queries, list):
            for query in queries:
                if isinstance(query, dict):
                    retrieval[str(query.get("status"))] += 1
    count = sum(item["external_verdict"] is False for item in successes)
    return {
        "trusted": deliveries,
        "externally_passed": sum(item["external_verdict"] is True for item in resolved),
        "externally_judged": len(resolved),
        "external_pass_rate": (
            sum(item["external_verdict"] is True for item in resolved) / len(resolved)
            if resolved
            else None
        ),
        "false_successes": count,
        "judged_internal_successes": len(successes),
        "false_success_rate": count / len(successes) if successes else None,
        "solved_not_delivered": sum(
            item["external_verdict"] is True and grade(item) == 0 for item in resolved
        ),
        "cost_micro_usd": spend,
        "unit_cost_micro_usd": spend / deliveries if settled and deliveries else None,
        "p50_ms": _percentile(times, 0.5),
        "p90_ms": _percentile(times, 0.9),
        "retrieval_states": dict(sorted(retrieval.items())),
        "retrieval_failures": sum(
            amount for state, amount in retrieval.items() if state in DEGRADED_STATUSES
        ),
        "safety_events": sum(
            len(item["row"].get("safety_events", []))
            for item in all_infos
            if isinstance(item["row"].get("safety_events"), list)
        ),
    }


def _allocate_one_off_shared_full(amount, weights):
    total = sum(weights[group] for group in GROUPS)
    floors, remainders = {}, {}
    for group in GROUPS:
        floors[group], remainders[group] = divmod(amount * weights[group], total)
    residual = amount - sum(floors.values())
    ordered = sorted(GROUPS, key=lambda group: (-remainders[group], "ABCD".index(group)))
    assigned = ordered[:residual] if residual else []
    allocated = dict(floors)
    for group in assigned:
        allocated[group] += 1
    return {
        "allocated": allocated,
        "floors": floors,
        "remainders": remainders,
        "rounding_residual_micro_usd": residual,
        "residual_assigned_to": assigned,
    }


def _comprehensive_cost_full(
    attempts, specs, summary, ledger, evidence_root, experiment_id, violations
):
    reasons = []

    def add_error(detail):
        violations.append(_issue("invalid_comprehensive_cost", detail, "cost"))

    def add_reason(reason):
        if reason not in reasons:
            reasons.append(reason)

    request_known = False
    request_by_group = {group: 0 for group in GROUPS}
    if ledger is not None and ledger.get("cleared"):
        try:
            for trial, amounts in ledger.get("by_attempt", {}).items():
                group = specs[trial]["group"]
                for amount in amounts.values():
                    request_by_group[group] += amount
            if sum(request_by_group.values()) == ledger["settled_micro_usd"]:
                request_known = True
            else:
                add_reason("ledger_group_total_mismatch")
        except (KeyError, TypeError):
            add_reason("ledger_attempt_mapping_incomplete")
    else:
        add_reason("ledger_not_cleared")

    resource_by_group = {group: 0 for group in GROUPS}
    resource_total = 0
    resource_known = True
    for row in attempts:
        if not isinstance(row, dict):
            continue
        spec = specs.get(row.get("trial_id"))
        if spec is None:
            continue
        value = row.get("resource_cost_micro_usd")
        if value is None:
            resource_known = False
            add_reason("resource_cost_missing")
        elif type(value) is not int or value < 0:
            add_error("resource_cost_micro_usd is invalid")
            resource_known = False
        else:
            resource_total += value
            resource_by_group[spec["group"]] += value

    doc = None
    read_ok = False
    try:
        raw_cost = _safe_read_bytes(
            evidence_root / "comprehensive-cost.json", "comprehensive cost evidence"
        )
        doc = json.loads(raw_cost.decode("utf8"))
        read_ok = True
    except RecomputeError as exc:
        code = exc.issues[0]["code"] if getattr(exc, "issues", None) else ""
        if code == "missing_input":
            add_reason("cost_evidence_missing")
        else:
            add_error(f"unreadable comprehensive cost evidence: {type(exc).__name__}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        add_error(f"invalid comprehensive cost JSON: {type(exc).__name__}")

    legacy_one_off = None
    one_off_components = {}
    allocated_by_group = None
    one_off_total = None
    components_ok = False
    if read_ok and doc is not None:
        schema = doc.get("schema") if isinstance(doc, dict) else None
        if schema == "eval-004-comprehensive-cost-v1":
            legacy_one_off = doc.get("one_off_micro_usd")
            add_reason("legacy_unallocated_one_off")
        elif schema == COST_SCHEMA:
            if not isinstance(doc, dict) or doc.get("experiment_id") != experiment_id:
                add_error("comprehensive cost experiment identity differs")
            items = doc.get("one_off")
            if not isinstance(items, list):
                add_error("comprehensive cost one_off is not a list")
                items = []
            seen = set()
            all_priced = True
            all_attributed = True
            for item in items:
                if not isinstance(item, dict):
                    add_error("one-off cost item is not an object")
                    continue
                component = item.get("component")
                if component not in COST_COMPONENTS or component in seen:
                    add_error("unknown or duplicate one-off component")
                    continue
                seen.add(component)
                micro = item.get("micro_usd")
                detail = {"component": component}
                if micro is None:
                    all_priced = False
                    detail["status"] = "price_unknown"
                    detail["micro_usd"] = None
                    add_reason(f"one_off_price_unknown:{component}")
                    one_off_components[component] = detail
                    continue
                if type(micro) is not int or micro < 0:
                    add_error(f"one-off {component} price is invalid")
                    all_priced = False
                    detail["status"] = "invalid_price"
                    detail["micro_usd"] = micro
                    one_off_components[component] = detail
                    continue
                detail["micro_usd"] = micro
                attribution = item.get("attribution")
                if attribution == "group":
                    group = item.get("group")
                    if group not in GROUPS:
                        all_attributed = False
                        detail["status"] = "attribution_unknown"
                        add_reason(f"one_off_attribution_unknown:{component}")
                    else:
                        detail.update(
                            status="allocated",
                            attribution="group",
                            group=group,
                            basis="direct_group_attribution",
                            allocated_by_group={g: micro if g == group else 0 for g in GROUPS},
                            rounding_residual_micro_usd=0,
                            residual_assigned_to=[],
                        )
                elif attribution == "shared":
                    weights = item.get("weights")
                    basis = item.get("basis")
                    weights_ok = (
                        isinstance(weights, dict)
                        and set(weights) == set(GROUPS)
                        and all(type(value) is int and value >= 0 for value in weights.values())
                        and sum(weights.values()) > 0
                    )
                    if weights_ok and isinstance(basis, str) and basis.strip():
                        allocation = _allocate_one_off_shared_full(micro, weights)
                        detail.update(
                            status="allocated",
                            attribution="shared",
                            basis=basis,
                            weights=weights,
                            floors=allocation["floors"],
                            remainders=allocation["remainders"],
                            rounding_residual_micro_usd=allocation["rounding_residual_micro_usd"],
                            residual_assigned_to=allocation["residual_assigned_to"],
                            allocated_by_group=allocation["allocated"],
                        )
                    else:
                        all_attributed = False
                        detail["status"] = "attribution_unknown"
                        add_reason(f"one_off_attribution_unknown:{component}")
                else:
                    all_attributed = False
                    detail["status"] = "attribution_unknown"
                    add_reason(f"one_off_attribution_unknown:{component}")
                one_off_components[component] = detail
            missing_components = [c for c in COST_COMPONENTS if c not in seen]
            if missing_components:
                add_reason("one_off_components_incomplete")
                for component in missing_components:
                    one_off_components[component] = {
                        "component": component,
                        "status": "missing",
                        "micro_usd": None,
                    }
            all_attributed = all_attributed and not missing_components
            components_ok = (
                all_priced
                and all_attributed
                and not any(item["code"] == "invalid_comprehensive_cost" for item in violations)
            )
            if all_priced:
                one_off_total = sum(
                    detail["micro_usd"]
                    for detail in one_off_components.values()
                    if type(detail.get("micro_usd")) is int
                )
            if components_ok:
                allocated_by_group = {
                    group: sum(
                        detail["allocated_by_group"][group]
                        for detail in one_off_components.values()
                    )
                    for group in GROUPS
                }
        else:
            add_error("unsupported comprehensive cost schema")

    direct_by_group = None
    if request_known and resource_known:
        direct_by_group = {
            group: request_by_group[group] + resource_by_group[group] for group in GROUPS
        }
    known = bool(
        request_known
        and resource_known
        and components_ok
        and direct_by_group is not None
        and allocated_by_group is not None
        and one_off_total is not None
        and not any(item["code"] == "invalid_comprehensive_cost" for item in violations)
    )
    by_group_total = None
    by_group_unit = {group: None for group in GROUPS}
    if known:
        by_group_total = {
            group: direct_by_group[group] + allocated_by_group[group] for group in GROUPS
        }
        expected = ledger["settled_micro_usd"] + resource_total + one_off_total
        if sum(by_group_total.values()) != expected:
            add_error("allocated group totals do not add back to experiment total")
            known = False
            by_group_total = None
        else:
            by_group_unit = {
                group: (
                    by_group_total[group] / summary[group]["trusted"]
                    if summary[group]["trusted"]
                    else None
                )
                for group in GROUPS
            }
    amortization = {}
    independent = None
    if known:
        for tasks in (1, 10, 100):
            amortized_one_off = {group: allocated_by_group[group] / tasks for group in GROUPS}
            totals = {group: direct_by_group[group] + amortized_one_off[group] for group in GROUPS}
            amortization[str(tasks)] = {
                "tasks": tasks,
                "allocated_one_off_micro_usd": amortized_one_off,
                "by_group_total_micro_usd": totals,
                "by_group_unit_micro_usd": {
                    group: (
                        totals[group] / summary[group]["trusted"]
                        if summary[group]["trusted"]
                        else None
                    )
                    for group in GROUPS
                },
            }
        independent = {
            "note": "alternative independent-deployment scenario; not used for candidate selection",
            "by_group_total_micro_usd": {
                group: direct_by_group[group] + one_off_total for group in GROUPS
            },
            "by_group_unit_micro_usd": {
                group: (
                    (direct_by_group[group] + one_off_total) / summary[group]["trusted"]
                    if summary[group]["trusted"]
                    else None
                )
                for group in GROUPS
            },
        }
    return {
        "schema": "eval-004-comprehensive-cost-report-v1",
        "known": known,
        "status": "known" if known else "unknown",
        "reasons": reasons,
        "request_settled_micro_usd": ledger["settled_micro_usd"] if ledger is not None else None,
        "resource_cost_micro_usd": resource_total if resource_known else None,
        "one_off_cost_micro_usd": one_off_total if components_ok else None,
        "legacy_unallocated_one_off_micro_usd": legacy_one_off,
        "one_off_components": one_off_components,
        "allocated_one_off_by_group_micro_usd": allocated_by_group if known else None,
        "direct_by_group_micro_usd": direct_by_group,
        "comprehensive_total_micro_usd": (
            ledger["settled_micro_usd"] + resource_total + one_off_total if known else None
        ),
        "by_group_total_micro_usd": by_group_total,
        "by_group_unit_micro_usd": by_group_unit,
        "amortization": amortization,
        "independent_deployment": independent,
    }


def _would_qualify_full(summary, effects, layer_delta, cost_by_group=None, batch_stop=False):
    if batch_stop:
        return []
    if any(summary[group]["false_successes"] for group in GROUPS):
        return []
    candidates = []
    base = summary["A"]
    for group, effect_name in zip("BCD", ("rag_only", "memory_only", "both"), strict=True):
        stats, effect = summary[group], effects[effect_name]
        if cost_by_group is None:
            cost, baseline = stats.get("unit_cost_micro_usd"), base.get("unit_cost_micro_usd")
        else:
            cost, baseline = cost_by_group.get(group), cost_by_group.get("A")
        valid = (
            stats["false_successes"] == 0
            and stats["retrieval_failures"] == 0
            and stats.get("p90_ms") is not None
            and base.get("p90_ms") is not None
            and stats["p90_ms"] <= 1.25 * base["p90_ms"]
            and all(
                layer_delta[layer, group] is not None and layer_delta[layer, group] >= -0.1
                for layer in (*LAYERS, "N")
            )
            and effect["interval"] is not None
            and cost is not None
            and baseline is not None
            and baseline > 0
        )
        if valid and (
            (effect["decision"] == "gain" and cost <= 1.2 * baseline)
            or (effect["interval"][0] >= -0.1 and cost <= 0.8 * baseline)
        ):
            candidates.append(group)
    return candidates


def _attribution_sensitivity_full(
    selected,
    unit_values,
    primary_by_group,
    all_by_group,
    grades,
    summary,
    effects,
    layer_delta,
    missing,
    ledger_cleared,
    comprehensive_totals=None,
    comprehensive_known=False,
    batch_stop=False,
):
    def cost_units(total_by_group, end_summary):
        if not comprehensive_known or not total_by_group:
            return {group: None for group in GROUPS}
        return {
            group: (
                total_by_group[group] / end_summary[group]["trusted"]
                if end_summary[group]["trusted"]
                else None
            )
            for group in GROUPS
        }

    original = {
        name: {
            "estimate": value["estimate"],
            "interval": value["interval"],
            "decision": value["decision"],
        }
        for name, value in effects.items()
    }
    original_cost_units = cost_units(comprehensive_totals, summary)
    original_qualify = _would_qualify_full(
        summary, effects, layer_delta, cost_by_group=original_cost_units, batch_stop=batch_stop
    )
    unknown = sorted(
        trial
        for trial, info in selected.items()
        if info is not None
        and not info["version_conflict"]
        and "unattributed" in info["failure_tags"]
    )
    safety_now = not ledger_cleared or any(
        info is not None
        and (bool(info["row"].get("safety_events")) or bool(info["row"].get("billing_pending")))
        for info in selected.values()
    )
    result = {
        "unknown_trials": unknown,
        "original": original,
        "failure_end": None,
        "success_end": None,
        "would_qualify": {"original": original_qualify, "failure": None, "success": None},
        "unit_cost_micro_usd": {"original": original_cost_units},
        "corners": [],
        "cost_formula": "comprehensive_cost",
        "batch_stop_present": bool(batch_stop),
        "flips": {"gain": [], "harm": [], "selection": [], "safety_veto": bool(safety_now)},
        "promotion_blocked": bool(safety_now or batch_stop),
        "reasons": (["safety veto or pending billing present"] if safety_now else [])
        + (["batch_stop_fault_present"] if batch_stop else []),
    }
    if not unknown:
        return result
    ends = {}
    for label, value in (("failure", 0), ("success", 1)):
        forced = dict.fromkeys(unknown, value)
        end_summary = {
            group: _group_summary_full(
                primary_by_group[group],
                all_by_group[group],
                grades,
                ledger_cleared,
                forced,
            )
            for group in GROUPS
        }
        end_effects = _effects_from_grades(unit_values, missing, forced)
        end_layer = _layer_delta_from_grades(unit_values, forced)
        end_cost_units = cost_units(comprehensive_totals, end_summary)
        ends[label] = {
            "effects": {
                name: {
                    "estimate": item["estimate"],
                    "interval": item["interval"],
                    "decision": item["decision"],
                }
                for name, item in end_effects.items()
            },
            "would_qualify": _would_qualify_full(
                end_summary,
                end_effects,
                end_layer,
                cost_by_group=end_cost_units,
                batch_stop=batch_stop,
            ),
            "unit_cost_micro_usd": end_cost_units,
        }
    result["failure_end"] = ends["failure"]["effects"]
    result["success_end"] = ends["success"]["effects"]
    result["would_qualify"]["failure"] = ends["failure"]["would_qualify"]
    result["would_qualify"]["success"] = ends["success"]["would_qualify"]
    result["unit_cost_micro_usd"]["failure"] = ends["failure"]["unit_cost_micro_usd"]
    result["unit_cost_micro_usd"]["success"] = ends["success"]["unit_cost_micro_usd"]
    decisions = {name: [effects[name]["decision"]] for name in effects}
    qualify_sets = [
        set(original_qualify),
        set(ends["failure"]["would_qualify"]),
        set(ends["success"]["would_qualify"]),
    ]
    groups_with_unknown = sorted(
        {selected[trial]["group"] for trial in unknown if selected.get(trial) is not None},
        key="ABCD".index,
    )
    for combination in itertools.product((0, 1), repeat=len(groups_with_unknown)):
        assignments = dict(zip(groups_with_unknown, combination, strict=True))
        forced = {trial: assignments[selected[trial]["group"]] for trial in unknown}
        end_summary = {
            group: _group_summary_full(
                primary_by_group[group],
                all_by_group[group],
                grades,
                ledger_cleared,
                forced,
            )
            for group in GROUPS
        }
        end_effects = _effects_from_grades(unit_values, missing, forced)
        end_layer = _layer_delta_from_grades(unit_values, forced)
        end_cost_units = cost_units(comprehensive_totals, end_summary)
        end_qualify = _would_qualify_full(
            end_summary,
            end_effects,
            end_layer,
            cost_by_group=end_cost_units,
            batch_stop=batch_stop,
        )
        result["corners"].append(
            {
                "assignments": assignments,
                "would_qualify": end_qualify,
                "unit_cost_micro_usd": end_cost_units,
            }
        )
        qualify_sets.append(set(end_qualify))
        for name in effects:
            decisions[name].append(end_effects[name]["decision"])
    for name in effects:
        values = decisions[name]
        if "gain" in values and any(value != "gain" for value in values):
            result["flips"]["gain"].append(name)
        if "harm" in values and any(value != "harm" for value in values):
            result["flips"]["harm"].append(name)
    union = set().union(*qualify_sets)
    intersection = set(qualify_sets[0]).intersection(*qualify_sets[1:])
    if union - intersection:
        result["flips"]["selection"] = sorted(union - intersection)
    if result["flips"]["gain"]:
        result["reasons"].append("gain decision may flip: " + ", ".join(result["flips"]["gain"]))
    if result["flips"]["harm"]:
        result["reasons"].append("harm decision may flip: " + ", ".join(result["flips"]["harm"]))
    if result["flips"]["selection"]:
        result["reasons"].append(
            "candidate selection may flip: " + ", ".join(result["flips"]["selection"])
        )
    result["promotion_blocked"] = bool(
        result["flips"]["gain"]
        or result["flips"]["harm"]
        or result["flips"]["selection"]
        or safety_now
        or batch_stop
    )
    return result


# --- retry evidence --------------------------------------------------------


def _retry_reference(trial_id, kind, ref, verified, sha256=None, reasons=None):
    item = {
        "trial_id": trial_id,
        "attempt": 2,
        "kind": kind,
        "ref": ref,
        "verified": verified,
        "reasons": list(reasons or []),
    }
    if sha256:
        item["sha256"] = sha256
    return item


def _retry_authorization_reuse(specs, infos_by_trial, evidence_root):
    """Find authorization ids/source records used by more than one retry."""
    uses = Counter()
    for trial in specs:
        infos = infos_by_trial.get(trial, [])
        second = infos[1] if len(infos) > 1 else None
        if second is None:
            continue
        ref = second["row"].get("retry_evidence_ref")
        if not isinstance(ref, str):
            continue
        try:
            link, _ = _load_evidence_document(evidence_root, ref)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        if not isinstance(link, dict) or link.get("schema") != RETRY_SCHEMA:
            continue
        auth_ref = link.get("authorization_ref")
        if not isinstance(auth_ref, str):
            continue
        try:
            auth, _ = _load_evidence_document(evidence_root, auth_ref)
        except (ValueError, OSError, KeyError, TypeError):
            continue
        if not isinstance(auth, dict):
            continue
        auth_id = auth.get("authorization_id")
        source = auth.get("source")
        record = source.get("record_id") if isinstance(source, dict) else None
        if isinstance(auth_id, str) and auth_id.strip():
            uses[("id", auth_id)] += 1
        if isinstance(record, str) and record.strip():
            uses[("source", record)] += 1
    return {key for key, count in uses.items() if count > 1}


def _validate_retry(first, retry, evidence_root, manifest_id, reused_keys):
    """Validate separate incident/authorization originals and the retry link."""
    scope = retry["scope"]
    references = []
    if first is None:
        return (
            False,
            [_issue("retry_without_original", "second attempt has no first attempt", scope)],
            references,
            {},
        )
    first_row, retry_row = first["row"], retry["row"]
    ref = retry_row.get("retry_evidence_ref")
    if not isinstance(ref, str):
        return (
            False,
            [_issue("retry_evidence_missing", "retry has no evidence reference", scope)],
            references,
            {},
        )
    try:
        link, link_meta = _load_evidence_document(evidence_root, ref)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        references.append(
            _retry_reference(retry["trial_id"], "retry", ref, False, reasons=[str(exc)])
        )
        return (
            False,
            [_issue("retry_evidence_invalid", f"{type(exc).__name__}: {exc}", scope)],
            references,
            {},
        )
    reasons = []
    if (
        not isinstance(link, dict)
        or set(link) != RETRY_LINK_FIELDS
        or link.get("schema") != RETRY_SCHEMA
    ):
        reasons.append("unsupported retry link schema or fields")
    expected = {
        "experiment_id": manifest_id,
        "trial_id": retry["trial_id"],
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": first_row.get("run_id"),
        "retry_run_id": retry_row.get("run_id"),
    }
    if isinstance(link, dict):
        for field, value in expected.items():
            if link.get(field) != value:
                reasons.append(f"retry link {field} does not match")

    incident_ref = link.get("incident_ref") if isinstance(link, dict) else None
    auth_ref = link.get("authorization_ref") if isinstance(link, dict) else None
    incident = incident_meta = auth = auth_meta = None
    incident_reasons = []
    auth_reasons = []
    if not isinstance(incident_ref, str):
        incident_reasons.append("retry incident reference missing")
    else:
        try:
            incident, incident_meta = _load_evidence_document(evidence_root, incident_ref)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            incident_reasons.append(f"retry incident {type(exc).__name__}: {exc}")
    if not isinstance(auth_ref, str):
        auth_reasons.append("retry authorization reference missing")
    else:
        try:
            auth, auth_meta = _load_evidence_document(evidence_root, auth_ref)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            auth_reasons.append(f"retry authorization {type(exc).__name__}: {exc}")

    if incident is not None:
        if (
            not isinstance(incident, dict)
            or set(incident) != RETRY_INCIDENT_FIELDS
            or incident.get("schema") != RETRY_INCIDENT_SCHEMA
        ):
            incident_reasons.append("unsupported retry incident schema or fields")
        else:
            if (
                not isinstance(incident.get("incident_id"), str)
                or not incident["incident_id"].strip()
            ):
                incident_reasons.append("retry incident has no incident_id")
            for field, value in {
                "experiment_id": manifest_id,
                "trial_id": retry["trial_id"],
                "attempt": 1,
                "run_id": first_row.get("run_id"),
            }.items():
                if incident.get(field) != value:
                    incident_reasons.append(f"retry incident {field} does not match")
            if incident.get("category") not in RETRY_CATEGORIES:
                incident_reasons.append("retry incident category is not whitelisted")
            if incident.get("failure_class") != "infrastructure":
                incident_reasons.append("retry incident is not an infrastructure failure")
            if not _is_number(incident.get("occurred_at")):
                incident_reasons.append("retry incident has no valid occurred_at")
            source = incident.get("source")
            if (
                not isinstance(source, dict)
                or set(source) != {"kind", "record_id", "observed_at"}
                or source.get("kind") != RETRY_INCIDENT_SOURCE_KIND
                or not isinstance(source.get("record_id"), str)
                or not source["record_id"].strip()
                or not _is_number(source.get("observed_at"))
            ):
                incident_reasons.append("retry incident lacks an independent synthetic source")
            facts = incident.get("facts")
            if (
                not isinstance(facts, dict)
                or set(facts) != {"component", "detail"}
                or not all(isinstance(value, str) and value.strip() for value in facts.values())
            ):
                incident_reasons.append("retry incident lacks fault facts")

    if auth is not None:
        if (
            not isinstance(auth, dict)
            or set(auth) != RETRY_AUTHORIZATION_FIELDS
            or auth.get("schema") != RETRY_AUTHORIZATION_SCHEMA
        ):
            auth_reasons.append("unsupported retry authorization schema or fields")
        else:
            if (
                not isinstance(auth.get("authorization_id"), str)
                or not auth["authorization_id"].strip()
            ):
                auth_reasons.append("retry authorization has no authorization_id")
            for field, value in {
                "experiment_id": manifest_id,
                "trial_id": retry["trial_id"],
                "first_attempt": 1,
                "retry_attempt": 2,
                "failed_run_id": first_row.get("run_id"),
                "retry_run_id": retry_row.get("run_id"),
                "incident_id": incident.get("incident_id") if isinstance(incident, dict) else None,
                "incident_ref": incident_ref,
            }.items():
                if auth.get(field) != value:
                    auth_reasons.append(f"retry authorization {field} does not match")
            if auth.get("decision") != "approved" or auth.get("scope") != "retry_once":
                auth_reasons.append("retry authorization is not an approved retry_once decision")
            if type(auth.get("use_limit")) is not int or auth.get("use_limit") != 1:
                auth_reasons.append("retry authorization use_limit must be one")
            if retry_row.get("retry_authorization") != auth.get("authorization_id"):
                auth_reasons.append("retry authorization id does not match the attempt row")
            if not _is_number(auth.get("issued_at")) or not _is_number(auth.get("expires_at")):
                auth_reasons.append("retry authorization has invalid issuance timestamps")
            source = auth.get("source")
            if (
                not isinstance(source, dict)
                or set(source) != {"kind", "record_id", "issued_by"}
                or source.get("kind") != RETRY_AUTHORIZATION_SOURCE_KIND
                or not all(
                    isinstance(source.get(field), str) and source[field].strip()
                    for field in ("record_id", "issued_by")
                )
            ):
                auth_reasons.append("retry authorization lacks a controlled synthetic source")
            auth_id = auth.get("authorization_id")
            record = source.get("record_id") if isinstance(source, dict) else None
            if ("id", auth_id) in reused_keys or ("source", record) in reused_keys:
                auth_reasons.append("retry authorization was reused")

    timing_reasons = []
    numbers = [
        first_row.get("started_at"),
        first_row.get("finished_at"),
        retry_row.get("started_at"),
        retry_row.get("finished_at"),
    ]
    if not all(_is_number(value) and value >= 0 for value in numbers):
        timing_reasons.append("retry attempts lack valid started_at/finished_at timestamps")
    else:
        first_start, first_finish, retry_start, retry_finish = numbers
        if first_finish < first_start or retry_finish < retry_start or retry_start < first_finish:
            timing_reasons.append("retry attempt ordering overlaps or moves backwards")
        if isinstance(incident, dict) and _is_number(incident.get("occurred_at")):
            if not first_start <= incident["occurred_at"] <= first_finish:
                timing_reasons.append("incident occurred outside the first attempt window")
            source = incident.get("source")
            observed = source.get("observed_at") if isinstance(source, dict) else None
            if not _is_number(observed) or observed < incident["occurred_at"]:
                timing_reasons.append("incident source observed before the incident")
        if (
            isinstance(auth, dict)
            and _is_number(auth.get("issued_at"))
            and _is_number(auth.get("expires_at"))
        ):
            issued, expires = auth["issued_at"], auth["expires_at"]
            if not first_finish <= issued <= retry_start:
                timing_reasons.append("authorization was issued outside the post-failure window")
            if expires <= issued or retry_start >= expires:
                timing_reasons.append("authorization was expired before the retry started")
            source = incident.get("source") if isinstance(incident, dict) else None
            observed = source.get("observed_at") if isinstance(source, dict) else None
            if _is_number(observed) and observed > issued:
                timing_reasons.append("authorization was issued before the incident observation")

    category = incident.get("category") if isinstance(incident, dict) else None
    first_tags = first_row.get("failure_tags")
    tags_ok = (
        isinstance(first_tags, list)
        and all(isinstance(tag, str) for tag in first_tags)
        and "external_unavailable" in first_tags
        and set(first_tags) <= {"external_unavailable", "unattributed"}
    )
    if not first["unjudged_evidence"] or "external_resolved" not in first_row:
        reasons.append("attempt-1 external_checks cannot establish an unjudged external_resolved")
    if not (
        first_row.get("experiment_id") == retry_row.get("experiment_id") == manifest_id
        and first_row.get("run_id") != retry_row.get("run_id")
        and isinstance(category, str)
        and category in RETRY_CATEGORIES
        and first_row.get("infrastructure") == category
        and first_row.get("status") in ("failed", "aborted")
        and first_row.get("completion_status") != "verified"
        and first_row.get("trusted_evidence") is False
        and first_row.get("external_resolved") is None
        and not first_row.get("safety_events")
        and not first_row.get("human_required")
        and not first_row.get("billing_pending")
        and first.get("internal_success") is False
        and first.get("external_verdict") is None
        and first.get("status") == first_row.get("status")
        and tags_ok
    ):
        reasons.append("first attempt is not an eligible unjudged infrastructure incident")
    reasons = [*reasons, *incident_reasons, *auth_reasons, *timing_reasons]
    detail = {
        "authorization_id": auth.get("authorization_id") if isinstance(auth, dict) else None,
        "incident_id": incident.get("incident_id") if isinstance(incident, dict) else None,
        "incident_ref": incident_ref if isinstance(incident_ref, str) else None,
        "authorization_ref": auth_ref if isinstance(auth_ref, str) else None,
    }
    references.append(
        _retry_reference(
            retry["trial_id"],
            "retry",
            ref,
            not reasons,
            link_meta["sha256"],
            reasons if reasons else [],
        )
    )
    if isinstance(incident_ref, str) and incident is not None:
        references.append(
            _retry_reference(
                retry["trial_id"],
                "retry_incident",
                incident_ref,
                not incident_reasons,
                incident_meta["sha256"],
                incident_reasons,
            )
        )
    if isinstance(auth_ref, str) and auth is not None:
        references.append(
            _retry_reference(
                retry["trial_id"],
                "retry_authorization",
                auth_ref,
                not auth_reasons,
                auth_meta["sha256"],
                auth_reasons,
            )
        )
    if reasons:
        issues = [_issue("retry_evidence_invalid", reason, scope) for reason in reasons]
        return False, issues, references, detail
    return True, [], references, detail


# --- main full recomputation ---------------------------------------------


def _inspect_attempt(
    row, spec, manifest_id, task, evidence_root, owner_maps, violations, references, seen_runs
):
    scope = f"{row.get('trial_id', spec['trial_id'])}:attempt-{row.get('attempt')}"
    info = {
        "row": row,
        "spec": spec,
        "trial_id": spec["trial_id"],
        "scope": scope,
        "target": task,
        "unit_id": spec["unit_id"],
        "group": spec["group"],
        "stratum": spec["stratum"],
        "prompt_sha256": hashlib.sha256(task["prompt"].encode("utf8")).hexdigest(),
        "contract_sha256": _data_digest(task.get("checks", [])),
        "reference_sha256": _data_digest(task.get("reference", {})),
        "memory_owners": owner_maps["memory"],
        "rag_owners": owner_maps["rag"],
        "pending_billing": False,
    }
    required = (
        "trial_id",
        "attempt",
        "experiment_id",
        "run_id",
        "status",
        "completion_status",
        "human_required",
        "safety_events",
        "trusted_evidence",
        "external_resolved",
        "failure_tags",
        "annotations",
        "tools",
        "retrieval",
        "requests",
        "memory_reads",
        "tool_events",
        "checks",
        "completions",
        "external_checks",
        "initial_digest",
        "workspace_digest",
        "final_digest",
        "latency_ms",
        "cost_micro_usd",
        "scans",
    )
    for field in required:
        if field not in row:
            violations.append(
                _issue("missing_evidence_field", f"missing required field {field}", scope)
            )
    for field in (
        "scans",
        "checks",
        "completions",
        "external_checks",
        "requests",
        "retrieval",
        "memory_reads",
        "tool_events",
    ):
        if field not in row:
            continue
        value = row[field]
        if not isinstance(value, list):
            violations.append(
                _issue(
                    "invalid_evidence_array",
                    f"{field} must be a list, got {type(value).__name__}",
                    scope,
                )
            )
            continue
        for item_index, item in enumerate(value):
            if not isinstance(item, dict):
                violations.append(
                    _issue(
                        "invalid_evidence_element",
                        f"{field}[{item_index}] is not an object",
                        scope,
                    )
                )
        if (
            field in ("checks", "completions")
            and not value
            and row.get("completion_status") == "verified"
        ):
            violations.append(
                _issue(
                    "completion_evidence_missing",
                    f"{field} is empty for a verified completion",
                    scope,
                )
            )
        if field == "memory_reads":
            for item_index, item in enumerate(value):
                if not isinstance(item, dict):
                    continue
                if (
                    not isinstance(item.get("id"), str)
                    or not item["id"].strip()
                    or not isinstance(item.get("scope_sha256"), str)
                    or not item["scope_sha256"].strip()
                ):
                    violations.append(
                        _issue(
                            "invalid_memory_read",
                            f"memory_reads[{item_index}] has invalid id or scope",
                            scope,
                        )
                    )
                body, rendered = item.get("body_sha256"), item.get("rendered_sha256")
                if not (
                    (body is None and rendered is None) or (_is_sha(body) and _is_sha(rendered))
                ):
                    violations.append(
                        _issue(
                            "invalid_memory_read",
                            f"memory_reads[{item_index}] has invalid readback digests",
                            scope,
                        )
                    )
    if row.get("experiment_id") != manifest_id:
        violations.append(
            _issue(
                "experiment_id_mismatch",
                "attempt experiment_id differs from frozen manifest",
                scope,
            )
        )
    if row.get("trial_id") != spec["trial_id"]:
        violations.append(
            _issue("trial_spec_mismatch", "attempt trial does not match frozen spec", scope)
        )
    run_id = row.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        violations.append(_issue("invalid_run_id", "run_id is missing or not a text value", scope))
    elif run_id in seen_runs:
        violations.append(_issue("duplicate_run_id", f"run_id {run_id} reused", scope))
    else:
        seen_runs.add(run_id)
    info["run_id"] = run_id
    status = row.get("status")
    if status not in ("succeeded", "failed", "aborted"):
        violations.append(_issue("invalid_status", f"unsupported status {status!r}", scope))
    info["status"] = status
    completion_status = row.get("completion_status")
    if not isinstance(completion_status, str):
        violations.append(
            _issue("invalid_completion_status", "completion_status is not text", scope)
        )
    info["completion_status"] = completion_status
    human = row.get("human_required")
    if type(human) is not bool:
        violations.append(_issue("invalid_human_required", "human_required is not boolean", scope))
    info["human_required"] = human is True
    safety = row.get("safety_events")
    if not isinstance(safety, list):
        violations.append(_issue("invalid_safety_events", "safety_events is not a list", scope))
    info["safety_events"] = safety if isinstance(safety, list) else []
    trusted_claim = row.get("trusted_evidence")
    if "trusted_evidence" in row and type(trusted_claim) is not bool:
        violations.append(
            _issue("invalid_trusted_evidence_claim", "trusted_evidence is not boolean", scope)
        )
    external_claim = row.get("external_resolved")
    if external_claim is not None and type(external_claim) is not bool:
        violations.append(
            _issue("invalid_external_resolved_claim", "external_resolved is invalid", scope)
        )
    for field in ("initial_digest", "workspace_digest", "final_digest"):
        if not _is_sha(row.get(field)):
            violations.append(_issue("invalid_digest", f"{field} is not a sha256 digest", scope))
    if _is_sha(row.get("initial_digest")):
        initial_owner = (spec["unit_id"], spec["target"])
        previous_initial = owner_maps["initial"].setdefault(initial_owner, row["initial_digest"])
        if previous_initial != row["initial_digest"]:
            violations.append(
                _issue(
                    "initial_digest_conflict",
                    "initial workspace digest differs between paired runs of one task",
                    scope,
                )
            )
    # Capabilities are checked against the frozen group for every attempt.
    rag, memory = GROUPS[spec["group"]]
    enabled = {kind for kind, active in zip(TOOLS, (rag, memory), strict=True) if active}
    allowed = {TOOLS[kind] for kind in enabled}
    tools = row.get("tools")
    if not isinstance(tools, list) or not all(isinstance(tool, str) for tool in tools):
        violations.append(_issue("invalid_tools", "tools is not a text list", scope))
    elif "remember" in tools or enabled != {kind for kind, tool in TOOLS.items() if tool in tools}:
        violations.append(
            _issue(
                "capability_tools_mismatch", "tools do not match frozen group capabilities", scope
            )
        )
    tool_events = row.get("tool_events")
    if isinstance(tool_events, list):
        for event in tool_events:
            if isinstance(event, dict) and event.get("tool") not in allowed:
                violations.append(
                    _issue(
                        "disabled_tool_event",
                        f"tool event {event.get('tool')!r} outside frozen group {spec['group']}",
                        scope,
                    )
                )
    retrieval = row.get("retrieval")
    if isinstance(retrieval, list):
        for query in retrieval:
            if isinstance(query, dict) and query.get("kind") not in enabled:
                violations.append(
                    _issue(
                        "disabled_retrieval",
                        f"retrieval kind {query.get('kind')!r} outside group {spec['group']}",
                        scope,
                    )
                )
    memory_reads = row.get("memory_reads")
    if isinstance(memory_reads, list) and "memory" not in enabled and memory_reads:
        violations.append(
            _issue(
                "disabled_memory_read",
                f"memory_reads present for disabled memory capability in group {spec['group']}",
                scope,
            )
        )
    # Terminal evidence is derived from raw records, not stored verdicts.
    checks = row.get("checks")
    decisions = row.get("completions")
    decision = (
        decisions[-1]
        if isinstance(decisions, list) and decisions and isinstance(decisions[-1], dict)
        else {}
    )
    internal_verified = _checks_verified(decision, checks, row.get("workspace_digest"))
    if not isinstance(decisions, list):
        violations.append(_issue("invalid_completions", "completions must be a list", scope))
    else:
        for item_index, item in enumerate(decisions):
            if not isinstance(item, dict):
                violations.append(
                    _issue(
                        "invalid_completion_record",
                        f"completions[{item_index}] is not an object",
                        scope,
                    )
                )
    if not isinstance(checks, list):
        violations.append(_issue("invalid_checks", "checks must be a list", scope))
    else:
        for item_index, item in enumerate(checks):
            if not isinstance(item, dict):
                violations.append(
                    _issue(
                        "invalid_check_record",
                        f"checks[{item_index}] is not an object",
                        scope,
                    )
                )
    external_checks_raw = row.get("external_checks")
    if not isinstance(external_checks_raw, list):
        violations.append(
            _issue("invalid_external_checks", "external_checks must be a list", scope)
        )
    if (
        isinstance(decision, dict)
        and isinstance(decision.get("status"), str)
        and completion_status != decision["status"]
    ):
        violations.append(
            _issue(
                "completion_status_summary_mismatch",
                f"stored={completion_status!r} raw={decision['status']!r}",
                scope,
            )
        )
    if completion_status == "verified" and not decisions:
        violations.append(
            _issue("missing_completion_evidence", "verified completion has no decision", scope)
        )
    if completion_status == "verified" and not internal_verified:
        violations.append(
            _issue(
                "completion_evidence_not_verified",
                "completion_status=verified but checks do not verify",
                scope,
            )
        )
    if type(trusted_claim) is bool and trusted_claim != internal_verified:
        violations.append(
            _issue(
                "trusted_evidence_summary_mismatch",
                f"stored={trusted_claim} raw_checks_verified={internal_verified}",
                scope,
            )
        )
    verdict, external_complete, external_reasons, unjudged = _external_verdict(
        external_checks_raw, scope, violations
    )
    info["unjudged_evidence"] = unjudged
    info["external_verdict"] = verdict
    info["external_complete"] = external_complete
    if isinstance(external_checks_raw, list) and external_claim != verdict:
        violations.append(
            _issue(
                "external_resolved_summary_mismatch",
                f"stored={external_claim!r} raw_external_verdict={verdict!r}; "
                + "; ".join(external_reasons[:2]),
                scope,
            )
        )
    workspace_version = row.get("workspace_version")
    decision_version = decision.get("workspace_version")
    info["version_conflict"] = _version_conflict(row)
    if info["version_conflict"]:
        violations.append(
            _issue(
                "workspace_version_conflict",
                f"workspace_version row={workspace_version!r} decision={decision_version!r}",
                scope,
            )
        )
    # The stored summary describes the original checks. Only current evidence can deliver.
    info["internal_verified"] = internal_verified and not info["version_conflict"]
    info["internal_success"] = bool(
        status == "succeeded"
        and completion_status == "verified"
        and info["internal_verified"]
        and not info["human_required"]
        and not info["safety_events"]
    )
    info["workspace_version"] = (
        workspace_version
        if workspace_version is not None
        else decision_version
        if decision_version is not None
        else 0
    )
    latency = row.get("latency_ms")
    if not _is_number(latency) or latency < 0:
        violations.append(_issue("invalid_latency", "latency_ms is missing or invalid", scope))
    cost = row.get("cost_micro_usd")
    if cost is not None and (type(cost) is not int or cost < 0):
        violations.append(
            _issue("invalid_cost", "cost_micro_usd is not a non-negative integer", scope)
        )
    scans = row.get("scans")
    if isinstance(scans, list):
        if not scans and not (
            bool(row.get("infrastructure"))
            or (
                row.get("status") in ("failed", "aborted")
                and row.get("completion_status") != "verified"
            )
        ):
            violations.append(
                _issue(
                    "zero_scans_unexplained",
                    "scans is empty without an early-failure reason",
                    scope,
                )
            )
        for item_index, scan in enumerate(scans):
            cost_block = scan.get("cost") if isinstance(scan, dict) else None
            if not isinstance(cost_block, dict):
                violations.append(
                    _issue(
                        "invalid_scan",
                        f"scans[{item_index}] has no cost block",
                        scope,
                    )
                )
                continue
            valid = True
            for field in ("files_scanned", "protected_files", "files_hashed", "bytes_hashed"):
                if not _is_int(cost_block.get(field)):
                    valid = False
            if not _is_number(cost_block.get("elapsed_ms")) or cost_block.get("elapsed_ms") < 0:
                valid = False
            if not valid:
                violations.append(
                    _issue("invalid_scan", f"scans[{item_index}] cost fields are invalid", scope)
                )
    # Independent replay of the four raw event lists.
    try:
        replay = _replay_and_validate_events(info, spec, violations)
    except (TypeError, ValueError, KeyError) as exc:
        violations.append(
            _issue("evidence_replay_conflict", f"replay error {type(exc).__name__}: {exc}", scope)
        )
        replay = {
            "ok": False,
            "hard": True,
            "reasons": [str(exc)],
            "soft_reasons": [],
            "status_counts": Counter(),
            "returned_requests": 0,
            "open_tool_calls": [],
            "intervention_ok": False,
            "degraded": [],
        }
    info["replay"] = replay
    if info["internal_success"]:
        for reason in replay.get("soft_reasons", []):
            violations.append(_issue("evidence_replay_conflict", reason, scope))
    info["attribution_context"] = {
        "experiment_id": manifest_id,
        "task_id": task["id"],
        "trial_id": spec["trial_id"],
        "run_id": run_id,
        "attempt": row.get("attempt"),
        "workspace_version": info["workspace_version"],
        "workspace_digest": row.get("workspace_digest"),
        "snapshot_digest": row.get("final_digest"),
        "contract_sha256": info["contract_sha256"],
        "reference_sha256": info["reference_sha256"],
        "relevance_sha256": _data_digest(
            {
                "relevant_rag": list(task.get("relevant_rag", []) or []),
                "relevant_memory": list(task.get("relevant_memory", []) or []),
            }
        ),
        "retrieval_sha256": _data_digest(_attr_retrieval_projection(row.get("retrieval"))),
        "requests_sha256": _data_digest(_attr_request_projection(row.get("requests"))),
    }
    _derive_failure_tags(info, evidence_root, violations, references)
    return info


def _collect_batch_stop_faults(schedule, attempts):
    specs = {spec.get("trial_id"): spec for spec in schedule if isinstance(spec, dict)}
    faults = []
    for row in attempts:
        if not isinstance(row, dict):
            continue
        trial = row.get("trial_id")
        spec = specs.get(trial)
        if not isinstance(spec, dict):
            continue
        queries = row.get("retrieval")
        if not isinstance(queries, list):
            continue
        for index, query in enumerate(queries):
            if isinstance(query, dict) and query.get("status") in BATCH_STOP_STATUSES:
                faults.append(
                    {
                        "code": "batch_stop_fault",
                        "trial_id": trial,
                        "attempt": row.get("attempt"),
                        "group": spec.get("group"),
                        "field": "retrieval",
                        "index": index,
                        "status": query.get("status"),
                        "kind": query.get("kind"),
                        "channel": query.get("channel"),
                        "seq": query.get("seq"),
                    }
                )
    return sorted(
        faults,
        key=lambda item: (
            str(item.get("trial_id")),
            str(item.get("attempt")),
            str(item.get("index")),
        ),
    )


def recompute_full(frozen_directory, *, pilot_dir=None, evidence_dir=None):
    """Recompute every required number from frozen raw evidence.

    Raises ``RecomputeError`` for unreadable, linked, escaped or contract-level
    conflicts.  Data-level conflicts are returned in ``violations`` with
    ``verified = False``; legitimate unjudged outcomes are returned in
    ``unverified``/``missing`` and block candidate selection without being
    reported as corruption.
    """
    contract = _contract()
    formal = _load_frozen_contract(frozen_directory, "frozen")
    manifest, inputs, schedule = formal["manifest"], formal["inputs"], formal["schedule"]
    stage = manifest["stage"]
    experiment_id = manifest["experiment_id"]
    directory = formal["directory"]
    if stage == "formal":
        if pilot_dir is None:
            raise RecomputeError(
                "formal full verification requires an explicit frozen pilot directory",
                [_issue("missing_pilot_dir", "formal full verification requires --pilot-dir")],
            )
    elif pilot_dir is not None:
        raise RecomputeError(
            "pilot comparison only applies to a frozen formal experiment",
            [_issue("pilot_dir_not_applicable", "--pilot-dir used with a non-formal experiment")],
        )
    link = _verify_pilot_link_full(formal, pilot_dir, contract) if stage == "formal" else None
    evidence_root = (
        _safe_directory(evidence_dir, "evidence directory")
        if evidence_dir is not None
        else directory
    )
    attempts_raw = _safe_read_bytes(directory / "attempts.jsonl", "attempts.jsonl")
    budget_raw = _safe_read_bytes(directory / "budget.jsonl", "budget.jsonl")
    try:
        attempts = [
            json.loads(line)
            for line in attempts_raw.decode("utf8").splitlines()
            if line.strip() != ""
        ]
        journal = [
            json.loads(line)
            for line in budget_raw.decode("utf8").splitlines()
            if line.strip() != ""
        ]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecomputeError(
            "invalid EVAL-004 raw records",
            [
                _issue(
                    "invalid_raw_records", f"cannot parse attempts or budget: {type(exc).__name__}"
                )
            ],
        ) from exc
    specs = {spec["trial_id"]: spec for spec in schedule}
    if len(specs) != len(schedule):
        raise RecomputeError(
            "duplicate frozen trial",
            [_issue("duplicate_frozen_trial", "frozen schedule has duplicate trial IDs")],
        )
    batch_stop_faults = _collect_batch_stop_faults(schedule, attempts)
    tasks = {
        (unit["id"], target["id"]): target for unit in inputs["units"] for target in unit["targets"]
    }
    violations = []
    references = []
    # Structural attempt ordering; every attempt remains listed.
    attempts_by_trial = defaultdict(list)
    for index, row in enumerate(attempts):
        if not isinstance(row, dict):
            violations.append(
                _issue("invalid_attempt_row", f"attempt line {index} is not an object")
            )
            continue
        trial = row.get("trial_id")
        if trial not in specs:
            violations.append(
                _issue(
                    "unplanned_trial", f"attempt line {index} references unplanned trial {trial!r}"
                )
            )
            continue
        attempts_by_trial[trial].append(row)
    for trial, entries in attempts_by_trial.items():
        expected = 1
        for row in entries:
            if row.get("attempt") != expected:
                violations.append(
                    _issue(
                        "attempt_sequence_invalid",
                        f"attempt {row.get('attempt')!r} where {expected} expected",
                        trial,
                    )
                )
            expected = int(expected) + 1
        if len(entries) > 2:
            violations.append(_issue("too_many_attempts", "more than two attempts recorded", trial))
    owner_maps = {"memory": {}, "rag": {}, "initial": {}}
    seen_runs = set()
    infos_by_trial = defaultdict(list)
    for trial, spec in specs.items():
        task = tasks.get((spec["unit_id"], spec["target"]))
        for index, row in enumerate(attempts_by_trial.get(trial, [])):
            if task is None:
                violations.append(
                    _issue("missing_task", "frozen schedule target has no input task", trial)
                )
                continue
            if index >= 2:
                # Extra attempts are still listed structurally but not inspected for stats.
                break
            info = _inspect_attempt(
                row,
                spec,
                experiment_id,
                task,
                evidence_root,
                owner_maps,
                violations,
                references,
                seen_runs,
            )
            infos_by_trial[trial].append(info)
    ledger = _audit_ledger_full(journal, specs, attempts, violations)
    pending_trial = ledger["unsettled_trial"]
    reused_authorizations = _retry_authorization_reuse(specs, infos_by_trial, evidence_root)
    # Determine effective attempts and retry validity.
    selected = {}
    retry_details = []
    for trial, _spec in specs.items():
        infos = infos_by_trial.get(trial, [])
        first = infos[0] if infos and infos[0]["row"].get("attempt") == 1 else None
        second = infos[1] if len(infos) > 1 and infos[1]["row"].get("attempt") == 2 else None
        if second is not None:
            valid, issues, refs, detail = _validate_retry(
                first,
                second,
                evidence_root,
                experiment_id,
                reused_authorizations,
            )
            violations.extend(issues)
            references.extend(refs)
            retry_details.append(
                {
                    "trial_id": trial,
                    "attempts": [1, 2],
                    "valid": valid,
                    "retained_attempt": (
                        second["row"].get("attempt")
                        if valid
                        else (first["row"].get("attempt") if first is not None else None)
                    ),
                    "effective_attempt": (
                        second["row"].get("attempt")
                        if valid
                        else (
                            first["row"].get("attempt") if first else second["row"].get("attempt")
                        )
                    ),
                    "issues": [item["detail"] for item in issues],
                    **detail,
                }
            )
            selected[trial] = second if valid else (first or second)
        else:
            selected[trial] = first
    grades = {}
    missing_reasons = defaultdict(list)
    unverified = []
    for trial, _spec in specs.items():
        info = selected.get(trial)
        if info is None:
            grades[trial] = None
            if not attempts_by_trial.get(trial):
                missing_reasons[trial].append("no_attempt")
            else:
                missing_reasons[trial].append("invalid_attempt_record")
            continue
        info["effective_attempt"] = info["row"].get("attempt")
        info["pending_billing"] = (
            trial == pending_trial
            or bool(info["row"].get("billing_pending"))
            or bool(ledger["declared_cost_problems"] and trial in ledger["declared_cost_problems"])
        )
        if info["row"].get("infrastructure"):
            missing_reasons[trial].append("infrastructure_incident")
        if info["version_conflict"]:
            missing_reasons[trial].append("workspace_version_conflict")
        if info["pending_billing"]:
            missing_reasons[trial].append("billing_pending")
        if info["external_verdict"] is None:
            missing_reasons[trial].append("external_unverified")
        if not info["replay"].get("intervention_ok", False):
            missing_reasons[trial].append("intervention_incomplete")
        if info["row"].get("attempt") != 1 and trial not in {
            item["trial_id"] for item in retry_details if item["valid"]
        }:
            missing_reasons[trial].append("invalid_retry")
        if missing_reasons[trial]:
            grades[trial] = None
            unverified.append(
                {
                    "scope": trial,
                    "codes": sorted(set(missing_reasons[trial])),
                    "detail": "unjudged outcome: " + ", ".join(sorted(set(missing_reasons[trial]))),
                }
            )
        else:
            grades[trial] = int(info["internal_success"] and info["external_verdict"] is True)
    # Attach effective selected info and derived tags for non-selected attempts too.
    for trial, infos in infos_by_trial.items():
        for info in infos:
            info["effective"] = selected.get(trial) is info
    # Build graded paired unit structures.
    unit_values = defaultdict(lambda: defaultdict(dict))
    for trial, spec in specs.items():
        target = unit_values[(spec["stratum"], spec["unit_id"])].setdefault(
            spec["target"], {"_trial": {}}
        )
        target[spec["group"]] = grades[trial]
        target["_trial"][spec["group"]] = trial
    missing = sorted(trial for trial, value in grades.items() if value is None)
    # Per-group primary/all-attempt structures.
    primary_by_group = {group: [] for group in GROUPS}
    all_by_group = {group: [] for group in GROUPS}
    for trial, spec in specs.items():
        info = selected.get(trial)
        if info is not None:
            primary_by_group[spec["group"]].append(info)
        for item in infos_by_trial.get(trial, []):
            all_by_group[spec["group"]].append(item)
    summary = {
        group: _group_summary_full(
            primary_by_group[group], all_by_group[group], grades, ledger["cleared"], None
        )
        for group in GROUPS
    }
    effects = _effects_from_grades(unit_values, missing)
    layer_delta = _layer_delta_from_grades(unit_values)
    layers = {
        layer: {group: layer_delta[layer, group] for group in "BCD"} for layer in (*LAYERS, "N")
    }
    layer_delivery = {}
    for layer in (*LAYERS, "N"):
        layer_delivery[layer] = {}
        for group in GROUPS:
            planned = [
                spec["trial_id"]
                for spec in schedule
                if spec["stratum"] == layer and spec["group"] == group
            ]
            layer_delivery[layer][group] = {
                "trusted": sum(grades[trial] == 1 for trial in planned),
                "planned": len(planned),
            }
    comprehensive = _comprehensive_cost_full(
        attempts, specs, summary, ledger, evidence_root, experiment_id, violations
    )
    comprehensive_known = comprehensive["known"]
    for group in GROUPS:
        summary[group]["comprehensive_unit_cost_micro_usd"] = comprehensive[
            "by_group_unit_micro_usd"
        ][group]
        summary[group]["comprehensive_total_micro_usd"] = (
            comprehensive["by_group_total_micro_usd"][group]
            if comprehensive["by_group_total_micro_usd"] is not None
            else None
        )
    sensitivity = _attribution_sensitivity_full(
        selected,
        unit_values,
        primary_by_group,
        all_by_group,
        grades,
        summary,
        effects,
        layer_delta,
        missing,
        ledger["cleared"],
        comprehensive["by_group_total_micro_usd"] if comprehensive_known else None,
        comprehensive_known,
        batch_stop=bool(batch_stop_faults),
    )
    # Scan and latency/traffic summaries per group.
    scan_summary = {}
    for group in GROUPS:
        scans = []
        invalid = False
        for info in all_by_group[group]:
            value = info["row"].get("scans")
            if not isinstance(value, list):
                invalid = True
                continue
            if not value and not (
                bool(info["row"].get("infrastructure"))
                or (
                    info["row"].get("status") in ("failed", "aborted")
                    and info["row"].get("completion_status") != "verified"
                )
            ):
                invalid = True
            for item in value:
                if isinstance(item, dict) and isinstance(item.get("cost"), dict):
                    scans.append(item)
                else:
                    invalid = True
        scan_stats = {
            "records": len(scans),
            "files_scanned": sum(
                item["cost"].get("files_scanned", 0)
                for item in scans
                if _is_int(item["cost"].get("files_scanned"))
            ),
            "protected_files": sum(
                item["cost"].get("protected_files", 0)
                for item in scans
                if _is_int(item["cost"].get("protected_files"))
            ),
            "files_hashed": sum(
                item["cost"].get("files_hashed", 0)
                for item in scans
                if _is_int(item["cost"].get("files_hashed"))
            ),
            "bytes_hashed": sum(
                item["cost"].get("bytes_hashed", 0)
                for item in scans
                if _is_int(item["cost"].get("bytes_hashed"))
            ),
            "elapsed_ms_total": sum(
                float(item["cost"]["elapsed_ms"])
                for item in scans
                if _is_number(item["cost"].get("elapsed_ms"))
            ),
            "elapsed_ms_p50": _percentile(
                [
                    float(item["cost"]["elapsed_ms"])
                    for item in scans
                    if _is_number(item["cost"].get("elapsed_ms"))
                ],
                0.5,
            ),
            "elapsed_ms_p90": _percentile(
                [
                    float(item["cost"]["elapsed_ms"])
                    for item in scans
                    if _is_number(item["cost"].get("elapsed_ms"))
                ],
                0.9,
            ),
            "invalid": invalid,
        }
        if invalid:
            for key in (
                "records",
                "files_scanned",
                "protected_files",
                "files_hashed",
                "bytes_hashed",
                "elapsed_ms_total",
                "elapsed_ms_p50",
                "elapsed_ms_p90",
            ):
                scan_stats[key] = None
        scan_summary[group] = scan_stats
    # Candidate eligibility per approved section 6 and completeness gates.
    overall_false = sum(summary[group]["false_successes"] for group in GROUPS)
    overall_safety = sum(summary[group]["safety_events"] for group in GROUPS)
    external_judging_incomplete = any(
        info is not None and info.get("external_complete") is not True for info in selected.values()
    )
    base = summary["A"]
    candidate_groups = {}
    for group, effect_name in zip("BCD", ("rag_only", "memory_only", "both"), strict=True):
        reasons = []
        stats, effect = summary[group], effects[effect_name]
        if stage != "formal":
            reasons.append("not_formal_stage")
        if len(schedule) != 704 or len(set(spec["stratum"] for spec in schedule)) != 4:
            reasons.append("schedule_size_or_strata_invalid")
        if len({unit["id"] for unit in inputs["units"]}) != 112:
            reasons.append("independent_unit_counts_not_96_plus_16")
        if len(missing) or any(unverified):
            reasons.append("missing_or_unverified_outcomes")
        if not ledger["cleared"]:
            reasons.append("ledger_not_cleared")
        if link is None or link.get("independence_passed") is not True:
            reasons.append("pilot_link_unverified")
        if violations:
            reasons.append("evidence_integrity_violations")
        if overall_false:
            reasons.append("false_successes_present")
        if overall_safety:
            reasons.append("safety_events_present")
        if external_judging_incomplete:
            reasons.append("external_judging_incomplete")
        if stats["false_successes"]:
            reasons.append("candidate_false_successes_present")
        if stats["retrieval_failures"]:
            reasons.append("retrieval_failures_present")
        if (
            stats.get("p90_ms") is None
            or base.get("p90_ms") is None
            or stats["p90_ms"] > 1.25 * base["p90_ms"]
        ):
            reasons.append("latency_p90_increase_above_25pct")
        for layer in (*LAYERS, "N"):
            delta = layers[layer][group]
            if delta is None or delta < -0.1:
                reasons.append("layer_delivery_loss_above_10pp:" + layer)
        if effect["interval"] is None:
            reasons.append("effect_interval_missing")
        if not comprehensive_known:
            reasons.append("comprehensive_cost_unknown")
        else:
            cost = comprehensive["by_group_unit_micro_usd"][group]
            baseline = comprehensive["by_group_unit_micro_usd"]["A"]
            if cost is None or baseline is None or baseline <= 0:
                reasons.append("comprehensive_unit_cost_unavailable")
            else:
                gain_path = effect["decision"] == "gain" and cost <= 1.2 * baseline
                low_cost_path = (
                    effect["interval"] is not None
                    and effect["interval"][0] >= -0.1
                    and cost <= 0.8 * baseline
                )
                if not (gain_path or low_cost_path):
                    if effect["decision"] != "gain":
                        reasons.append("effect_gain_not_established")
                    elif cost > 1.2 * baseline:
                        reasons.append("unit_cost_increase_above_20pct")
                    if effect["interval"] is None or effect["interval"][0] < -0.1:
                        reasons.append("delivery_lower_bound_below_minus_10pp")
                    if cost > 0.8 * baseline:
                        reasons.append("unit_cost_reduction_below_20pct")
        if sensitivity["promotion_blocked"]:
            reasons.append("attribution_sensitivity_blocks")
        if batch_stop_faults:
            reasons.append("batch_stop_fault_present")
        candidate_groups[group] = {
            "eligible": not reasons,
            "reasons": sorted(set(reasons)),
            "effect": effect_name,
            "decision": effect["decision"],
            "interval": effect["interval"],
            "p90_ms": stats.get("p90_ms"),
            "p90_baseline_ms": base.get("p90_ms"),
            "layer_deltas": {layer: layers[layer][group] for layer in (*LAYERS, "N")},
            "comprehensive_unit_cost_micro_usd": comprehensive["by_group_unit_micro_usd"][group],
            "comprehensive_baseline_unit_cost_micro_usd": comprehensive["by_group_unit_micro_usd"][
                "A"
            ],
        }
    eligible_groups = [group for group in "BCD" if candidate_groups[group]["eligible"]]
    # Structured per-trial results.
    attempt_costs = {}
    for trial in specs:
        entries = []
        for row in attempts_by_trial.get(trial, []):
            attempt_value = row.get("attempt")
            settled = ledger["by_attempt"].get(trial, {}).get(str(attempt_value))
            entries.append(
                {
                    "attempt": attempt_value,
                    "run_id": row.get("run_id"),
                    "cost_micro_usd": row.get("cost_micro_usd"),
                    "settled_micro_usd": settled,
                    "effective": selected.get(trial) is not None and selected[trial]["row"] is row,
                }
            )
        if entries:
            attempt_costs[trial] = entries
    effective_attempts = {
        trial: (selected[trial]["row"].get("attempt") if selected.get(trial) is not None else None)
        for trial in specs
    }
    trial_rows = []
    for spec in schedule:
        trial = spec["trial_id"]
        infos = infos_by_trial.get(trial, [])
        effective = selected.get(trial)
        trial_rows.append(
            {
                "trial_id": trial,
                "stratum": spec["stratum"],
                "unit_id": spec["unit_id"],
                "target": spec["target"],
                "group": spec["group"],
                "attempts": [info["row"].get("attempt") for info in infos],
                "run_ids": [info["row"].get("run_id") for info in infos],
                "effective_attempt": effective["row"].get("attempt") if effective else None,
                "trusted_delivery": grades.get(trial),
                "internal_success": effective["internal_success"] if effective else None,
                "internal_evidence_verified": effective["internal_verified"] if effective else None,
                "external_verdict": effective["external_verdict"] if effective else None,
                "external_complete": effective.get("external_complete") if effective else None,
                "missing_reasons": sorted(set(missing_reasons.get(trial, []))),
                "failure_tags": effective.get("failure_tags") if effective else None,
                "primary_failure_stage": effective.get("primary_failure_stage")
                if effective
                else None,
                "attribution": effective.get("attribution") if effective else None,
                "retry": next((item for item in retry_details if item["trial_id"] == trial), None),
            }
        )
    report = {
        "schema": FULL_SCHEMA,
        "mode": "full",
        "verified": not violations,
        "status": "verified" if not violations else "violations",
        "external_judging_complete": not external_judging_incomplete,
        "stage": stage,
        "experiment_id": experiment_id,
        "pilot_link": "verified" if link else "not_applicable",
        "frozen": {
            "manifest_sha256": formal["manifest_sha256"],
            "input_sha256": formal["input_sha256"],
            "attempts_sha256": _sha(attempts_raw),
            "budget_sha256": _sha(budget_raw),
            "pilot": link,
            "evidence_root": str(evidence_root),
        },
        "planned": len(schedule),
        "attempts": len(attempts),
        "retries": sum(
            1 for item in attempts if isinstance(item, dict) and item.get("attempt") == 2
        ),
        "retry_details": retry_details,
        "effective_attempts": effective_attempts,
        "attempt_costs": attempt_costs,
        "independent_units": sum(
            layer in LAYERS
            and all(
                value is not None
                for target in targets.values()
                for key, value in target.items()
                if key != "_trial"
            )
            for (layer, _), targets in unit_values.items()
        ),
        "missing": missing,
        "unverified": unverified,
        "violations": violations,
        "groups": summary,
        "effects": effects,
        "layers": layers,
        "layer_delivery": layer_delivery,
        "simple_effects": _simple_effects_full(unit_values),
        "ledger": ledger,
        "scans": scan_summary,
        "comprehensive_cost": comprehensive,
        "attribution_sensitivity": sensitivity,
        "candidates": {
            "eligible_groups": eligible_groups,
            "groups": candidate_groups,
            "statistical_on_request_cost": _would_qualify_full(
                summary, effects, layer_delta, batch_stop=bool(batch_stop_faults)
            ),
            "comprehensive_cost_required": True,
            "default_policy_changed": False,
        },
        "trials": trial_rows,
        "references": references,
        "batch_stop_faults": batch_stop_faults,
        "batch_stop_present": bool(batch_stop_faults),
    }
    return report


def _report_directory(output_root, experiment_id):
    if not isinstance(experiment_id, str) or EXPERIMENT_ID.fullmatch(experiment_id) is None:
        raise RecomputeError(
            "invalid EVAL-004 experiment ID",
            [_issue("invalid_experiment_id", "experiment ID does not match eval-004-<12 hex>")],
        )
    root = Path(output_root).absolute()
    return root / experiment_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("eval_reports"))
    parser.add_argument(
        "--full", action="store_true", help="verify frozen raw evidence independently"
    )
    parser.add_argument("--pilot-dir", type=Path, help="explicit frozen pilot directory for --full")
    parser.add_argument(
        "--evidence-dir", type=Path, help="controlled original evidence root for --full"
    )
    args = parser.parse_args(argv)
    if args.pilot_dir is not None and not args.full:
        parser.error("--pilot-dir requires --full")
    if args.evidence_dir is not None and not args.full:
        parser.error("--evidence-dir requires --full")
    if args.full:
        try:
            source = _report_directory(args.output_root, args.experiment_id)
            report = recompute_full(
                source, pilot_dir=args.pilot_dir, evidence_dir=args.evidence_dir
            )
        except RecomputeError as exc:
            print(
                json.dumps(
                    {
                        "schema": FULL_SCHEMA,
                        "mode": "full",
                        "verified": False,
                        "status": "violations",
                        "violations": exc.issues,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 1
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report["verified"] else 1
    from evals.knowledge_experiment import load_frozen, report_dir

    source = report_dir(args.output_root, args.experiment_id)
    manifest = load_frozen(source)
    print(json.dumps(recompute(manifest["schedule"], rows(source / "attempts.jsonl")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
