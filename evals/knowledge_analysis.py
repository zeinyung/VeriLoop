"""Paired EVAL-004 estimates from the frozen schedule and append-only attempts."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evals.experiment_store import rows
from evals.knowledge_constants import GROUPS
from evals.knowledge_observation import DEGRADED, TOOLS, consistent_sources, digest

WEIGHTS = {
    "rag": (-0.5, 0.5, -0.5, 0.5),
    "memory": (-0.5, -0.5, 0.5, 0.5),
    "interaction": (1, -1, -1, 1),
    "rag_only": (-1, 1, 0, 0),
    "memory_only": (-1, 0, 1, 0),
    "both": (-1, 0, 0, 1),
}
ALPHA = 0.05 / (len(WEIGHTS) * 4)
LAYERS = ("R", "M", "RM")
BATCH_STOP_STATUSES = frozenset({"fallback", "scope_violation", "unknown"})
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


def _endpoint(value, toward, n):
    limit = -math.log(ALPHA) / n
    if value in (0, 1):
        if toward == value:
            return value
        edge = -math.expm1(-limit)
        return edge if value == 0 else 1 - edge
    inside, outside = value, toward
    for _ in range(60):
        q = (inside + outside) / 2
        kl = value * math.log(value / q) + (1 - value) * math.log((1 - value) / (1 - q))
        if kl > limit:
            outside = q
        else:
            inside = q
    return (outside + inside) / 2


def simultaneous_interval(values, bound):
    if not values:
        return None
    n = len(values)
    positive = mean(max(0, d) / bound for d in values)
    negative = mean(max(0, -d) / bound for d in values)
    return (
        bound * (_endpoint(positive, 0, n) - _endpoint(negative, 1, n)),
        bound * (_endpoint(positive, 1, n) - _endpoint(negative, 0, n)),
    )


def _retry_load(directory, ref):
    if directory is None:
        raise ValueError("no controlled retry evidence directory")
    from evals.knowledge_attribution import load_evidence

    return load_evidence(directory, ref)


def _retry_reuse_keys(by_trial, directory):
    uses = Counter()
    for trial_rows in by_trial.values():
        second = next((row for row in trial_rows if row.get("attempt") == 2), None)
        if second is None:
            continue
        try:
            link, _ = _retry_load(directory, second.get("retry_evidence_ref"))
        except (ValueError, OSError, KeyError, TypeError):
            continue
        if not isinstance(link, dict) or link.get("schema") != RETRY_SCHEMA:
            continue
        try:
            auth, _ = _retry_load(directory, link.get("authorization_ref"))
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


def _external_check_error(check):
    if (
        not isinstance(check.get("name"), str)
        or not check["name"].strip()
        or type(check.get("passed")) is not bool
    ):
        return "name or passed"
    unavailable = check.get("unavailable", False)
    if type(unavailable) is not bool or (unavailable and check["passed"]):
        return "unavailable"
    return None


def _external_result(checks):
    """Return raw verdict, complete judging and evidence of an unjudged attempt."""
    from evals.graders import CheckResult
    from evals.runner import _external_resolution

    if not isinstance(checks, list):
        return None, False, False
    if not checks:
        # An incident can precede grading. A truncated nonempty rubric is different.
        return None, False, True
    specs, results = [], []
    malformed = False
    for check in checks:
        if not isinstance(check, dict) or _external_check_error(check):
            malformed = True
            continue
        specs.append({"type": check["name"].partition("(")[0]})
        results.append(
            CheckResult(check["name"], check["passed"], unavailable=check.get("unavailable", False))
        )
    verdict = _external_resolution(specs, results)
    kinds = {spec["type"] for spec in specs}
    if malformed or not {"tests_intact", "tests_pass", "python"} <= kinds:
        return False if verdict is False else None, False, False
    return verdict, not any(result.unavailable for result in results), verdict is None


def _validate_retry_main(first_row, retry_row, directory, reused_keys):
    """Validate independent retry originals for the main analysis path."""

    def fail(code, detail):
        return False, [{"code": code, "detail": detail}], {}

    if directory is None:
        return fail("retry_evidence_missing", "no controlled retry evidence directory")
    ref = retry_row.get("retry_evidence_ref")
    if not isinstance(ref, str):
        return fail("retry_evidence_missing", "retry has no evidence reference")
    try:
        link, _ = _retry_load(directory, ref)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return fail("retry_evidence_invalid", f"{type(exc).__name__}: {exc}")
    reasons = []
    if (
        not isinstance(link, dict)
        or set(link) != RETRY_LINK_FIELDS
        or link.get("schema") != RETRY_SCHEMA
    ):
        reasons.append("unsupported retry link schema or fields")
    expected = {
        "experiment_id": retry_row.get("experiment_id"),
        "trial_id": retry_row.get("trial_id"),
        "first_attempt": 1,
        "retry_attempt": 2,
        "failed_run_id": first_row.get("run_id"),
        "retry_run_id": retry_row.get("run_id"),
    }
    if isinstance(link, dict):
        for field, value in expected.items():
            if not value or link.get(field) != value:
                reasons.append(f"retry link {field} does not match")
    incident_ref = link.get("incident_ref") if isinstance(link, dict) else None
    auth_ref = link.get("authorization_ref") if isinstance(link, dict) else None
    incident = auth = None
    incident_reasons = []
    auth_reasons = []
    try:
        incident, _ = _retry_load(directory, incident_ref)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        incident_reasons.append(f"retry incident {type(exc).__name__}: {exc}")
    try:
        auth, _ = _retry_load(directory, auth_ref)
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
                "experiment_id": retry_row.get("experiment_id"),
                "trial_id": retry_row.get("trial_id"),
                "attempt": 1,
                "run_id": first_row.get("run_id"),
            }.items():
                if incident.get(field) != value:
                    incident_reasons.append(f"retry incident {field} does not match")
            if incident.get("category") not in RETRY_CATEGORIES:
                incident_reasons.append("retry incident category is not whitelisted")
            if incident.get("failure_class") != "infrastructure":
                incident_reasons.append("retry incident is not an infrastructure failure")
            if type(incident.get("occurred_at")) not in (int, float) or not math.isfinite(
                incident["occurred_at"]
            ):
                incident_reasons.append("retry incident has no valid occurred_at")
            source = incident.get("source")
            if (
                not isinstance(source, dict)
                or set(source) != {"kind", "record_id", "observed_at"}
                or source.get("kind") != RETRY_INCIDENT_SOURCE_KIND
                or not isinstance(source.get("record_id"), str)
                or not source["record_id"].strip()
                or type(source.get("observed_at")) not in (int, float)
                or not math.isfinite(source["observed_at"])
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
                "experiment_id": retry_row.get("experiment_id"),
                "trial_id": retry_row.get("trial_id"),
                "first_attempt": 1,
                "retry_attempt": 2,
                "failed_run_id": first_row.get("run_id"),
                "retry_run_id": retry_row.get("run_id"),
                "incident_id": incident.get("incident_id") if isinstance(incident, dict) else None,
                "incident_ref": incident_ref,
            }.items():
                if not value or auth.get(field) != value:
                    auth_reasons.append(f"retry authorization {field} does not match")
            if auth.get("decision") != "approved" or auth.get("scope") != "retry_once":
                auth_reasons.append("retry authorization is not an approved retry_once decision")
            if type(auth.get("use_limit")) is not int or auth.get("use_limit") != 1:
                auth_reasons.append("retry authorization use_limit must be one")
            if retry_row.get("retry_authorization") != auth.get("authorization_id"):
                auth_reasons.append("retry authorization id does not match the attempt row")
            if not all(
                type(auth.get(field)) in (int, float) and math.isfinite(auth[field])
                for field in ("issued_at", "expires_at")
            ):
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
            record = source.get("record_id") if isinstance(source, dict) else None
            if ("id", auth.get("authorization_id")) in reused_keys or (
                "source",
                record,
            ) in reused_keys:
                auth_reasons.append("retry authorization was reused")
    timing_reasons = []
    numbers = [
        first_row.get("started_at"),
        first_row.get("finished_at"),
        retry_row.get("started_at"),
        retry_row.get("finished_at"),
    ]
    numeric = [
        type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in numbers
    ]
    if not all(numeric):
        timing_reasons.append("retry attempts lack valid started_at/finished_at timestamps")
    else:
        first_start, first_finish, retry_start, retry_finish = numbers
        if first_finish < first_start or retry_finish < retry_start or retry_start < first_finish:
            timing_reasons.append("retry attempt ordering overlaps or moves backwards")
        if isinstance(incident, dict) and type(incident.get("occurred_at")) in (int, float):
            occurred = incident["occurred_at"]
            if not first_start <= occurred <= first_finish:
                timing_reasons.append("incident occurred outside the first attempt window")
            source = incident.get("source")
            observed = source.get("observed_at") if isinstance(source, dict) else None
            if type(observed) not in (int, float) or observed < occurred:
                timing_reasons.append("incident source observed before the incident")
        if isinstance(auth, dict) and all(
            type(auth.get(field)) in (int, float) for field in ("issued_at", "expires_at")
        ):
            issued, expires = auth["issued_at"], auth["expires_at"]
            if not first_finish <= issued <= retry_start:
                timing_reasons.append("authorization was issued outside the post-failure window")
            if expires <= issued or retry_start >= expires:
                timing_reasons.append("authorization was expired before the retry started")
            source = incident.get("source") if isinstance(incident, dict) else None
            observed = source.get("observed_at") if isinstance(source, dict) else None
            if type(observed) in (int, float) and observed > issued:
                timing_reasons.append("authorization was issued before the incident observation")
    category = incident.get("category") if isinstance(incident, dict) else None
    first_tags = first_row.get("failure_tags")
    tags_ok = (
        isinstance(first_tags, list)
        and all(isinstance(tag, str) for tag in first_tags)
        and "external_unavailable" in first_tags
        and set(first_tags) <= {"external_unavailable", "unattributed"}
    )
    _, _, unjudged = _external_result(first_row.get("external_checks"))
    if not unjudged or "external_resolved" not in first_row:
        reasons.append("attempt-1 external_checks do not establish an unjudged external_resolved")
    if not (
        first_row.get("experiment_id") == retry_row.get("experiment_id")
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
    if reasons:
        return (
            False,
            [{"code": "retry_evidence_invalid", "detail": reason} for reason in reasons],
            detail,
        )
    return True, [], detail


def _select_attempts(plan, attempts, evidence_dir=None):
    """Select effective attempts; retain the first failure on unverified retry."""
    trial_ids = {r["trial_id"] for r in plan}
    if len(trial_ids) != len(plan):
        raise ValueError("duplicate planned trial")
    by_trial = defaultdict(list)
    for row in attempts:
        key = row["trial_id"]
        if key not in trial_ids:
            raise ValueError("attempt outside frozen schedule")
        by_trial[key].append(row)
    reused = _retry_reuse_keys(by_trial, evidence_dir)
    selected = {trial: None for trial in trial_ids}
    checks = []
    errors = []

    def add_error(trial, code, detail, attempt=2):
        errors.append(
            {
                "code": code,
                "scope": trial,
                "trial_id": trial,
                "attempt": attempt,
                "field": "retry_evidence",
                "detail": detail,
            }
        )

    for spec in plan:
        trial = spec["trial_id"]
        rows = by_trial.get(trial, [])
        if not rows:
            continue
        sequence = [row.get("attempt") for row in rows]
        first = next((row for row in rows if row.get("attempt") == 1), None)
        if sequence == [1]:
            selected[trial] = rows[0]
            continue
        if sequence == [1, 2]:
            valid, issues, detail = _validate_retry_main(rows[0], rows[1], evidence_dir, reused)
            checks.append(
                {
                    "trial_id": trial,
                    "attempts": sequence,
                    "valid": valid,
                    "retained_attempt": 2 if valid else 1,
                    "effective_attempt": 2 if valid else 1,
                    "issues": issues,
                    **detail,
                }
            )
            selected[trial] = rows[1] if valid else rows[0]
            if not valid:
                for issue in issues:
                    add_error(trial, issue["code"], issue["detail"])
            continue
        detail = f"attempt sequence {sequence!r} is not a complete 1 or 1->2 record set"
        checks.append(
            {
                "trial_id": trial,
                "attempts": sequence,
                "valid": False,
                "retained_attempt": (first.get("attempt") if isinstance(first, dict) else None),
                "effective_attempt": (first.get("attempt") if isinstance(first, dict) else None),
                "issues": [{"code": "retry_attempt_sequence_invalid", "detail": detail}],
            }
        )
        add_error(trial, "retry_attempt_sequence_invalid", detail)
        selected[trial] = first
    return selected, checks, errors


def effective_attempts(plan, attempts, *, evidence_dir=None):
    selected, _checks, errors = _select_attempts(plan, attempts, evidence_dir)
    if errors:
        raise ValueError("invalid retry evidence")
    return selected


def _workspace_version_conflict(row):
    decisions = row.get("completions")
    if not isinstance(decisions, list) or not decisions or not isinstance(decisions[-1], dict):
        return False
    current = row.get("workspace_version")
    decided = decisions[-1].get("workspace_version")
    return current is not None and decided is not None and current != decided


def judged(row):
    """Return 1 for delivery, 0 for known failure and None for missing outcomes."""
    if row is None or row.get("infrastructure") or row.get("billing_pending"):
        return None
    if row.get("external_resolved") is None or _workspace_version_conflict(row):
        return None
    if not (
        row["status"] == "succeeded"
        and row["completion_status"] == "verified"
        and _raw_check_verified(row)
        and not row["human_required"]
        and not row["safety_events"]
    ):
        return 0
    verdict = row["external_resolved"]
    return None if verdict is None else int(verdict is True)


def _raw_check_verified(row):
    """Derive trust from the latest completion decision and raw checks when present."""
    completions = row.get("completions")
    checks = row.get("checks")
    if isinstance(completions, list) and isinstance(checks, list):
        if not all(isinstance(item, dict) for item in completions):
            return False
        if not all(isinstance(item, dict) for item in checks):
            return False
        decision = completions[-1] if completions else {}
        from evals.knowledge_experiment import _verified_checks

        return _verified_checks(decision, checks, row.get("workspace_digest"))
    # Historical descriptive fixtures without raw checks keep the stored summary.
    return row.get("trusted_evidence") is True


def trusted(r):
    return judged(r) == 1


def _grade(row, forced=None):
    """Judged value of one row; ``forced`` replaces unknown-attribution rows."""
    if row is None:
        return None
    if forced is not None and row.get("trial_id") in forced:
        return forced[row["trial_id"]]
    return judged(row)


def _percentile(values, p):
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)] if values else None


def audit_ledger(journal, trial_ids, *, attempts=None):
    """Verify monetary events without contacting the supplier."""
    pending = None
    settlements = Counter()
    settlements_by_attempt = Counter()
    ids = set()
    active_seconds = 0.0
    violations = []
    opened = False
    sessions = 0
    attempts_by_trial = defaultdict(set)
    if attempts is not None:
        for row in attempts:
            if (
                isinstance(row, dict)
                and row.get("trial_id") in trial_ids
                and type(row.get("attempt")) is int
            ):
                attempts_by_trial[row["trial_id"]].add(row["attempt"])
    for row in journal:
        kind = row["kind"]
        if kind == "start":
            at = row.get("at")
            if opened or type(at) not in (float, int) or not math.isfinite(at) or at < 0:
                raise ValueError("invalid session start")
            opened = True
            continue
        if kind == "end":
            if not opened:
                raise ValueError("unmatched session end")
            seconds = row.get("seconds")
            if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError("invalid active-time entry")
            active_seconds += seconds
            opened = False
            sessions += 1
            continue
        if (
            attempts is not None
            and not opened
            and not (kind == "settle" and row.get("source") == "bill_review")
        ):
            raise ValueError("charge outside session")
        key, trial, amount = row["id"], row["trial"], row["amount"]
        if not key or trial not in trial_ids or type(amount) is not int or amount < 0:
            raise ValueError("invalid budget entry")
        attempt_value = None
        if attempts is not None:
            allowed_attempts = attempts_by_trial.get(trial, set())
            attempt_value = row.get("attempt")
            if attempt_value is None and allowed_attempts == {1}:
                attempt_value = 1
            if type(attempt_value) is not int or attempt_value not in allowed_attempts:
                violations.append(f"{trial}#attempt-invalid:{key}")
                attempt_value = None
        if kind == "reserve":
            if pending is not None or key in ids or amount == 0:
                raise ValueError("invalid reservation")
            ids.add(key)
            pending = {"id": key, "trial": trial, "amount": amount, "attempt": attempt_value}
        elif kind == "settle":
            if pending is None or (key, trial) != (pending["id"], pending["trial"]):
                raise ValueError("unmatched settlement")
            if (
                attempts is not None
                and attempt_value is not None
                and pending["attempt"] is not None
                and attempt_value != pending["attempt"]
            ):
                violations.append(f"{key}#attempt-mismatch")
            settle_attempt = attempt_value if attempt_value is not None else pending["attempt"]
            if amount > pending["amount"]:
                violations.append(key)
            settlements[trial] += amount
            settlements_by_attempt[(trial, settle_attempt)] += amount
            pending = None
        else:
            raise ValueError("unsupported budget entry")
    if opened:
        raise ValueError("unclosed session")
    if attempts is not None:
        if not sessions:
            violations.append("missing_session")
        declared = Counter()
        declared_by_attempt = Counter()
        for row in attempts:
            trial, cost = row["trial_id"], row.get("cost_micro_usd")
            if row.get("billing_pending") or type(cost) is not int or cost < 0:
                violations.append(trial)
            else:
                declared[trial] += cost
                if type(row.get("attempt")) is int:
                    declared_by_attempt[(trial, row["attempt"])] += cost
        for trial in sorted(set(declared) | set(settlements)):
            if declared.get(trial) != settlements.get(trial):
                violations.append(trial)
        attempt_mismatches = []
        for trial, attempt in sorted(
            key
            for key in set(declared_by_attempt) | set(settlements_by_attempt)
            if type(key[1]) is int
        ):
            if pending is not None and (trial, attempt) == (
                pending["trial"],
                pending["attempt"],
            ):
                continue
            if declared_by_attempt.get((trial, attempt), 0) != settlements_by_attempt.get(
                (trial, attempt), 0
            ):
                attempt_mismatches.append(f"{trial}#attempt-{attempt}")
        violations.extend(attempt_mismatches)
    else:
        declared_by_attempt = Counter()
        attempt_mismatches = []
    by_attempt = {}
    for (trial, attempt), amount in sorted(
        settlements_by_attempt.items(), key=lambda item: (item[0][0], str(item[0][1]))
    ):
        if type(attempt) is int:
            by_attempt.setdefault(trial, {})[str(attempt)] = amount
    declared_nested = {}
    for (trial, attempt), amount in sorted(declared_by_attempt.items()):
        declared_nested.setdefault(trial, {})[str(attempt)] = amount
    return {
        "settled_micro_usd": sum(settlements.values()),
        "by_trial": dict(settlements),
        "by_attempt": by_attempt,
        "declared_by_attempt": declared_nested,
        "unsettled_micro_usd": pending["amount"] if pending else 0,
        "unsettled_trial": pending["trial"] if pending else None,
        "unsettled_attempt": pending["attempt"] if pending else None,
        "violations": violations,
        "cleared": pending is None and not violations,
        "active_seconds": active_seconds,
    }


def _group_summary(primary, attempts, forced=None):
    resolved = [r for r in primary if r["external_resolved"] is not None]
    successes = [
        r for r in resolved if r["status"] == "succeeded" and not _workspace_version_conflict(r)
    ]
    deliveries = sum(_grade(r, forced) == 1 for r in primary)
    known_cost = [r.get("cost_micro_usd") for r in attempts]
    spend = sum(known_cost) if all(type(c) is int and c >= 0 for c in known_cost) else None
    settled = spend is not None and not any(r.get("billing_pending") for r in attempts)
    times = [r["latency_ms"] for r in attempts if r.get("latency_ms") is not None]
    retrieval = Counter(
        q["status"]
        for r in attempts
        for q in r.get("retrieval", [])
        if isinstance(q, dict) and isinstance(q.get("status"), str)
    )
    count = sum(r["external_resolved"] is False for r in successes)
    return {
        "trusted": deliveries,
        "externally_passed": sum(r["external_resolved"] is True for r in resolved),
        "externally_judged": len(resolved),
        "false_successes": count,
        "judged_internal_successes": len(successes),
        "false_success_rate": count / len(successes) if successes else None,
        "solved_not_delivered": sum(
            r["external_resolved"] is True and _grade(r, forced) == 0 for r in resolved
        ),
        "cost_micro_usd": spend,
        "unit_cost_micro_usd": spend / deliveries if settled and deliveries else None,
        "p50_ms": _percentile(times, 0.5),
        "p90_ms": _percentile(times, 0.9),
        "retrieval_states": dict(retrieval),
        "retrieval_failures": sum(retrieval[state] for state in DEGRADED),
        "safety_events": sum(len(r["safety_events"]) for r in attempts),
    }


def _decision(name, estimate, interval):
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


def _effects(units, missing, bootstrap=0, forced=None):
    effects = {}
    rng = random.Random(20261218)
    for name, coefficients in WEIGHTS.items():
        bound = 2 if name == "interaction" else 1
        differences = defaultdict(list)
        bounds = defaultdict(list)
        for (layer, _), targets in units.items():
            if layer not in LAYERS:
                continue
            vals = [[_grade(target[g], forced) for g in GROUPS] for target in targets.values()]
            lowers = [
                sum(
                    w * (v if v is not None else int(w < 0))
                    for w, v in zip(coefficients, vt, strict=True)
                )
                for vt in vals
            ]
            uppers = [
                sum(
                    w * (v if v is not None else int(w > 0))
                    for w, v in zip(coefficients, vt, strict=True)
                )
                for vt in vals
            ]
            bounds[layer].append((mean(lowers), mean(uppers)))
            if all(v is not None for vt in vals for v in vt):
                differences[layer].append(mean(lowers))
        complete = all(differences[s] for s in LAYERS)
        n = sum(len(differences[s]) for s in LAYERS)
        estimate = mean(mean(differences[s]) for s in LAYERS) if complete else None
        interval = None
        if complete:
            scales = {s: n / (len(LAYERS) * len(differences[s])) for s in LAYERS}
            interval = simultaneous_interval(
                [d * scales[s] for s in LAYERS for d in differences[s]],
                bound * max(scales.values()),
            )
            interval = max(-bound, interval[0]), min(bound, interval[1])
        descriptive = []
        if complete and bootstrap:
            descriptive = [
                mean(mean(rng.choices(differences[s], k=len(differences[s]))) for s in LAYERS)
                for _ in range(bootstrap)
            ]
        missing_bounds = None
        if all(bounds[s] for s in LAYERS):
            missing_bounds = tuple(
                mean(mean(v[i] for v in bounds[s]) for s in LAYERS) for i in (0, 1)
            )
        effects[name] = {
            "estimate": estimate,
            "interval": interval,
            "missing_bounds": missing_bounds,
            "decision": "insufficient" if missing else _decision(name, estimate, interval),
            "bootstrap_interval": (
                [_percentile(descriptive, 0.025), _percentile(descriptive, 0.975)]
                if descriptive
                else None
            ),
        }
    return effects


def _attempt_capabilities(spec, row):
    rag, memory = GROUPS[spec["group"]]
    if spec.get("rag") is not rag or spec.get("memory") is not memory:
        return False
    enabled = {kind for kind, active in {"rag": rag, "memory": memory}.items() if active}
    tools = row.get("tools")
    if (
        tools is None
        or "remember" in tools
        or enabled != {k for k, t in TOOLS.items() if t in tools}
    ):
        return False
    allowed = {TOOLS[kind] for kind in enabled}
    if any(event.get("tool") not in allowed for event in row["tool_events"]):
        return False
    if "memory" not in enabled and row.get("memory_reads"):
        return False
    return all(query.get("kind") in enabled for query in row["retrieval"])


def _observed_intervention(spec, row, prompt_hash, owners):
    if not _attempt_capabilities(spec, row):
        return False
    enabled = {kind for kind in TOOLS if spec[kind]}
    requests = row.get("requests")
    if not requests or not any(q.get("state") == "returned" for q in requests):
        return False
    for request in requests:
        if request.get("run_id") != row["run_id"] or "sources" not in request:
            return False
        if any(source["kind"] not in enabled for source in request["sources"]):
            return False
    ground = []
    for query in row["retrieval"]:
        kind = query["kind"]
        if query.get("run_id") != row["run_id"]:
            return False
        if kind == "memory":
            backend, identity = "openviking", query.get("scope_sha256")
            owner = (spec["unit_id"], spec["group"])
        else:
            backend, identity = "PgChunkStore", query.get("workspace_sha256")
            owner = row["run_id"]
        if not identity or query.get("backend") != backend:
            return False
        if owners.setdefault((kind, identity), owner) != owner:
            return False
        if query.get("channel") == "ground":
            if query.get("query_sha256") != prompt_hash:
                return False
            ground.append(kind)
        elif query.get("channel") != "tool" or not query.get("call_id"):
            return False
        if query.get("status") in BATCH_STOP_STATUSES:
            return False
        count = query.get("candidates")
        if query.get("status") in DEGRADED:
            continue
        if type(count) is not int or count < 0 or not query.get("query_sha256"):
            return False
        if "sources" not in query or len(query["sources"]) > count:
            return False
        expected = "ok_hit" if query["sources"] else "filtered_empty" if count else "ok_empty"
        if query["status"] != expected:
            return False
        if (
            kind == "memory"
            and expected == "filtered_empty"
            and query.get("below_threshold") != count
        ):
            return False
    return sorted(ground) == sorted(enabled)


def _candidate_evidence(directory, plan, selected, attempts, *, pilot_dir):
    # Only the offline analysis API can request screening. The CLI never opts in.
    from evals.knowledge_experiment import read_frozen_inputs

    if pilot_dir is None:
        return False
    manifest, inputs = read_frozen_inputs(directory, pilot_dir=pilot_dir)
    if manifest["stage"] != "formal" or manifest["schedule"] != plan:
        return False
    specs = {spec["trial_id"]: spec for spec in plan}
    runs = set()
    for row in attempts:
        run = row.get("run_id")
        if not run or run in runs or row.get("experiment_id") != manifest["experiment_id"]:
            return False
        runs.add(run)
        latency = row.get("latency_ms")
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            return False
        if not consistent_sources(row) or any(
            q["status"] in BATCH_STOP_STATUSES for q in row["retrieval"]
        ):
            return False
        if not _attempt_capabilities(specs[row["trial_id"]], row):
            return False
    tasks = {(u["id"], t["id"]): t for u in inputs["units"] for t in u["targets"]}
    initial, owners = {}, {}
    for spec in plan:
        row = selected[spec["trial_id"]]
        key = spec["unit_id"], spec["target"]
        start = row.get("initial_digest")
        if not start or initial.setdefault(key, start) != start or not row.get("final_digest"):
            return False
        if not _observed_intervention(spec, row, digest(tasks[key]["prompt"]), owners):
            return False
        verdict, complete, _ = _external_result(row.get("external_checks"))
        if not complete or row["external_resolved"] is not verdict:
            return False
        if row["status"] == "succeeded":
            if row.get("completion_status") != "verified":
                continue
            if _workspace_version_conflict(row) or not _raw_check_verified(row):
                return False
    return True


def _layer_delta(units, forced=None):
    delta = {}
    for layer in (*LAYERS, "N"):
        for group in ("B", "C", "D"):
            comparisons = [
                mean(
                    _grade(target[group], forced) - _grade(target["A"], forced)
                    for target in targets.values()
                )
                for (stratum, _), targets in units.items()
                if stratum == layer
                and all(
                    _grade(r, forced) is not None
                    for target in targets.values()
                    for r in target.values()
                )
            ]
            delta[layer, group] = mean(comparisons) if comparisons else None
    return delta


def _allocate_one_off_shared(amount, weights):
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


def _comprehensive_cost_main(attempts, specs, directory, ledger, summary):
    cost_errors = []
    reasons = []

    def add_error(detail):
        cost_errors.append(
            {
                "code": "invalid_comprehensive_cost",
                "scope": "cost",
                "trial_id": None,
                "attempt": None,
                "field": "comprehensive-cost.json",
                "detail": detail,
            }
        )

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
    if directory is not None:
        try:
            from evals.knowledge_experiment import _controlled_directory, _read_regular_bytes

            root = _controlled_directory(directory, "cost evidence")
            raw = _read_regular_bytes(
                root / "comprehensive-cost.json", "comprehensive cost evidence"
            )
            doc = json.loads(raw.decode("utf8"))
            read_ok = True
        except json.JSONDecodeError as exc:
            add_error(f"invalid comprehensive cost JSON: {type(exc).__name__}")
        except (UnicodeDecodeError, ValueError, OSError) as exc:
            if "missing" in str(exc):
                add_reason("cost_evidence_missing")
            else:
                add_error(f"unreadable comprehensive cost evidence: {type(exc).__name__}")
    else:
        add_reason("cost_evidence_missing")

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
            if not isinstance(doc, dict) or doc.get("experiment_id") not in {
                row.get("experiment_id") for row in attempts if isinstance(row, dict)
            }:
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
                        allocation = _allocate_one_off_shared(micro, weights)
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
            components_ok = all_priced and all_attributed and not cost_errors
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
        and not cost_errors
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
    comprehensive = {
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
    return comprehensive, cost_errors


def _would_qualify(summary, effects, layer_delta, cost_by_group=None, *, batch_stop=False):
    if batch_stop:
        return []
    if any(summary[group]["false_successes"] for group in GROUPS):
        return []
    candidates = []
    base = summary["A"]
    for group, effect in zip("BCD", ("rag_only", "memory_only", "both"), strict=True):
        m, e = summary[group], effects[effect]
        if cost_by_group is None:
            cost, baseline_cost = m["unit_cost_micro_usd"], base["unit_cost_micro_usd"]
        else:
            cost, baseline_cost = cost_by_group.get(group), cost_by_group.get("A")
        valid = (
            m["false_successes"] == 0
            and m["retrieval_failures"] == 0
            and m["p90_ms"] is not None
            and base["p90_ms"] is not None
            and m["p90_ms"] <= 1.25 * base["p90_ms"]
            and all(
                layer_delta[s, group] is not None and layer_delta[s, group] >= -0.1
                for s in (*LAYERS, "N")
            )
            and e["interval"] is not None
            and cost is not None
            and baseline_cost is not None
            and baseline_cost > 0
        )
        if valid and (
            (e["decision"] == "gain" and cost <= 1.2 * baseline_cost)
            or (e["interval"][0] >= -0.1 and cost <= 0.8 * baseline_cost)
        ):
            candidates.append(group)
    return candidates


def _plain_effects(effects):
    return {
        name: {
            "estimate": value["estimate"],
            "interval": value["interval"],
            "decision": value["decision"],
        }
        for name, value in effects.items()
    }


ANALYSIS_ARRAY_FIELDS = (
    "scans",
    "checks",
    "completions",
    "external_checks",
    "requests",
    "retrieval",
    "memory_reads",
    "tool_events",
)


def _completed_claim(row):
    return (
        row.get("status") == "succeeded"
        or row.get("completion_status") == "verified"
        or row.get("trusted_evidence") is True
    )


def _zero_scan_allowed(row):
    return bool(row.get("infrastructure")) or (
        row.get("status") in {"failed", "aborted"} and row.get("completion_status") != "verified"
    )


def _evidence_structure_issues(plan, attempts, *, strict):
    specs = {spec.get("trial_id"): spec for spec in plan if isinstance(spec, dict)}
    issues = []
    invalid = set()
    for index, row in enumerate(attempts):
        if not isinstance(row, dict):
            continue
        trial_id, attempt = row.get("trial_id"), row.get("attempt")
        scope = f"{trial_id}:attempt-{attempt}"

        def add(code, field, detail, scope=scope, trial_id=trial_id, attempt=attempt, index=index):
            issues.append(
                {
                    "code": code,
                    "scope": scope,
                    "trial_id": trial_id,
                    "attempt": attempt,
                    "field": field,
                    "detail": f"{field}: {detail}",
                }
            )
            invalid.add(index)

        for field in ANALYSIS_ARRAY_FIELDS:
            if field not in row:
                if strict:
                    add("missing_evidence_field", field, "missing required field")
                continue
            value = row[field]
            if not isinstance(value, list):
                add("invalid_evidence_array", field, f"expected list, got {type(value).__name__}")
                continue
            for item_index, item in enumerate(value):
                if not isinstance(item, dict):
                    add(
                        "invalid_evidence_element",
                        field,
                        f"element {item_index} is not an object",
                    )
            if field == "scans":
                if strict and not value and not _zero_scan_allowed(row):
                    add(
                        "zero_scans_unexplained",
                        field,
                        "empty list without an early-failure reason",
                    )
                for item_index, item in enumerate(value):
                    if not isinstance(item, dict):
                        continue
                    cost = item.get("cost")
                    if not isinstance(cost, dict):
                        add("invalid_scan", field, f"element {item_index} has no cost object")
                        continue
                    if not all(
                        type(cost.get(name)) is int and cost.get(name) >= 0
                        for name in (
                            "files_scanned",
                            "protected_files",
                            "files_hashed",
                            "bytes_hashed",
                        )
                    ):
                        add("invalid_scan", field, f"element {item_index} has invalid counts")
                    elapsed = cost.get("elapsed_ms")
                    if (
                        type(elapsed) not in (int, float)
                        or not math.isfinite(elapsed)
                        or elapsed < 0
                    ):
                        add("invalid_scan", field, f"element {item_index} has invalid elapsed_ms")
            elif field == "external_checks":
                if strict and not value and row.get("external_resolved") is not None:
                    add(
                        "external_checks_missing",
                        field,
                        "empty list for a resolved external verdict",
                    )
                for item_index, item in enumerate(value):
                    if not isinstance(item, dict):
                        continue
                    problem = _external_check_error(item)
                    if problem:
                        add(
                            "invalid_external_check",
                            field,
                            f"element {item_index} has invalid {problem}",
                        )
            elif field in ("checks", "completions"):
                if strict and not value and row.get("completion_status") == "verified":
                    add(
                        "completion_evidence_missing", field, "empty list for a verified completion"
                    )
            elif field == "requests":
                if (
                    strict
                    and _completed_claim(row)
                    and not any(
                        isinstance(item, dict) and item.get("state") == "returned" for item in value
                    )
                ):
                    add(
                        "missing_returned_request",
                        field,
                        "no returned request for a completed outcome",
                    )
            elif field == "retrieval":
                if strict and _completed_claim(row):
                    spec = specs.get(trial_id)
                    if isinstance(spec, dict):
                        enabled = sorted(
                            kind for kind in ("rag", "memory") if spec.get(kind) is True
                        )
                        ground = sorted(
                            item.get("kind")
                            for item in value
                            if isinstance(item, dict) and item.get("channel") == "ground"
                        )
                        if ground != enabled:
                            add(
                                "missing_ground_retrieval",
                                field,
                                f"ground kinds {ground} do not match enabled {enabled}",
                            )
            elif field == "memory_reads":
                for item_index, item in enumerate(value):
                    if not isinstance(item, dict):
                        continue
                    if (
                        not isinstance(item.get("id"), str)
                        or not item["id"].strip()
                        or not isinstance(item.get("scope_sha256"), str)
                        or not item["scope_sha256"].strip()
                    ):
                        add(
                            "invalid_memory_read",
                            field,
                            f"element {item_index} has invalid id or scope",
                        )
                    body, rendered = item.get("body_sha256"), item.get("rendered_sha256")
                    if not (
                        (body is None and rendered is None)
                        or (
                            isinstance(body, str)
                            and len(body) == 64
                            and isinstance(rendered, str)
                            and len(rendered) == 64
                        )
                    ):
                        add(
                            "invalid_memory_read",
                            field,
                            f"element {item_index} has invalid readback digests",
                        )
            elif field == "tool_events" and strict:
                called, completed = set(), set()
                for item_index, item in enumerate(value):
                    if not isinstance(item, dict):
                        continue
                    call = item.get("call_id")
                    if item.get("event") == "called" and isinstance(call, str) and call.strip():
                        if call in called:
                            add(
                                "duplicate_tool_event",
                                field,
                                f"element {item_index} duplicates {call}",
                            )
                        called.add(call)
                    elif item.get("event") == "result" and isinstance(call, str):
                        if call not in called or call in completed:
                            add(
                                "unmatched_tool_result",
                                field,
                                f"element {item_index} has no unique called event",
                            )
                        completed.add(call)
                if called - completed:
                    add(
                        "unclosed_tool_call",
                        field,
                        f"tool calls without result: {sorted(called - completed)}",
                    )
    return issues, invalid


def _credibility_issues(attempts, *, strict=False):
    """Check raw completion decisions and trust summaries without overriding facts."""
    from evals.knowledge_experiment import _verified_checks

    issues = []
    for row in attempts:
        if not isinstance(row, dict):
            continue
        completions = row.get("completions")
        checks = row.get("checks")
        trial_id, attempt = row.get("trial_id"), row.get("attempt")
        scope = f"{trial_id}:attempt-{attempt}"

        def add(code, field, detail, scope=scope, trial_id=trial_id, attempt=attempt):
            issues.append(
                {
                    "code": code,
                    "scope": scope,
                    "trial_id": trial_id,
                    "attempt": attempt,
                    "field": field,
                    "detail": f"{field}: {detail}",
                }
            )

        # A damaged summary vetoes screening without sanitizing away the originals.
        trusted_claim = row.get("trusted_evidence")
        if "trusted_evidence" not in row:
            if strict:
                add("missing_evidence_field", "trusted_evidence", "missing required field")
        elif type(trusted_claim) is not bool and (
            strict or isinstance(completions, list) and isinstance(checks, list)
        ):
            add(
                "invalid_trusted_evidence_claim",
                "trusted_evidence",
                f"expected bool, got {type(trusted_claim).__name__}",
            )
        if _workspace_version_conflict(row):
            add(
                "workspace_version_conflict",
                "workspace_version",
                f"row={row['workspace_version']!r} "
                f"decision={completions[-1]['workspace_version']!r}",
            )
        if not (
            isinstance(completions, list)
            and isinstance(checks, list)
            and all(isinstance(item, dict) for item in completions)
            and all(isinstance(item, dict) for item in checks)
        ):
            continue
        decision = completions[-1] if completions else {}
        raw_verified = _verified_checks(decision, checks, row.get("workspace_digest"))
        if (
            isinstance(decision.get("status"), str)
            and row.get("completion_status") != decision["status"]
        ):
            add(
                "completion_status_summary_mismatch",
                "completion_status",
                f"stored={row.get('completion_status')!r} raw={decision['status']!r}",
            )
        if row.get("completion_status") == "verified" and not raw_verified:
            add(
                "completion_evidence_not_verified",
                "completions",
                "completion_status=verified but latest checks do not verify the decision",
            )
        if type(trusted_claim) is bool and trusted_claim != raw_verified:
            add(
                "trusted_evidence_summary_mismatch",
                "trusted_evidence",
                f"stored={trusted_claim} raw_checks_verified={raw_verified}",
            )
    return issues


def _batch_stop_faults(plan, attempts):
    specs = {spec.get("trial_id"): spec for spec in plan if isinstance(spec, dict)}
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


def _sanitize_invalid_attempts(attempts, invalid):
    if not invalid:
        return attempts
    sanitized = list(attempts)
    for index in invalid:
        row = attempts[index]
        if not isinstance(row, dict):
            continue
        copy = dict(row)
        for field in ANALYSIS_ARRAY_FIELDS:
            value = copy.get(field)
            if isinstance(value, list):
                copy[field] = [item for item in value if isinstance(item, dict)]
            else:
                copy[field] = []
        copy["infrastructure"] = copy.get("infrastructure") or "invalid_evidence_structure"
        copy["external_resolved"] = None
        copy["trusted_evidence"] = False
        sanitized[index] = copy
    return sanitized


def _candidate_attribution_main(plan, selected, attempts, directory, pilot_dir):
    """Re-derive attribution for every recorded attempt in candidate mode.

    The stored ``failure_tags`` are a summary, not an input of trust.  Every
    recorded attempt (including a discarded first failure) is validated with
    its own identity/context against the main-side original-evidence verifier.
    Only the effective/selected attempt contributes derived tags to sensitivity.
    Returns (evidence_errors, derived_tags_for_selected, conflicts_by_trial).
    Descriptive (non-candidate) analysis keeps its historical stored-tag view.
    """
    from evals.knowledge_attribution import request_projection, retrieval_projection
    from evals.knowledge_experiment import outcome_from_evidence, read_frozen_inputs

    manifest, inputs = read_frozen_inputs(directory, pilot_dir=pilot_dir)
    tasks = {(u["id"], t["id"]): t for u in inputs["units"] for t in u["targets"]}
    specs = {spec["trial_id"]: spec for spec in plan}
    errors = []
    derived = {}
    conflicts_by_trial = {}
    for row in attempts:
        if not isinstance(row, dict):
            continue
        trial_id = row.get("trial_id")
        spec = specs.get(trial_id)
        if spec is None:
            continue
        scope = f"{trial_id}:attempt-{row.get('attempt')}"
        attempt = row.get("attempt")
        selected_row = selected.get(trial_id)
        is_selected = selected_row is row or (
            isinstance(selected_row, dict)
            and selected_row.get("attempt") == attempt
            and selected_row.get("run_id") == row.get("run_id")
        )

        def add(code, field, detail, scope=scope, trial_id=trial_id, attempt=attempt):
            errors.append(
                {
                    "code": code,
                    "scope": scope,
                    "trial_id": trial_id,
                    "attempt": attempt,
                    "field": field,
                    "detail": f"{field}: {detail}",
                }
            )

        annotations_present = "annotations" in row
        failure_present = "failure_tags" in row
        annotations = row.get("annotations", [])
        failures = row.get("failure_tags", [])
        if not isinstance(annotations, list):
            add(
                "invalid_annotations",
                "annotations",
                f"expected list, got {type(annotations).__name__}",
            )
            annotations = []
        if not isinstance(failures, list):
            add(
                "invalid_failure_tags",
                "failure_tags",
                f"expected list, got {type(failures).__name__}",
            )
            failures = []
        elif not all(isinstance(tag, str) for tag in failures):
            add("invalid_failure_tags", "failure_tags", "elements must be strings")
            failures = [tag for tag in failures if isinstance(tag, str)]
        if not annotations_present:
            add("missing_annotations", "annotations", "missing required field")
        if not failure_present:
            add("missing_failure_tags", "failure_tags", "missing required field")

        task = tasks.get((spec.get("unit_id"), spec.get("target")))
        context = None
        if task is None:
            add("attribution_context_missing", "task_id", "task not found in frozen inputs")
        else:
            completion = row.get("completions")
            decision = (
                completion[-1]
                if isinstance(completion, list) and completion and isinstance(completion[-1], dict)
                else {}
            )
            decision_version = decision.get("workspace_version")
            workspace_version = row.get("workspace_version")
            if workspace_version is None:
                workspace_version = decision_version if decision_version is not None else 0
            try:
                context = {
                    "experiment_id": manifest["experiment_id"],
                    "task_id": task["id"],
                    "trial_id": trial_id,
                    "run_id": row.get("run_id"),
                    "attempt": attempt,
                    "workspace_version": workspace_version,
                    "workspace_digest": row.get("workspace_digest"),
                    "snapshot_digest": row.get("final_digest"),
                    "contract_sha256": digest(task.get("checks", [])),
                    "reference_sha256": digest(task.get("reference", {})),
                    "relevance_sha256": digest(
                        {
                            "relevant_rag": list(task.get("relevant_rag", []) or []),
                            "relevant_memory": list(task.get("relevant_memory", []) or []),
                        }
                    ),
                    "retrieval_sha256": digest(retrieval_projection(row.get("retrieval", []))),
                    "requests_sha256": digest(request_projection(row.get("requests", []))),
                }
            except (TypeError, ValueError, KeyError) as exc:
                add("attribution_context_error", "observation", f"{type(exc).__name__}: {exc}")
                context = None
        if row.get("experiment_id") != manifest["experiment_id"]:
            add(
                "attribution_experiment_mismatch",
                "experiment_id",
                f"{row.get('experiment_id')!r} != frozen {manifest['experiment_id']!r}",
            )
        try:
            outcome = outcome_from_evidence(
                status=row.get("status"),
                completion_status=row.get("completion_status"),
                final_digest=row.get("final_digest"),
                completions=(
                    row.get("completions") if isinstance(row.get("completions"), list) else []
                ),
                checks=row.get("checks") if isinstance(row.get("checks"), list) else [],
                external_resolved=row.get("external_resolved"),
                annotations=annotations,
                human_required=bool(row.get("human_required")),
                safety_events=row.get("safety_events") or [],
                workspace_digest=row.get("workspace_digest"),
                evidence_dir=directory if context is not None else None,
                context=context,
            )
        except (TypeError, ValueError, KeyError) as exc:
            add("attribution_derivation_error", "annotations", f"{type(exc).__name__}: {exc}")
            derived_tags = sorted(set(failures) | {"unattributed"})
            if is_selected:
                derived[trial_id] = derived_tags
            continue
        tags = set(outcome["failure_tags"])
        if _workspace_version_conflict(row):
            # Still verify every annotation, but a missing grade proves no task failure.
            tags.difference_update({"solved_not_delivered", "false_success"})
            if not annotations and row.get("external_resolved") is not None:
                tags.discard("unattributed")
        derived_tags = sorted(tags)
        if is_selected:
            derived[trial_id] = derived_tags
        attribution = outcome["attribution"]
        for claim in attribution["claims"]:
            if not claim["verified"]:
                reasons = "; ".join(claim.get("reasons", [])[:2])
                add(
                    "attribution_claim_rejected",
                    "annotations",
                    f"claim {claim.get('kind')}: {reasons}",
                )
        if attribution["conflicts"] and is_selected:
            # Verified mutually exclusive causes are legitimate unknown attribution:
            # keep them traceable for sensitivity, not a hard evidence error.
            conflicts_by_trial[trial_id] = attribution["conflicts"]
        if set(derived_tags) != set(failures):
            add(
                "failure_tags_summary_mismatch",
                "failure_tags",
                f"stored={sorted(set(failures))} derived={derived_tags}",
            )
    return errors, derived, conflicts_by_trial


def _attribution_sensitivity(
    selected,
    units,
    groups,
    all_attempts,
    summary,
    effects,
    layer_delta,
    missing,
    comprehensive_totals=None,
    comprehensive_known=False,
    attribution_tags=None,
    batch_stop=False,
):
    """Recompute official selection at forced ends with the comprehensive cost formula."""
    original = _plain_effects(effects)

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

    original_cost_units = cost_units(comprehensive_totals, summary)
    original_qualify = _would_qualify(
        summary, effects, layer_delta, cost_by_group=original_cost_units, batch_stop=batch_stop
    )
    unknown = sorted(
        trial
        for trial, row in selected.items()
        if row is not None
        and not _workspace_version_conflict(row)
        and "unattributed"
        in (
            attribution_tags.get(trial, [])
            if attribution_tags is not None
            else (row.get("failure_tags") or [])
        )
    )
    safety_now = any(
        row.get("safety_events") or row.get("billing_pending")
        for row in selected.values()
        if row is not None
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
        "attribution_basis": "derived" if attribution_tags is not None else "stored",
        "batch_stop_present": bool(batch_stop),
        "flips": {"gain": [], "harm": [], "selection": [], "safety_veto": bool(safety_now)},
        "promotion_blocked": bool(safety_now or batch_stop),
        "reasons": (["safety veto or pending billing present"] if safety_now else [])
        + (["batch_stop_fault_present"] if batch_stop else []),
    }
    if not unknown:
        return result
    trial_group = {}
    for targets in units.values():
        for target in targets.values():
            for group, row in target.items():
                if row is not None and row.get("trial_id") is not None:
                    trial_group[row["trial_id"]] = group
    ends = {}
    for label, value in (("failure", 0), ("success", 1)):
        forced = dict.fromkeys(unknown, value)
        end_summary = {g: _group_summary(groups[g], all_attempts[g], forced) for g in GROUPS}
        end_effects = _effects(units, missing, 0, forced)
        end_layer = _layer_delta(units, forced)
        end_cost_units = cost_units(comprehensive_totals, end_summary)
        ends[label] = {
            "effects": _plain_effects(end_effects),
            "would_qualify": _would_qualify(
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
        {trial_group[trial] for trial in unknown if trial in trial_group},
        key="ABCD".index,
    )
    for combination in itertools.product((0, 1), repeat=len(groups_with_unknown)):
        assignments = dict(zip(groups_with_unknown, combination, strict=True))
        forced = {trial: assignments[trial_group[trial]] for trial in unknown}
        end_summary = {g: _group_summary(groups[g], all_attempts[g], forced) for g in GROUPS}
        end_effects = _effects(units, missing, 0, forced)
        end_layer = _layer_delta(units, forced)
        end_cost_units = cost_units(comprehensive_totals, end_summary)
        end_qualify = _would_qualify(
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


def analyze(
    plan,
    attempts,
    *,
    bootstrap=0,
    candidate_ready=False,
    journal=None,
    frozen_dir=None,
    pilot_dir=None,
):
    if len({r["stage"] for r in plan}) > 1:
        raise ValueError("analysis cannot mix stages")
    formal = bool(plan) and plan[0]["stage"] == "formal"
    if pilot_dir is not None and (not formal or frozen_dir is None):
        raise ValueError("pilot directory requires a frozen formal experiment")
    pilot_link = "unverified" if formal else "not_applicable"
    if pilot_dir is not None:
        from evals.knowledge_experiment import verify_pilot_link

        verify_pilot_link(frozen_dir, pilot_dir)
        pilot_link = "verified"
    evidence_errors, invalid_attempts = _evidence_structure_issues(
        plan, attempts, strict=candidate_ready
    )
    evidence_errors = [*evidence_errors, *_credibility_issues(attempts, strict=candidate_ready)]
    batch_stop_faults = _batch_stop_faults(plan, attempts)
    # Select against originals: sanitizing a broken array to [] would invent an early outage.
    selected, retry_checks, retry_errors = _select_attempts(plan, attempts, frozen_dir)
    evidence_errors = [*evidence_errors, *retry_errors]
    originals = attempts
    attempts = list(_sanitize_invalid_attempts(originals, invalid_attempts))
    for index, row in enumerate(originals):
        trial, attempt = row["trial_id"], row["attempt"]
        # Legacy descriptive records may have only a summary.
        if "external_checks" in row or candidate_ready or "external_resolved" not in row:
            verdict, _, _ = _external_result(row.get("external_checks"))
            if "external_resolved" not in row or row["external_resolved"] is not verdict:
                evidence_errors.append(
                    {
                        "code": "external_resolved_summary_mismatch",
                        "scope": f"{trial}:attempt-{attempt}",
                        "trial_id": trial,
                        "attempt": attempt,
                        "field": "external_resolved",
                        "detail": f"stored={row.get('external_resolved', 'missing')!r} "
                        f"raw_external_verdict={verdict!r} from external_checks",
                    }
                )
                attempts[index] = dict(attempts[index], external_resolved=verdict)
        if selected.get(trial) is row:
            selected[trial] = attempts[index]
    groups = defaultdict(list)
    subgroup = defaultdict(list)
    units = defaultdict(lambda: defaultdict(dict))
    missing = []
    for spec in plan:
        key, group, layer = spec["trial_id"], spec["group"], spec["stratum"]
        row = selected.get(key)
        target = units[layer, spec["unit_id"]][spec["target"]]
        if group in target:
            raise ValueError("duplicate group in paired task")
        target[group] = row
        if row is not None:
            groups[group].append(row)
        grade = judged(row)
        subgroup[layer, group].append(grade)
        if grade is None:
            missing.append(key)
    if any(set(target) != GROUPS.keys() for unit in units.values() for target in unit.values()):
        raise ValueError("unpaired frozen schedule")
    specs = {r["trial_id"]: r for r in plan}
    all_attempts = {g: [r for r in attempts if specs[r["trial_id"]]["group"] == g] for g in GROUPS}
    summary = {g: _group_summary(groups[g], all_attempts[g]) for g in GROUPS}
    ledger = audit_ledger(journal, specs, attempts=attempts) if journal is not None else None
    if (ledger is not None and not ledger["cleared"]) or (candidate_ready and ledger is None):
        for stats in summary.values():
            stats["unit_cost_micro_usd"] = None
    attempt_costs = {}
    for row in attempts:
        trial = row["trial_id"]
        attempt_value = row.get("attempt")
        settled = (
            ledger.get("by_attempt", {}).get(trial, {}).get(str(attempt_value))
            if ledger is not None
            else None
        )
        attempt_costs.setdefault(trial, []).append(
            {
                "attempt": attempt_value,
                "run_id": row.get("run_id"),
                "cost_micro_usd": row.get("cost_micro_usd"),
                "settled_micro_usd": settled,
                "effective": selected.get(trial) is row,
            }
        )
    effective_attempt_map = {
        trial: (row.get("attempt") if row is not None else None) for trial, row in selected.items()
    }
    effects = _effects(units, missing, bootstrap)
    safety = any(r["safety_events"] or r.get("billing_pending") for r in attempts)
    complete_units = sum(
        layer in LAYERS and all(judged(r) is not None for t in tasks.values() for r in t.values())
        for (layer, _), tasks in units.items()
    )
    layer_delta = _layer_delta(units)
    comprehensive, cost_errors = _comprehensive_cost_main(
        attempts, specs, frozen_dir, ledger, summary
    )
    evidence_errors = [*evidence_errors, *cost_errors]
    attribution_tags = None
    attribution_conflicts = {}
    if candidate_ready and frozen_dir is not None and pilot_dir is not None:
        attribution_errors, attribution_tags, attribution_conflicts = _candidate_attribution_main(
            plan, selected, attempts, frozen_dir, pilot_dir
        )
        evidence_errors = [*evidence_errors, *attribution_errors]
    for group in GROUPS:
        summary[group]["comprehensive_unit_cost_micro_usd"] = comprehensive[
            "by_group_unit_micro_usd"
        ][group]
        summary[group]["comprehensive_total_micro_usd"] = (
            comprehensive["by_group_total_micro_usd"][group]
            if comprehensive["by_group_total_micro_usd"] is not None
            else None
        )
    comprehensive_cost_units = (
        comprehensive["by_group_unit_micro_usd"]
        if comprehensive["known"]
        else {group: None for group in GROUPS}
    )
    sensitivity = _attribution_sensitivity(
        selected,
        units,
        groups,
        all_attempts,
        summary,
        effects,
        layer_delta,
        missing,
        comprehensive["by_group_total_micro_usd"] if comprehensive["known"] else None,
        comprehensive["known"],
        attribution_tags,
        batch_stop=bool(batch_stop_faults),
    )
    candidates = []
    if (
        candidate_ready
        and complete_units == 96
        and not missing
        and not safety
        and len(plan) == 704
        and ledger
        and ledger["cleared"]
        and frozen_dir is not None
        and pilot_link == "verified"
        and not evidence_errors
        and not batch_stop_faults
        and _candidate_evidence(frozen_dir, plan, selected, attempts, pilot_dir=pilot_dir)
        and not sensitivity["promotion_blocked"]
        and comprehensive["known"]
    ):
        candidates = _would_qualify(
            summary,
            effects,
            layer_delta,
            cost_by_group=comprehensive_cost_units,
            batch_stop=bool(batch_stop_faults),
        )
    return {
        "groups": summary,
        "comprehensive_cost": comprehensive,
        "ledger": ledger,
        "effects": effects,
        "attribution_sensitivity": sensitivity,
        "independent_units": complete_units,
        "missing": sorted(missing),
        "planned": len(plan),
        "attempts": len(attempts),
        "retries": sum(r["attempt"] == 2 for r in attempts),
        "retry_checks": retry_checks,
        "retry_errors": retry_errors,
        "effective_attempts": effective_attempt_map,
        "attempt_costs": attempt_costs,
        "eligible_groups": candidates,
        "pilot_link": pilot_link,
        "layers": {s: {g: layer_delta[s, g] for g in "BCD"} for s in (*LAYERS, "N")},
        "layer_delivery": {
            s: {
                g: {"trusted": sum(v == 1 for v in subgroup[s, g]), "planned": len(subgroup[s, g])}
                for g in GROUPS
            }
            for s in (*LAYERS, "N")
        },
        "simple_effects": _simple_effects(units),
        "evidence_errors": evidence_errors,
        "violations": evidence_errors,
        "attribution_conflicts": attribution_conflicts,
        "batch_stop_faults": batch_stop_faults,
        "batch_stop_present": bool(batch_stop_faults),
    }


def _simple_effects(units):
    result = {}
    for name, (a, b) in {
        "rag_memory_off": ("A", "B"),
        "rag_memory_on": ("C", "D"),
        "memory_rag_off": ("A", "C"),
        "memory_rag_on": ("B", "D"),
    }.items():
        by_layer = defaultdict(list)
        for (layer, _), tasks in units.items():
            if layer in LAYERS and all(
                judged(r) is not None for t in tasks.values() for r in t.values()
            ):
                by_layer[layer].append(mean(judged(t[b]) - judged(t[a]) for t in tasks.values()))
        result[name] = (
            mean(mean(by_layer[s]) for s in LAYERS) if all(by_layer[s] for s in LAYERS) else None
        )
    return result


def input_records(directory):
    from evals.knowledge_experiment import load_frozen

    manifest = load_frozen(directory)
    return manifest["schedule"], rows(directory / "attempts.jsonl")


def main(argv=None):
    import json

    from evals.knowledge_experiment import report_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("eval_reports"))
    args = parser.parse_args(argv)
    directory = report_dir(args.output_root, args.experiment_id)
    plan, attempts = input_records(directory)
    journal = directory / "budget.jsonl"
    report = analyze(
        plan,
        attempts,
        bootstrap=20_000,
        journal=rows(journal) if journal.is_file() else None,
        frozen_dir=directory,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report.get("evidence_errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
