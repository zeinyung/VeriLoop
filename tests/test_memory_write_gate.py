"""MEM-WRITE-005：写入 Gate 的确定性决策矩阵。"""

from dataclasses import replace

import pytest

from agent.memory.backend import content_hash
from agent.memory.governance import MemoryGovernance
from agent.memory.models import MemoryCandidate
from agent.memory.store import InMemoryStore
from agent.memory.subject import SubjectResolution
from agent.memory.write_gate import (
    MemoryWriteGate,
    MemoryWriteRequest,
    make_candidate_id,
)
from agent.types import MemoryRecord


def _episodic() -> SubjectResolution:
    return SubjectResolution("episodic", "episodic", None, "episodic_kind")


def _keyed(subject: str = "preference.testing.output_verbosity") -> SubjectResolution:
    return SubjectResolution("resolved", "keyed", subject, "explicit_subject")


def _request(**changes: object) -> MemoryWriteRequest:
    request = MemoryWriteRequest(
        schema_version="1",
        candidate_id="cand-1",
        idempotency_key="batch-1:cand-1",
        kind="lesson",
        statement="Resolve relative paths against the configured project root.",
        source="user",
        project="project-a",
        run_id=None,
        scope={"project": "project-a"},
        resolution=_episodic(),
    )
    return replace(request, **changes)


def _record(
    memory_id: str,
    *,
    text: str,
    kind: str = "lesson",
    status: str = "active",
    subject: str | None = None,
    candidate_id: str | None = None,
    **metadata: object,
) -> MemoryRecord:
    payload = {
        "scope": {"project": "project-a"},
        "status": status,
        "content_hash": content_hash(text),
        "identity_mode": "keyed" if subject else "episodic",
        "canonical_subject": subject,
        "candidate_id": candidate_id,
        **metadata,
    }
    return MemoryRecord(id=memory_id, kind=kind, text=text, metadata=payload)


def test_candidate_id_is_stable_for_batch_index_and_normalized_candidate() -> None:
    candidate = MemoryCandidate(
        kind="lesson",
        statement="Resolve relative paths against the configured project root.",
        evidence_event_ids=["event-1"],
    )

    first = make_candidate_id("batch-1", 0, candidate)
    replay = make_candidate_id("batch-1", 0, candidate.model_dump())

    assert first == replay
    assert first.startswith("cand_")
    assert make_candidate_id("batch-1", 1, candidate) != first


def test_schema_source_and_scope_checks_run_before_business_rules() -> None:
    gate = MemoryWriteGate()
    secret = replace(
        _request(),
        schema_version="future",
        statement="api_key=sk-this-should-never-be-stored",
    )

    assert gate.decide(secret).reasons == ("unknown_schema_version",)
    assert gate.decide(replace(_request(), source="model")).reasons == ("invalid_source",)
    assert gate.decide(replace(_request(), project="other")).reasons == ("invalid_project_scope",)
    assert gate.decide(replace(_request(), source="tool")).reasons == (
        "derived_write_requires_run_id",
    )


def test_sensitive_or_thin_content_is_rejected() -> None:
    gate = MemoryWriteGate()

    sensitive = gate.decide(replace(_request(), statement="authorization: Bearer abcdefghijklmnop"))
    thin = gate.decide(replace(_request(), statement="too short"))

    assert sensitive.decision == "reject"
    assert sensitive.rule == "sensitive_data"
    assert thin.reasons == ("content_too_thin",)


def test_evidence_must_be_unique_and_belong_to_the_batch() -> None:
    gate = MemoryWriteGate()
    duplicate = replace(
        _request(),
        evidence_event_ids=("event-1", "event-1"),
        known_evidence_event_ids=frozenset({"event-1"}),
    )
    unknown = replace(
        _request(),
        evidence_event_ids=("event-2",),
        known_evidence_event_ids=frozenset({"event-1"}),
    )

    assert gate.decide(duplicate).reasons == ("duplicate_evidence_id",)
    assert gate.decide(unknown).reasons == ("unknown_evidence_id",)


@pytest.mark.parametrize(
    ("resolution", "decision", "reason"),
    [
        (SubjectResolution("review", None, None, "ambiguous_alias"), "review", "ambiguous_alias"),
        (
            SubjectResolution("reject", None, None, "invalid_subject_format"),
            "reject",
            "invalid_subject_format",
        ),
    ],
)
def test_resolver_review_and_reject_are_preserved(
    resolution: SubjectResolution,
    decision: str,
    reason: str,
) -> None:
    result = MemoryWriteGate().decide(replace(_request(), kind="preference", resolution=resolution))

    assert result.decision == decision
    assert result.reasons == (reason,)


def test_unknown_kind_is_rejected_instead_of_becoming_lesson() -> None:
    result = MemoryWriteGate().decide(replace(_request(), kind="note"))

    assert result.decision == "reject"
    assert result.reasons == ("unsupported_kind",)


@pytest.mark.parametrize(
    ("kind", "resolution"),
    [
        ("preference", _keyed("preference.testing.output_verbosity")),
        ("project_config", _keyed("project_config.test.framework")),
        ("decision", _keyed("decision.database.primary")),
        ("fact", _keyed("fact.runtime.python_version")),
        ("fact", _episodic()),
        ("lesson", _episodic()),
        ("failure", _episodic()),
    ],
)
def test_each_kind_uses_only_its_program_selected_identity_mode(
    kind: str,
    resolution: SubjectResolution,
) -> None:
    result = MemoryWriteGate().decide(
        replace(
            _request(),
            kind=kind,
            resolution=resolution,
            stability="stable" if kind == "fact" else None,
        )
    )

    assert result.decision == "admit"
    assert result.identity_mode == resolution.identity_mode


def test_volatile_fact_requires_a_safe_current_source() -> None:
    request = replace(
        _request(),
        kind="fact",
        resolution=_episodic(),
        stability="volatile",
        source_path="src/settings.py",
        source_digest="digest-old",
        current_source_digest="digest-new",
        scope={
            "project": "project-a",
            "source_path": "src/settings.py",
            "source_digest": "digest-old",
        },
    )
    gate = MemoryWriteGate()

    assert gate.decide(request).reasons == ("stale_source_digest",)
    assert gate.decide(
        replace(request, source_path="../settings.py", current_source_digest="digest-old")
    ).reasons == ("volatile_fact_requires_safe_source_path",)
    admitted = gate.decide(replace(request, current_source_digest="digest-old"))
    assert admitted.decision == "admit"


def test_candidate_replay_returns_original_record() -> None:
    request = _request()
    existing = _record(
        "memory-1",
        text="Different text from a prior partial execution.",
        candidate_id=request.candidate_id,
    )

    result = MemoryWriteGate().decide(request, [existing])

    assert result.decision == "duplicate"
    assert result.rule == "idempotency"
    assert result.duplicate_id == "memory-1"


def test_batch_idempotency_key_reuses_the_existing_record() -> None:
    request = _request()
    existing = _record(
        "memory-1",
        text="Different text from a prior partial execution.",
        idempotency_key=request.idempotency_key,
    )

    result = MemoryWriteGate().decide(request, [existing])

    assert result.decision == "duplicate"
    assert result.duplicate_id == "memory-1"


def test_exact_keyed_value_is_duplicate() -> None:
    request = replace(
        _request(),
        kind="preference",
        statement="Always show concise output for project test runs.",
        resolution=_keyed(),
    )
    existing = _record(
        "memory-1",
        text=request.statement,
        kind="preference",
        subject=request.resolution.canonical_subject,
    )

    result = MemoryWriteGate().decide(request, [existing])

    assert result.decision == "duplicate"
    assert result.duplicate_id == "memory-1"


def test_derived_keyed_change_stays_pending_until_completion_gate() -> None:
    request = replace(
        _request(),
        kind="preference",
        statement="Always show detailed output for project test runs.",
        source="tool",
        run_id="run-1",
        resolution=_keyed(),
    )
    active = _record(
        "memory-old",
        text="Always show concise output for project test runs.",
        kind="preference",
        subject=request.resolution.canonical_subject,
    )

    result = MemoryWriteGate().decide(request, [active])

    assert result.decision == "supersede_pending"
    assert result.status == "pending"
    assert result.supersedes_id == "memory-old"


def test_trusted_keyed_change_can_replace_active_record() -> None:
    request = replace(
        _request(),
        kind="preference",
        statement="Always show detailed output for project test runs.",
        resolution=_keyed(),
    )
    active = _record(
        "memory-old",
        text="Always show concise output for project test runs.",
        kind="preference",
        subject=request.resolution.canonical_subject,
    )

    result = MemoryWriteGate().decide(request, [active])

    assert result.decision == "admit"
    assert result.status == "active"
    assert result.supersedes_id == "memory-old"


def test_competing_pending_keyed_value_requires_review() -> None:
    request = replace(
        _request(),
        kind="preference",
        statement="Always show detailed output for project test runs.",
        source="tool",
        run_id="run-2",
        resolution=_keyed(),
    )
    pending = _record(
        "memory-pending",
        text="Always show medium output for project test runs.",
        kind="preference",
        status="pending",
        subject=request.resolution.canonical_subject,
    )

    result = MemoryWriteGate().decide(request, [pending])

    assert result.decision == "review"
    assert result.reasons == ("ambiguous_keyed_conflict",)


def test_episodic_exact_context_dedupes_but_different_action_coexists() -> None:
    request = replace(
        _request(),
        source="tool",
        run_id="run-1",
        problem_signature="relative import fails in isolated execution",
        action="set the project root on the subprocess",
        outcome="imports resolve from the intended workspace",
        environment={"platform": "windows"},
        evidence_event_ids=("event-1",),
        known_evidence_event_ids=frozenset({"event-1"}),
    )
    existing = _record(
        "memory-1",
        text=request.statement,
        problem_signature=request.problem_signature,
        action=request.action,
        outcome=request.outcome,
        environment=dict(request.environment),
        evidence_event_ids=list(request.evidence_event_ids),
    )
    gate = MemoryWriteGate()

    duplicate = gate.decide(request, [existing])
    coexist = gate.decide(replace(request, action="install the package first"), [existing])

    assert duplicate.decision == "duplicate"
    assert coexist.decision == "admit"
    assert coexist.status == "pending"


def test_inactive_history_does_not_block_a_new_record() -> None:
    request = _request()
    rejected = _record("memory-1", text=request.statement, status="rejected")
    archived = _record("memory-2", text=request.statement, status="archived")

    result = MemoryWriteGate().decide(request, [rejected, archived])

    assert result.decision == "admit"
    assert result.status == "active"


def test_governance_thin_adapter_persists_auditable_gate_fields(
    memory: InMemoryStore,
) -> None:
    governed = MemoryGovernance(memory)

    memory_id = governed.add(
        "Resolve relative paths against the configured project root.",
        kind="lesson",
        scope={"project": "project-a"},
        source="user",
    )
    record = memory.list(scope={"project": "project-a"}, statuses=["active"])[0]

    assert record.id == memory_id
    assert record.metadata["schema_version"] == "1"
    assert record.metadata["identity_mode"] == "episodic"
    assert record.metadata["gate_decision"] == "admit"
    assert record.metadata["gate_reasons"] == ["new_episodic_record"]
    assert record.metadata["candidate_id"].startswith("cand_")


def test_governance_thin_adapter_never_downcasts_unknown_kind(
    memory: InMemoryStore,
) -> None:
    governed = MemoryGovernance(memory)

    with pytest.raises(ValueError, match="unsupported_kind"):
        governed.add(
            "This unknown kind must never silently become a lesson.",
            kind="note",
            scope={"project": "project-a"},
            source="user",
        )

    assert memory.stats()["count"] == 0
