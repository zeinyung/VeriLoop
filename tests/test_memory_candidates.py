"""长期记忆候选的严格结构契约。"""

from typing import get_args

import pytest
from pydantic import ValidationError

from agent.memory.models import (
    MEMORY_CANDIDATE_SCHEMA_VERSION,
    GateDecision,
    IdentityMode,
    MemoryCandidate,
    MemoryExtractionOutput,
    MemoryKind,
)


def _candidate(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "kind": "lesson",
        "statement": "Use an explicit project root when resolving paths.",
        "problem_signature": "relative path resolves outside the workspace",
        "action": "resolve against the configured project root",
        "outcome": "the path remains workspace-scoped",
        "environment": {"platform": "windows"},
        "evidence_event_ids": ["event-1"],
    }
    payload.update(changes)
    return payload


@pytest.mark.parametrize("kind", get_args(MemoryKind))
def test_candidate_accepts_each_declared_kind(kind: str) -> None:
    candidate = MemoryCandidate.model_validate(_candidate(kind=kind))

    assert candidate.kind == kind
    assert candidate.evidence_event_ids == ["event-1"]


def test_candidate_forbids_model_controlled_governance_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MemoryCandidate.model_validate(
            _candidate(
                project="other-project",
                run_id="other-run",
                source="user",
                status="active",
                identity_mode="keyed",
                canonical_subject="preference.testing.output_verbosity",
                supersedes_id="memory-1",
            )
        )


def test_candidate_rejects_unknown_kind_and_missing_evidence() -> None:
    with pytest.raises(ValidationError):
        MemoryCandidate.model_validate(_candidate(kind="note"))

    with pytest.raises(ValidationError):
        MemoryCandidate.model_validate(_candidate(evidence_event_ids=[]))


def test_candidate_does_not_coerce_environment_values() -> None:
    with pytest.raises(ValidationError):
        MemoryCandidate.model_validate(_candidate(environment={"attempt": 2}))


def test_extraction_output_allows_empty_result_and_limits_batch_size() -> None:
    assert MemoryExtractionOutput().candidates == []

    with pytest.raises(ValidationError):
        MemoryExtractionOutput.model_validate(
            {"candidates": [_candidate() for _ in range(13)]}
        )


def test_governance_vocabulary_is_closed_and_versioned() -> None:
    assert get_args(IdentityMode) == ("keyed", "episodic")
    assert get_args(GateDecision) == (
        "admit",
        "duplicate",
        "supersede_pending",
        "review",
        "reject",
    )
    assert MEMORY_CANDIDATE_SCHEMA_VERSION == "1"


def test_candidate_schema_is_strict_for_structured_outputs() -> None:
    schema = MemoryExtractionOutput.model_json_schema()

    assert schema["additionalProperties"] is False
    assert schema["$defs"]["MemoryCandidate"]["additionalProperties"] is False
    assert schema["properties"]["candidates"]["maxItems"] == 12
