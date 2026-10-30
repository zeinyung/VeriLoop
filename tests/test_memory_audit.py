"""MEM-WRITE-008 audit query and manual-operation trace contracts."""

from __future__ import annotations

from agent.memory.audit import append_memory_audit, read_memory_audit
from agent.observability.events import EventType


def test_audit_query_filters_project_run_and_review(tmp_path) -> None:
    append_memory_audit(
        tmp_path,
        EventType.MEMORY_GATE_DECIDED,
        run_id="run-a",
        project="project-a",
        candidate_id="candidate-a",
        decision="admit",
    )
    append_memory_audit(
        tmp_path,
        EventType.MEMORY_REVIEW_REQUIRED,
        run_id="run-a",
        project="project-a",
        candidate_id="candidate-review",
        summary="Choose one canonical subject.",
        reasons=["ambiguous_alias"],
    )
    append_memory_audit(
        tmp_path,
        EventType.MEMORY_REJECTED,
        run_id="run-b",
        project="project-b",
        memory_id="memory-b",
    )

    reviews = read_memory_audit(
        tmp_path,
        project="project-a",
        run_id="run-a",
        review_only=True,
    )

    assert [entry.data["candidate_id"] for entry in reviews] == ["candidate-review"]
    assert reviews[0].type == "memory.review_required"


def test_audit_query_never_exposes_legacy_memory_write_text(tmp_path) -> None:
    append_memory_audit(
        tmp_path,
        EventType.MEMORY_WRITE,
        project="project-a",
        memory_id="memory-a",
        text="API_KEY=should-not-be-returned",
    )

    entry = read_memory_audit(tmp_path, project="project-a")[0]

    assert "text" not in entry.data
    assert "should-not-be-returned" not in entry.model_dump_json()


def test_audit_query_validates_limit(tmp_path) -> None:
    for invalid in (0, 501):
        try:
            read_memory_audit(tmp_path, limit=invalid)
        except ValueError as exc:
            assert "between 1 and 500" in str(exc)
        else:  # pragma: no cover - makes a missing validation fail clearly
            raise AssertionError("invalid audit limit was accepted")
