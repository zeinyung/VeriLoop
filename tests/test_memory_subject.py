"""程序化 Subject Resolver 的确定性身份解析。"""

import pytest

from agent.memory.models import MemoryCandidate
from agent.memory.subject import (
    DEFAULT_SUBJECT_ALIASES,
    SubjectAliasRegistry,
    SubjectResolver,
)


def _candidate(kind: str, **changes: object) -> MemoryCandidate:
    payload: dict[str, object] = {
        "kind": kind,
        "statement": "candidate",
        "evidence_event_ids": ["event-1"],
    }
    payload.update(changes)
    return MemoryCandidate.model_validate(payload)


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (
            _candidate("preference", target=" Tests ", attribute="Output-Verbosity"),
            "preference.testing.output_verbosity",
        ),
        (
            _candidate("project_config", target="testing", attribute="framework"),
            "project_config.test.framework",
        ),
        (
            _candidate("decision", target="DB", attribute="primary"),
            "decision.database.primary",
        ),
        (
            _candidate("fact", target="Runtime", attribute="Python Version"),
            "fact.runtime.python_version",
        ),
    ],
)
def test_structured_fields_map_to_stable_namespaces(
    candidate: MemoryCandidate, expected: str
) -> None:
    resolution = SubjectResolver().resolve(candidate)

    assert resolution.outcome == "resolved"
    assert resolution.identity_mode == "keyed"
    assert resolution.canonical_subject == expected


def test_trusted_explicit_subject_takes_precedence_over_model_fields() -> None:
    candidate = _candidate(
        "preference",
        target="editor",
        attribute="theme",
        subject_hint="untrusted new key",
    )

    resolution = SubjectResolver().resolve(
        candidate,
        explicit_subject=" Preference.Test-Output ",
    )

    assert resolution.canonical_subject == "preference.testing.output_verbosity"
    assert resolution.reason == "explicit_subject"


@pytest.mark.parametrize("kind", ["lesson", "failure"])
def test_episodic_kinds_never_create_authoritative_subjects(kind: str) -> None:
    resolution = SubjectResolver().resolve(
        _candidate(kind, target="test", attribute="framework", subject_hint="test-output")
    )

    assert resolution.outcome == "episodic"
    assert resolution.identity_mode == "episodic"
    assert resolution.canonical_subject is None


def test_fact_without_a_stable_key_is_episodic() -> None:
    resolution = SubjectResolver().resolve(_candidate("fact"))

    assert resolution.outcome == "episodic"
    assert resolution.identity_mode == "episodic"
    assert resolution.reason == "fact_without_key"


def test_keyed_kind_without_deterministic_key_requires_review() -> None:
    resolver = SubjectResolver()

    missing = resolver.resolve(_candidate("decision"))
    unknown_hint = resolver.resolve(
        _candidate("preference", subject_hint="the user wants colorful output")
    )

    assert (missing.outcome, missing.reason) == ("review", "key_required")
    assert (unknown_hint.outcome, unknown_hint.reason) == (
        "review",
        "unregistered_subject_hint",
    )


def test_registered_hint_and_unique_existing_subject_can_be_reused() -> None:
    resolver = SubjectResolver()

    registered = resolver.resolve(_candidate("preference", subject_hint="test-output"))
    existing = resolver.resolve(
        _candidate("decision", subject_hint="decision.database.primary"),
        existing_subjects=["decision.database.primary"],
    )

    assert registered.canonical_subject == "preference.testing.output_verbosity"
    assert existing.canonical_subject == "decision.database.primary"
    assert existing.reason == "existing_subject"


def test_ambiguous_alias_requires_review() -> None:
    registry = SubjectAliasRegistry(
        version="test",
        aliases={
            "preference.output.style": (
                "preference.testing.output_verbosity",
                "preference.logging.output_verbosity",
            )
        },
    )

    resolution = SubjectResolver(registry).resolve(
        _candidate("preference", target="output", attribute="style")
    )

    assert (resolution.outcome, resolution.reason) == ("review", "ambiguous_alias")


def test_multiple_existing_aliases_do_not_silently_choose_one() -> None:
    resolution = SubjectResolver().resolve(
        _candidate("preference", target="testing", attribute="output verbosity"),
        existing_subjects=[
            "preference.test.output_verbosity",
            "preference.testing.output_verbosity",
        ],
    )

    assert (resolution.outcome, resolution.reason) == (
        "review",
        "ambiguous_existing_subject",
    )


@pytest.mark.parametrize(
    "explicit_subject",
    [
        "preference.status.value",
        "preference.run_deadbeef1234.value",
        "preference.C:/workspace/value",
        "decision.database.primary",
        "this is a natural language sentence",
    ],
)
def test_invalid_or_wrong_namespace_explicit_subject_is_rejected(
    explicit_subject: str,
) -> None:
    resolution = SubjectResolver().resolve(
        _candidate("preference"), explicit_subject=explicit_subject
    )

    assert resolution.outcome == "reject"
    assert resolution.canonical_subject is None


def test_alias_registry_is_versioned() -> None:
    assert DEFAULT_SUBJECT_ALIASES.version == "1"
