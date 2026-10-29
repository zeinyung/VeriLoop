"""长期记忆 keyed 身份的确定性 Subject Resolver。"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from agent.memory.models import IdentityMode, MemoryCandidate

SubjectOutcome: TypeAlias = Literal["resolved", "episodic", "review", "reject"]

_KEYED_KINDS = frozenset({"preference", "project_config", "decision"})
_EPISODIC_KINDS = frozenset({"lesson", "failure"})
_NAMESPACES = frozenset({"preference", "project_config", "decision", "fact"})
_RESERVED_SEGMENTS = frozenset(
    {
        "canonical_subject",
        "evidence_event_ids",
        "identity_mode",
        "project",
        "run_id",
        "source",
        "status",
        "supersedes_id",
    }
)
_SEGMENT = re.compile(r"^[a-z][a-z0-9_]*$")
_EPHEMERAL_SEGMENT = re.compile(r"^(?:(?:run|session|task)_)?[0-9a-f]{8,}$")
_SEPARATORS = re.compile(r"[\s-]+")
_UNDERSCORES = re.compile(r"_+")
_MAX_SUBJECT_LENGTH = 160
_MAX_SEGMENT_LENGTH = 48


@dataclass(frozen=True, slots=True)
class SubjectAliasRegistry:
    """版本化的完整 subject 别名表；多个目标表示别名有歧义。"""

    version: str
    aliases: Mapping[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class SubjectResolution:
    """Resolver 的机器可判定结果。"""

    outcome: SubjectOutcome
    identity_mode: IdentityMode | None
    canonical_subject: str | None
    reason: str


DEFAULT_SUBJECT_ALIASES = SubjectAliasRegistry(
    version="1",
    aliases={
        "preference.test.output_verbosity": ("preference.testing.output_verbosity",),
        "preference.tests.output_verbosity": ("preference.testing.output_verbosity",),
        "preference.testing.verbosity": ("preference.testing.output_verbosity",),
        "preference.test_output": ("preference.testing.output_verbosity",),
        "project_config.testing.framework": ("project_config.test.framework",),
        "project_config.tests.framework": ("project_config.test.framework",),
        "project_config.test.test_framework": ("project_config.test.framework",),
        "project_config.test_framework": ("project_config.test.framework",),
        "decision.db.primary": ("decision.database.primary",),
        "decision.primary_database": ("decision.database.primary",),
        "fact.python.version": ("fact.runtime.python_version",),
    },
)


class SubjectResolver:
    """把可信结构字段和受限提示解析为稳定、可读的点分 subject。"""

    def __init__(self, registry: SubjectAliasRegistry = DEFAULT_SUBJECT_ALIASES) -> None:
        self.registry = registry

    def resolve(
        self,
        candidate: MemoryCandidate,
        *,
        explicit_subject: str | None = None,
        existing_subjects: Sequence[str] = (),
    ) -> SubjectResolution:
        """解析身份；existing_subjects 必须已限定为同项目、同 kind。"""
        if candidate.kind in _EPISODIC_KINDS:
            return SubjectResolution("episodic", "episodic", None, "episodic_kind")

        namespace = candidate.kind
        if namespace not in _NAMESPACES:
            return SubjectResolution("reject", None, None, "unsupported_kind")

        key: str | None
        source: Literal["explicit", "structured", "hint", "none"]
        if explicit_subject is not None:
            key = _normalise_path(explicit_subject)
            source = "explicit"
            if key is None:
                return SubjectResolution("reject", None, None, "invalid_subject_format")
            key = self._qualify_registered_alias(key, namespace)
            if not key.startswith(f"{namespace}."):
                return SubjectResolution("reject", None, None, "namespace_mismatch")
        elif candidate.target is not None or candidate.attribute is not None:
            source = "structured"
            target = _normalise_component(candidate.target)
            attribute = _normalise_component(candidate.attribute)
            if target is None or attribute is None:
                return SubjectResolution("review", None, None, "incomplete_structure")
            key = f"{namespace}.{target}.{attribute}"
        elif candidate.subject_hint is not None:
            key = _normalise_path(candidate.subject_hint)
            source = "hint"
            if key is None:
                return SubjectResolution("review", None, None, "invalid_subject_hint")
            key = self._qualify_registered_alias(key, namespace)
            if not key.startswith(f"{namespace}."):
                return SubjectResolution("review", None, None, "unregistered_subject_hint")
        else:
            key = None
            source = "none"

        if key is None:
            if candidate.kind == "fact":
                return SubjectResolution("episodic", "episodic", None, "fact_without_key")
            if candidate.kind in _KEYED_KINDS:
                return SubjectResolution("review", None, None, "key_required")
            return SubjectResolution("reject", None, None, "unsupported_kind")

        targets = self.registry.aliases.get(key, (key,))
        if len(targets) != 1:
            return SubjectResolution("review", None, None, "ambiguous_alias")
        canonical = targets[0]
        if not _is_valid_canonical_subject(canonical, namespace):
            return SubjectResolution("reject", None, None, "invalid_canonical_subject")

        matches = self._existing_matches(canonical, existing_subjects, namespace)
        if len(matches) > 1:
            return SubjectResolution("review", None, None, "ambiguous_existing_subject")
        if source == "hint" and key not in self.registry.aliases and not matches:
            return SubjectResolution("review", None, None, "unregistered_subject_hint")

        reason = "existing_subject" if matches else f"{source}_subject"
        return SubjectResolution("resolved", "keyed", canonical, reason)

    def _qualify_registered_alias(self, key: str, namespace: str) -> str:
        if key.startswith(f"{namespace}."):
            return key
        qualified = f"{namespace}.{key}"
        if qualified in self.registry.aliases:
            return qualified
        return key

    def _existing_matches(
        self,
        canonical: str,
        existing_subjects: Sequence[str],
        namespace: str,
    ) -> set[str]:
        matches: set[str] = set()
        for existing in existing_subjects:
            key = _normalise_path(existing)
            if key is None or not key.startswith(f"{namespace}."):
                continue
            targets = self.registry.aliases.get(key, (key,))
            if canonical in targets:
                matches.add(key)
        return matches


def _normalise_component(value: str | None) -> str | None:
    if value is None or "." in value or "/" in value or "\\" in value:
        return None
    component = _UNDERSCORES.sub("_", _SEPARATORS.sub("_", value.strip().lower())).strip("_")
    if not component or not _SEGMENT.fullmatch(component):
        return None
    return component


def _normalise_path(value: str) -> str | None:
    if "/" in value or "\\" in value:
        return None
    components = [_normalise_component(part) for part in value.strip().split(".")]
    if not components or any(component is None for component in components):
        return None
    return ".".join(component for component in components if component is not None)


def _is_valid_canonical_subject(subject: str, namespace: str) -> bool:
    if len(subject) > _MAX_SUBJECT_LENGTH:
        return False
    segments = subject.split(".")
    if len(segments) < 3 or segments[0] != namespace:
        return False
    for segment in segments[1:]:
        if (
            len(segment) > _MAX_SEGMENT_LENGTH
            or not _SEGMENT.fullmatch(segment)
            or segment in _RESERVED_SEGMENTS
            or _EPHEMERAL_SEGMENT.fullmatch(segment)
        ):
            return False
    return True
