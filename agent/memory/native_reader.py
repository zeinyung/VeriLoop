"""Read ACA custom-schema memories produced by OpenViking session extraction."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

from agent.memory.facts import (
    FACT_TYPES,
    FactSchemaError,
    FactType,
    MemoryFact,
    SourceKind,
    build_fact,
)

if TYPE_CHECKING:
    from agent.memory.openviking_backend import FactScope

_FIELDS = re.compile(r"\n\n<!-- MEMORY_FIELDS\s*\n(.*?)\n-->\s*$", re.DOTALL)
_NATIVE_PATH = re.compile(
    r"/peers/(aca_[a-z2-7]{26})/memories/(user|feedback|project|reference)/([^/]+)\.md$"
)


def native_roots(scope: FactScope) -> list[str]:
    peer = f"aca_{scope.key}"
    return [f"viking://~/peers/{peer}/memories/{kind}" for kind in FACT_TYPES]


def native_id(uri: str) -> str:
    return "mem_" + hashlib.sha256(uri.encode("utf-8")).hexdigest()[:32]


def parse_native_fact(text: str, *, uri: str, scope: FactScope) -> MemoryFact:
    path = _NATIVE_PATH.search(uri)
    if path is None or path.group(1) != f"aca_{scope.key}":
        raise FactSchemaError("native memory URI is outside the requested project")
    match = _FIELDS.search(text)
    if match is None:
        raise FactSchemaError("native memory is missing MEMORY_FIELDS")
    try:
        fields = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise FactSchemaError("native memory has malformed MEMORY_FIELDS") from exc
    if not isinstance(fields, dict) or fields.get("memory_type") != path.group(2):
        raise FactSchemaError("native memory type does not match its URI")
    if fields.get("fact_key") != path.group(3):
        raise FactSchemaError("native memory key does not match its URI")
    for name in ("subject", "attribute", "value"):
        if not isinstance(fields.get(name), str) or not fields[name].strip():
            raise FactSchemaError(f"native memory is missing {name}")
    body = text[:match.start()].strip()
    if not body or len(body) > 8000:
        raise FactSchemaError("native memory body is empty or too long")
    version = fields.get("version", 1)
    if not isinstance(version, int) or version < 1:
        raise FactSchemaError("native memory has invalid version")
    # _NATIVE_PATH restricts this capture to the four FactType literals.
    kind = cast(FactType, path.group(2))
    source_kind: SourceKind = "user_message" if kind in {"user", "feedback"} else (
        "document" if kind == "reference" else "tool_observation"
    )
    source_ref = str(fields.get("source_ref") or "native-session")[:400]
    created_at = fields.get("created_at")
    updated_at = fields.get("updated_at")
    return build_fact(
        memory_id=native_id(uri),
        description=f"{fields['subject']} · {fields['attribute']}",
        content=body,
        fact_type=kind,
        scope_id_value=scope.scope_id,
        version=version,
        status="active",
        source_kind=source_kind,
        source_ref=source_ref,
        created_at=created_at if isinstance(created_at, str) and len(created_at) >= 20 else None,
        updated_at=updated_at if isinstance(updated_at, str) and len(updated_at) >= 20 else None,
    )


def native_uri_for_id(
    memory_id: str, *, scope: FactScope, uris: Sequence[str]
) -> str | None:
    """Resolve an opaque native ID from a scoped listing, never from model text."""
    for uri in uris:
        path = _NATIVE_PATH.search(uri)
        if path is not None and path.group(1) == f"aca_{scope.key}" and native_id(uri) == memory_id:
            return uri
    return None
