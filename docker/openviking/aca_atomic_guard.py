"""Fail closed before OpenViking applies an ACA extraction batch.

This enforces the machine-checkable part of one fact per memory file. It cannot
prove that a natural-language value contains only one semantic proposition.
"""

from __future__ import annotations

import re
from typing import Any

ACA_TYPES = frozenset({"user", "feedback", "project", "reference"})
_PEER_PATH = re.compile(
    r"^viking://(?:user/[^/]+|~)/peers/(aca_[a-z2-7]{26})/"
    r"memories/(user|feedback|project|reference)/([a-z0-9_]{3,100})\.md$"
)
_FACT_KEY = re.compile(r"^[a-z0-9_]{3,100}$")
_BULLET = re.compile(r"(?m)^\s*(?:[-*+]\s|\d+[.)]\s)")


def validate_memory_operations(operations: Any, _ctx: Any, isolation_handler: Any) -> None:
    """Validate the whole plan before the first upsert or delete runs."""
    if not operations.upsert_operations and not operations.delete_file_contents:
        return
    if isolation_handler is None:
        raise ValueError("ACA extraction requires a peer isolation handler")
    allowed_peers = set(isolation_handler.get_read_scope().peer_ids)
    if not allowed_peers:
        raise ValueError("ACA extraction requires an authorized project peer")
    seen_uris: set[str] = set()
    for operation in operations.upsert_operations:
        kind = operation.memory_type
        if kind not in ACA_TYPES:
            raise ValueError(f"ACA extraction rejected memory type {kind!r}")
        if len(operation.uris) != 1:
            raise ValueError("ACA atomic memory must resolve to exactly one URI")
        uri = operation.uris[0]
        match = _PEER_PATH.fullmatch(uri)
        if (
            not match or match.group(1) not in allowed_peers
            or match.group(2) != kind
        ):
            raise ValueError(f"ACA extraction URI is outside the project peer scope: {uri}")
        if uri in seen_uris:
            raise ValueError(f"ACA extraction contains multiple writes to one fact: {uri}")
        seen_uris.add(uri)
        fields = operation.memory_fields
        if not isinstance(fields, dict):
            raise ValueError("ACA extraction fields must be an object")
        for name in ("fact_key", "subject", "attribute", "value"):
            value = fields.get(name)
            if operation.old_memory_file_content is None or value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"ACA extraction requires one nonempty {name}")
        fact_key = fields.get("fact_key")
        if fact_key is not None and not _FACT_KEY.fullmatch(fact_key):
            raise ValueError("ACA fact_key must be a short snake_case identifier")
        if fact_key is not None and fact_key != match.group(3):
            raise ValueError("ACA fact_key must match the target filename")
        for name in ("subject", "attribute", "value", "conditions", "source_ref"):
            value = fields.get(name)
            if value is None:
                continue
            if not isinstance(value, str) or len(value) > 2000:
                raise ValueError(f"ACA extraction has invalid {name}")
            if name in {"subject", "attribute", "value"} and ("\n" in value or _BULLET.search(value)):
                raise ValueError(f"ACA extraction {name} contains multiple lines or bullets")
        if kind == "reference" and operation.old_memory_file_content is None:
            if not str(fields.get("source_ref") or "").strip():
                raise ValueError("ACA reference memory requires a source_ref")

    for old_file in operations.delete_file_contents:
        uri = str(old_file.uri or "")
        match = _PEER_PATH.fullmatch(uri)
        if not match or match.group(1) not in allowed_peers:
            raise ValueError(f"ACA extraction delete outside the project peer scope: {uri}")
