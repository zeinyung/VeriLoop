"""长期记忆事实模型：四类 type、三态 status、受控 URI。

设计稿 §5 与 M1 详情规定的字段在这里落地：程序生成 `id/scope_id/version/status/
source/时间`，LLM 只提议 `type/description/content/why/how_to_apply`。一条 Markdown
文件代表一条原子事实，权威副本只存在 OpenViking。
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

FACT_SCHEMA_VERSION = 1

FactType = Literal["user", "feedback", "project", "reference"]
FactStatus = Literal["active", "needs_review", "superseded"]
SourceKind = Literal["user_message", "tool_observation", "document", "inference"]

FACT_TYPES: tuple[FactType, ...] = ("user", "feedback", "project", "reference")
FACT_STATUSES: tuple[FactStatus, ...] = ("active", "needs_review", "superseded")
SOURCE_KINDS: tuple[SourceKind, ...] = (
    "user_message",
    "tool_observation",
    "document",
    "inference",
)

#: 允许注入上下文的状态；`needs_review` 与 `superseded` 一律不注入。
INJECTABLE_STATUSES: frozenset[str] = frozenset({"active"})

FACT_ID_PATTERN = re.compile(r"^mem_[0-9a-f]{32}$")
SCOPE_KEY_PATTERN = re.compile(r"^[a-z2-7]{26}$")
MEMORY_ROOT = "viking://~/memories/aca"
_WHY_PREFIX = "Why: "
_APPLY_PREFIX = "How to apply: "

class FactSchemaError(ValueError):
    """事实文件不符合 schema，或与其 URI 不一致。"""


# --- 作用域与 URI ---------------------------------------------------------
def scope_key(identity: str) -> str:
    """`base32(sha256(identity))[:26]`；不让本机路径直接进入 URI。"""
    normalized = " ".join((identity or "").split())
    if not normalized:
        raise ValueError("scope identity must not be blank")
    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    return base64.b32encode(digest).decode("ascii").lower()[:26]


def project_root(project_key: str) -> str:
    _require_scope_key(project_key)
    return f"{MEMORY_ROOT}/projects/{project_key}"


def scope_root(*, project_key: str) -> str:
    """Return the project memory root; user isolation belongs to OpenViking identity."""
    return project_root(project_key)


def scope_id(*, project_key: str) -> str:
    return f"proj_{project_key}"


def fact_uri(
    memory_id: str,
    *,
    project_key: str,
) -> str:
    _require_memory_id(memory_id)
    return f"{scope_root(project_key=project_key)}/facts/{memory_id}.md"


def uri_matches_scope(uri: str, *, memory_id: str, project_key: str) -> bool:
    return uri == fact_uri(memory_id, project_key=project_key)


def _require_scope_key(value: str) -> None:
    if not value or not SCOPE_KEY_PATTERN.match(value):
        raise ValueError(f"invalid scope key: {value!r}")


def _require_memory_id(value: str) -> None:
    if not value or not FACT_ID_PATTERN.match(value):
        raise ValueError(f"invalid memory id: {value!r}")


# --- 事实模型 -------------------------------------------------------------
class FactSource(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: SourceKind
    ref: str = Field(min_length=1, max_length=400)


class FactMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: FactType
    scope_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    status: FactStatus
    source: FactSource
    created_at: str = Field(min_length=20, max_length=40)
    updated_at: str = Field(min_length=20, max_length=40)


class MemoryFact(BaseModel):
    """一条原子事实；字段与 M1 详情 §5.3 一一对应。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: int = Field(default=FACT_SCHEMA_VERSION, ge=1, le=FACT_SCHEMA_VERSION)
    id: str
    description: str = Field(min_length=1, max_length=400)
    metadata: FactMetadata
    content: str = Field(min_length=1, max_length=8_000)
    why: str | None = Field(default=None, max_length=2_000)
    how_to_apply: str | None = Field(default=None, max_length=2_000)

    @field_validator("id")
    @classmethod
    def _known_id(cls, value: str) -> str:
        if not FACT_ID_PATTERN.match(value):
            raise ValueError("memory id must be mem_ followed by 32 lowercase hex chars")
        return value

    # --- 渲染与解析 ---------------------------------------------------
    def render(self) -> str:
        front = {
            "schema_version": self.schema_version,
            "id": self.id,
            "description": self.description,
            "metadata": {
                "type": self.metadata.type,
                "scope_id": self.metadata.scope_id,
                "version": self.metadata.version,
                "status": self.metadata.status,
                "source": {
                    "kind": self.metadata.source.kind,
                    "ref": self.metadata.source.ref,
                },
                "created_at": self.metadata.created_at,
                "updated_at": self.metadata.updated_at,
            },
        }
        block = yaml.safe_dump(
            front, allow_unicode=True, sort_keys=False, default_flow_style=False
        ).strip()
        body = [self.content.strip()]
        if self.why:
            body.append(f"{_WHY_PREFIX}{self.why.strip()}")
        if self.how_to_apply:
            body.append(f"{_APPLY_PREFIX}{self.how_to_apply.strip()}")
        return f"---\n{block}\n---\n\n" + "\n\n".join(body) + "\n"

    @property
    def injectable(self) -> bool:
        return self.metadata.status in INJECTABLE_STATUSES


def parse_fact(text: str, *, expected_uri: str | None = None) -> MemoryFact:
    """严格解析事实文件；任何结构性偏差都抛 `FactSchemaError`。"""
    front, body = _split_frontmatter(text)
    try:
        raw = yaml.safe_load(front)
    except yaml.YAMLError as exc:
        raise FactSchemaError(f"frontmatter is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise FactSchemaError("frontmatter must be a mapping")

    content, why, how = _split_body(body)
    payload = {**raw, "content": content, "why": why, "how_to_apply": how}
    try:
        fact = MemoryFact.model_validate(payload)
    except ValidationError as exc:
        raise FactSchemaError(f"fact does not match schema: {_issues(exc)}") from exc

    if expected_uri is not None:
        expected_id = expected_uri.rsplit("/", 1)[-1].removesuffix(".md")
        if fact.id != expected_id:
            raise FactSchemaError(
                f"fact id {fact.id!r} does not match its URI {expected_uri!r}"
            )
    _require_scope_key(_scope_key_of(fact.metadata.scope_id))
    return fact


def _scope_key_of(scope_value: str) -> str:
    for prefix in ("proj_", "user_"):
        if scope_value.startswith(prefix):
            return scope_value[len(prefix) :]
    raise FactSchemaError(f"scope_id must start with proj_ or user_: {scope_value!r}")


def _split_frontmatter(text: str) -> tuple[str, str]:
    normalized = text.replace("\r\n", "\n").lstrip("\ufeff")
    if not normalized.startswith("---\n"):
        raise FactSchemaError("fact file must start with a YAML frontmatter block")
    end = normalized.find("\n---", 4)
    if end < 0:
        raise FactSchemaError("fact file frontmatter is not closed with ---")
    front = normalized[4:end]
    body = normalized[end + 4 :].lstrip("\n")
    return front, body


def _split_body(body: str) -> tuple[str, str | None, str | None]:
    content_lines: list[str] = []
    why: str | None = None
    how: str | None = None
    for line in body.split("\n"):
        if line.startswith(_WHY_PREFIX):
            why = line[len(_WHY_PREFIX) :].strip() or None
            continue
        if line.startswith(_APPLY_PREFIX):
            how = line[len(_APPLY_PREFIX) :].strip() or None
            continue
        content_lines.append(line)
    content = "\n".join(content_lines).strip()
    if not content:
        raise FactSchemaError("fact body must not be empty")
    return content, why, how


def _issues(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors(include_url=False)[:6]:
        location = ".".join(str(part) for part in item["loc"]) or "fact"
        parts.append(f"{location}: {item['msg']}")
    return "; ".join(parts)


# --- 候选（M5）：LLM 只能产这些字段 -------------------------------------
class FactCandidate(BaseModel):
    """四条候选字段契约；scope/ID/版本/状态/时间一律由程序生成。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    type: FactType
    description: str = Field(min_length=1, max_length=400)
    content: str = Field(min_length=1, max_length=4_000)
    why: str | None = Field(default=None, max_length=2_000)
    how_to_apply: str | None = Field(default=None, max_length=2_000)
    evidence_refs: list[str] = Field(min_length=1, max_length=8)

    @field_validator("evidence_refs")
    @classmethod
    def _unique_refs(cls, value: list[str]) -> list[str]:
        if any(not ref.strip() for ref in value):
            raise ValueError("evidence_refs must not contain blank ids")
        if len(set(value)) != len(value):
            raise ValueError("evidence_refs must not repeat the same event id")
        return value


class FactExtractionOutput(BaseModel):
    """一次结构化提取的候选集合；空集合是合法结果，不等价于失败。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    candidates: list[FactCandidate] = Field(default_factory=list, max_length=12)


FACT_CANDIDATE_SCHEMA_VERSION = "2"


def make_fact_candidate_id(job_id: str, index: int, candidate: FactCandidate) -> str:
    """批次、序号与规范化候选共同决定候选 ID；重放得到同一 ID。"""
    body = json.dumps(
        candidate.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(f"{job_id}\0{index}\0{body}".encode()).hexdigest()
    return f"cand_{digest[:32]}"


# --- 构造 -----------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_memory_id() -> str:
    import uuid

    return f"mem_{uuid.uuid4().hex}"


def build_fact(
    *,
    memory_id: str,
    description: str,
    content: str,
    fact_type: FactType,
    scope_id_value: str,
    version: int,
    status: FactStatus,
    source_kind: SourceKind,
    source_ref: str,
    why: str | None = None,
    how_to_apply: str | None = None,
    created_at: str | None = None,
    updated_at: str | None = None,
) -> MemoryFact:
    timestamp = utc_now()
    return MemoryFact.model_validate(
        {
            "schema_version": FACT_SCHEMA_VERSION,
            "id": memory_id,
            "description": description.strip(),
            "metadata": {
                "type": fact_type,
                "scope_id": scope_id_value,
                "version": version,
                "status": status,
                "source": {"kind": source_kind, "ref": source_ref},
                "created_at": created_at or timestamp,
                "updated_at": updated_at or timestamp,
            },
            "content": content.strip(),
            "why": why.strip() if why else None,
            "how_to_apply": how_to_apply.strip() if how_to_apply else None,
        }
    )
