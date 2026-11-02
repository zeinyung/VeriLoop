"""长期记忆事实模型：四类 type、三态 status、受控 URI。

设计稿 §5 与 M1 详情规定的字段在这里落地：程序生成 `id/scope_id/version/status/
source/时间`，LLM 只提议 `type/description/content/why/how_to_apply`。一条 Markdown
文件代表一条原子事实，权威副本只存在 OpenViking。

与仓库原有 6 kind / pending-active 模型的差异 **不做静默映射**：`LEGACY_KIND_RULES`
把每个旧 kind 显式映射到一个 type 和一个迁移结论（是否必须人工复核），批次 C 的迁移
只按这张表执行，无法证明的记录留 `needs_review`。
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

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

_LEGACY_KIND_ALIASES = {
    "preference": "preference",
    "project_config": "project_config",
    "decision": "decision",
    "fact": "fact",
    "lesson": "lesson",
    "failure": "failure",
}


class FactSchemaError(ValueError):
    """事实文件不符合 schema，或与其 URI 不一致。"""


# --- 迁移规则 -------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LegacyKindRule:
    """旧 6 kind 到新 4 type 的显式映射结论。"""

    fact_type: FactType
    requires_review: bool
    reason: str


LEGACY_KIND_RULES: dict[str, LegacyKindRule] = {
    "preference": LegacyKindRule(
        "user",
        True,
        "preference 可能是用户信息，也可能是项目规则；只有语义复核后才能定 user 或 feedback",
    ),
    "project_config": LegacyKindRule(
        "project", False, "项目配置属于项目级约束，可直接映射"
    ),
    "decision": LegacyKindRule("project", False, "架构决策属于项目级事实，可直接映射"),
    "fact": LegacyKindRule(
        "project",
        True,
        "fact 可能是项目事实、用户信息或外部引用；无法证明时进入待复核",
    ),
    "lesson": LegacyKindRule(
        "project",
        True,
        "lesson 只在具备长期复用价值且有任务证据时保留，否则进入待复核",
    ),
    "failure": LegacyKindRule(
        "project",
        True,
        "failure 只在长期可复用且有真实任务证据时保留，否则进入待复核",
    ),
}

#: 旧状态到新状态的显式映射；`deleted` 只能变成墓碑，不产出事实文件。
LEGACY_STATUS_RULES: dict[str, tuple[str, str]] = {
    "active": ("active", "旧 active 记录保持 active"),
    "pending": ("needs_review", "未确认候选不能自动变成 active"),
    "rejected": ("needs_review", "被拒记录不自动激活，保留待复核"),
    "expired": ("needs_review", "过期记录不自动激活"),
    "archived": ("needs_review", "归档记录不自动激活"),
    "superseded": ("superseded", "已被替代的旧值保持 superseded"),
    "deleted": ("tombstone", "已删除记录只保留墓碑，不重建事实文件"),
}


@dataclass(frozen=True, slots=True)
class LegacyMigrationPlan:
    """一条旧记录的迁移结论，供迁移脚本与迁移报告使用。"""

    legacy_kind: str
    legacy_status: str
    fact_type: FactType | None
    fact_status: FactStatus | None
    requires_review: bool
    action: Literal["import", "tombstone", "skip"]
    reason: str


def plan_legacy_migration(*, legacy_kind: str, legacy_status: str) -> LegacyMigrationPlan:
    """把旧 `kind/status` 映射为迁移动作，不做静默字段转换。"""
    kind_rule = LEGACY_KIND_RULES.get(legacy_kind)
    if kind_rule is None:
        return LegacyMigrationPlan(
            legacy_kind,
            legacy_status,
            None,
            None,
            True,
            "skip",
            f"未知旧 kind {legacy_kind!r}，需要人工确认",
        )
    status_rule = LEGACY_STATUS_RULES.get(legacy_status)
    if status_rule is None:
        return LegacyMigrationPlan(
            legacy_kind,
            legacy_status,
            kind_rule.fact_type,
            "needs_review",
            True,
            "import",
            f"未知旧状态 {legacy_status!r}，只能以 needs_review 导入",
        )
    mapped_status, status_reason = status_rule
    if mapped_status == "tombstone":
        return LegacyMigrationPlan(
            legacy_kind,
            legacy_status,
            kind_rule.fact_type,
            None,
            False,
            "tombstone",
            status_reason,
        )
    requires_review = kind_rule.requires_review or mapped_status != "active"
    fact_status: FactStatus = "needs_review" if requires_review else "active"
    reason = f"{kind_rule.reason}；{status_reason}"
    return LegacyMigrationPlan(
        legacy_kind,
        legacy_status,
        kind_rule.fact_type,
        fact_status,
        requires_review,
        "import",
        reason,
    )


def legacy_kind_alias(kind: str) -> str:
    """旧 kind 的规范化别名；未知 kind 保持原样，交给迁移规则判定为 skip。"""
    return _LEGACY_KIND_ALIASES.get(kind, kind)


# --- 作用域与 URI ---------------------------------------------------------
def scope_key(identity: str) -> str:
    """`base32(sha256(identity))[:26]`；不让本机路径直接进入 URI。"""
    normalized = " ".join((identity or "").split())
    if not normalized:
        raise ValueError("scope identity must not be blank")
    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    return base64.b32encode(digest).decode("ascii").lower()[:26]


def user_root(user_key: str) -> str:
    _require_scope_key(user_key)
    return f"{MEMORY_ROOT}/users/{user_key}"


def project_root(project_key: str) -> str:
    _require_scope_key(project_key)
    return f"{MEMORY_ROOT}/projects/{project_key}"


def scope_root(*, project_key: str | None, user_key: str | None = None) -> str:
    """项目级优先；没有项目作用域时才落到用户级目录。"""
    if project_key:
        return project_root(project_key)
    if user_key:
        return user_root(user_key)
    raise ValueError("memory scope requires a project_key or a user_key")


def scope_id(*, project_key: str | None, user_key: str | None = None) -> str:
    return f"proj_{project_key}" if project_key else f"user_{user_key}"


def fact_uri(
    memory_id: str,
    *,
    project_key: str | None,
    user_key: str | None = None,
) -> str:
    _require_memory_id(memory_id)
    return f"{scope_root(project_key=project_key, user_key=user_key)}/facts/{memory_id}.md"


def uri_matches_scope(
    uri: str, *, memory_id: str, project_key: str | None, user_key: str | None = None
) -> bool:
    return uri == fact_uri(memory_id, project_key=project_key, user_key=user_key)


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
    last_verified_at: str | None = None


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
                "last_verified_at": self.metadata.last_verified_at,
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

    def as_record_metadata(self) -> dict[str, Any]:
        """转成后端记录元数据的稳定形状，供治理/召回按其既有键读取。"""
        return {
            "fact_type": self.metadata.type,
            "scope_id": self.metadata.scope_id,
            "version": self.metadata.version,
            "status": self.metadata.status,
            "source_kind": self.metadata.source.kind,
            "source": self.metadata.source.kind,
            "source_ref": self.metadata.source.ref,
            "created_at": self.metadata.created_at,
            "updated_at": self.metadata.updated_at,
            "last_verified_at": self.metadata.last_verified_at,
            "schema_version": self.schema_version,
            "description": self.description,
            "why": self.why,
            "how_to_apply": self.how_to_apply,
        }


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
    last_verified_at: str | None = None,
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
                "last_verified_at": last_verified_at,
            },
            "content": content.strip(),
            "why": why.strip() if why else None,
            "how_to_apply": how_to_apply.strip() if how_to_apply else None,
        }
    )
