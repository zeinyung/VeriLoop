"""长期记忆候选与写入治理的共享数据契约。"""

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

MEMORY_CANDIDATE_SCHEMA_VERSION = "1"

MemoryKind: TypeAlias = Literal[
    "preference",
    "project_config",
    "decision",
    "fact",
    "lesson",
    "failure",
]
IdentityMode: TypeAlias = Literal["keyed", "episodic"]
GateDecision: TypeAlias = Literal[
    "admit",
    "duplicate",
    "supersede_pending",
    "review",
    "reject",
]
MemoryStability: TypeAlias = Literal["stable", "volatile"]


class MemoryContract(BaseModel):
    """禁止额外字段和隐式类型转换的记忆契约基类。"""

    model_config = ConfigDict(extra="forbid", strict=True)


class MemoryCandidate(MemoryContract):
    """模型或可信入口提出的业务候选，不包含任何治理字段。"""

    kind: MemoryKind
    statement: str
    subject_hint: str | None = None
    target: str | None = None
    attribute: str | None = None
    value: str | None = None
    problem_signature: str | None = None
    action: str | None = None
    outcome: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    evidence_event_ids: list[str] = Field(min_length=1)
    source_path: str | None = None
    stability: MemoryStability | None = None


class MemoryExtractionOutput(MemoryContract):
    """一次结构化提取调用返回的有界候选集合。"""

    candidates: list[MemoryCandidate] = Field(default_factory=list, max_length=12)
