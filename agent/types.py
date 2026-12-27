"""循环、工具、API 与评测框架共享的领域模型。

这里刻意使用普通 Pydantic 模型：它们可以直接序列化到追踪文件，
并通过 WebSocket 推送到仪表盘。
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent.checks import CheckOutcome


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class RunStatus(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    ACTING = "acting"
    OBSERVING = "observing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.ABORTED}


class StepStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


class Step(BaseModel):
    id: str = Field(default_factory=lambda: new_id("step"))
    description: str
    rationale: str = ""
    expected_tool: str | None = None
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    notes: str = ""


class Plan(BaseModel):
    goal: str
    verification_intent: Literal["read_only", "execute"] = "execute"
    steps: list[Step] = Field(default_factory=list)
    revision: int = 0
    assumptions: list[str] = Field(default_factory=list)

    @property
    def current(self) -> Step | None:
        for step in self.steps:
            if step.status in (StepStatus.PENDING, StepStatus.ACTIVE):
                return step
        return None

    @property
    def complete(self) -> bool:
        return all(s.status in (StepStatus.DONE, StepStatus.SKIPPED) for s in self.steps)

    def progress(self) -> tuple[int, int]:
        done = sum(1 for s in self.steps if s.status is StepStatus.DONE)
        return done, len(self.steps)


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: new_id("call"))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


Recoverability = Literal["change_arguments", "retry_same", "change_approach", "stop"]


class ToolFailure(BaseModel):
    """Safe, machine-readable description of a failed tool invocation."""

    error_type: str
    failure_digest: str
    recoverability: Recoverability
    source: str
    execution_attempted: bool
    counts_toward_streak: bool = True


TOOL_MESSAGE_CHARS = 4000


class ToolResult(BaseModel):
    call_id: str
    tool: str
    ok: bool
    content: str = ""
    error: str | None = None
    duration_ms: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    failure: ToolFailure | None = None

    def truncated(self, limit: int = TOOL_MESSAGE_CHARS) -> str:
        body = self.content if self.ok else (self.error or "unknown error")
        if len(body) <= limit:
            return body
        head = body[: limit - 400]
        tail = body[-360:]
        return f"{head}\n... [{len(body) - limit} chars elided] ...\n{tail}"


class FailureRecord(BaseModel):
    """One bounded, digest-only entry in the tool failure history."""

    tool: str
    tool_family: str
    attempt_digest: str
    failure_digest: str
    error_type: str
    recoverability: Recoverability
    plan_revision: int
    step_id: str | None
    recovery_epoch: int
    workspace_version: int
    iteration: int
    execution_attempted: bool


class FailureStreak(BaseModel):
    """Current consecutive sequence for one tool family and strategy scope."""

    tool_family: str
    last_tool: str
    last_attempt_digest: str
    attempt_count: int = Field(default=0, ge=0)
    last_failure_digest: str
    root_count: int = Field(default=0, ge=0)
    error_type: str
    recoverability: Recoverability


class RecoveryWindow(BaseModel):
    """Finite authorization granted after one recovery decision."""

    trigger_key: str
    decision: Literal["retry", "adjust", "replan"]
    recovery_epoch: int
    baseline_tool_family: str
    baseline_attempt_digest: str
    baseline_failure_digest: str
    allow_same_attempt: bool
    corrections_remaining: int = Field(ge=0)
    executions_remaining: int = Field(ge=0)
    opened_iteration: int = Field(ge=0)
    exhausted: bool = False


class ExecutionResult(BaseModel):
    """命令执行的原始结构化结果，尚未解释为验证证据。"""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    oom: bool = False
    blocked_reason: str | None = None
    duration_ms: int = Field(default=0, ge=0)
    backend: str = "local"


class Verdict(str, Enum):
    CONTINUE = "continue"
    REPLAN = "replan"
    FINISH = "finish"
    GIVE_UP = "give_up"


class Observation(BaseModel):
    """工具结果返回后，观察节点得出的结论。"""

    step_id: str | None = None
    summary: str
    verdict: Verdict = Verdict.CONTINUE
    step_satisfied: bool = False
    evidence: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    id: str
    source: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    def citation(self) -> str:
        loc = self.metadata.get("lines")
        return f"{self.source}:{loc}" if loc else self.source


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    requests: int = 0
    usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            requests=self.requests + other.requests,
            usd=round(self.usd + other.usd, 6),
        )


class RunResult(BaseModel):
    requested_strategy: str = "legacy"
    active_strategy: str | None = "legacy"
    strategy_switch_count: int = 0
    strategy_reason: str = "manual"
    run_id: str
    task: str
    status: RunStatus
    completion_status: Literal["verified", "executed_only", "unverified"] = "unverified"
    summary: str = ""
    iterations: int = 0
    plan: Plan | None = None
    usage: Usage = Field(default_factory=Usage)
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    checklist: list[CheckOutcome] = Field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return round(max(0.0, self.finished_at - self.started_at), 3)
