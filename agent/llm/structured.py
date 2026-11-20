"""规划、观察与恢复裁决使用的严格结构化输出契约。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SummaryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
ReasonText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]


class StructuredOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PlanStepOutput(StructuredOutput):
    description: NonEmptyText
    rationale: str = ""
    expected_tool: str | None = None


class PlanOutput(StructuredOutput):
    verification_intent: Literal["read_only", "execute"] = "execute"
    assumptions: list[NonEmptyText] = Field(default_factory=list, max_length=8)
    steps: list[PlanStepOutput] = Field(min_length=1, max_length=8)


class ObservationOutput(StructuredOutput):
    summary: SummaryText
    step_satisfied: bool
    verdict: Literal["continue", "replan", "finish", "give_up"]
    evidence: list[str] = Field(default_factory=list, max_length=6)
    concerns: list[str] = Field(default_factory=list, max_length=6)


class RecoveryOutput(StructuredOutput):
    decision: Literal["continue", "retry", "adjust", "replan", "give_up"]
    reason: ReasonText
