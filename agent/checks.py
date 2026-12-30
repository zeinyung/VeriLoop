"""Run-level acceptance proposals shared by tools and graph state."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DeliveryKind = Literal["execute", "read_only"]


class TaskContract(BaseModel, frozen=True, extra="forbid"):
    """Trusted delivery floor. The run snapshot owns checks and the graph owns the task."""

    delivery_kind: DeliveryKind


class ProposedCheck(BaseModel):
    """Untrusted suggestion; never executable until separately confirmed."""

    requirement: str = Field(min_length=1)
    command: list[str] | None = None
    coverage: str = Field(min_length=1)
    review_required: bool = False

    @field_validator("requirement", "coverage")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("check text must not be blank")
        return value.strip()

    @field_validator("command")
    @classmethod
    def nonblank_argv(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and (not value or any(not arg or "\x00" in arg for arg in value)):
            raise ValueError("command must be nonempty argv without empty or NUL arguments")
        return value


class ReviewItem(BaseModel):
    requirement: str
    passed: bool
    evidence: str
    gap: Literal["violation","insufficient_evidence","missing_test"] | None = None


class ReviewVerdict(BaseModel):
    task_covered: bool
    items: list[ReviewItem]
    reason: str


class ReviewRecord(BaseModel):
    checklist_digest: str
    workspace_digest: str
    submission_digest: str
    verdict: ReviewVerdict


class CheckOutcome(BaseModel):
    requirement: str
    command: list[str] | None
    coverage: str
    command_status: Literal["passed", "failed", "not_run"] | None
    exit_code: int | None = None
    evidence_id: str | None = None
    review_status: Literal["passed", "failed", "not_run"] | None = None
    review_evidence: str | None = None
    unmet: bool


def checks_digest(run_id: str, checks: list[ProposedCheck]) -> str:
    """Bind a checklist to its run and exact ordered content."""
    payload = [check.model_dump(mode="json", exclude_defaults=True) for check in checks]
    encoded = json.dumps([run_id, payload], ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
