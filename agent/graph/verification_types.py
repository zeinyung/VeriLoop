"""Trusted check, progress, and completion data contracts."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class CheckSpec(BaseModel):
    """由 harness 持有的检查声明；planner 来源只作提示，不进入完成门。"""

    check_id: str = Field(min_length=1)
    name: str
    tool: str
    command_template: list[str] = Field(min_length=1)
    source: Literal["repo_config", "task_meta", "planner", "user_confirmed"]
    required: bool = True
    protected_inputs: list[str] = Field(default_factory=list)
    coverage: list[str] = Field(default_factory=list)


class VerificationKind(str, Enum):
    TESTS = "tests"
    LINT = "lint"
    TYPECHECK = "typecheck"
    RUNTIME = "runtime"
    COMMAND = "command"


class VerificationResult(BaseModel):
    """实际执行的一份证据；status 必须由执行结果解析器明确给出。"""

    id: str = Field(min_length=1)
    check_id: str = Field(min_length=1)
    kind: VerificationKind
    command: list[str] = Field(min_length=1)
    exit_code: int
    status: Literal["passed", "failed", "invalid"]
    collected_count: int = Field(default=0, ge=0)
    executed_count: int = Field(default=0, ge=0)
    passed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    failure_signature: str = ""
    collected_tests: list[str] = Field(default_factory=list)
    passed_tests: list[str] = Field(default_factory=list)
    failed_tests: list[str] = Field(default_factory=list)
    covered_files: list[str] = Field(default_factory=list)
    coverage_evidence: Literal["runtime", "declared", "none"] = "none"
    agent_initiated: bool = True
    output_digest: str = ""
    files_digest: str = ""
    workspace_version: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)
    sandbox: str = "local"
    isolation: Literal["readonly", "degraded", "not_applicable"] = "not_applicable"
    protection_issues: list[str] = Field(default_factory=list)
    protection_notes: list[str] = Field(default_factory=list)
    produced_at: float = Field(ge=0, allow_inf_nan=False)


class ProgressSignal(BaseModel):
    """进展观测数据；不在模型中计算指纹、无进展或振荡。"""

    new_diagnostic_evidence: bool = False
    completed_step: bool = False  # Semantic display only.
    workspace_progress: bool = False
    first_self_test_pass: bool = False
    newly_passing_tests: int = Field(default=0, ge=0)
    repeated_failure_signature: bool = False
    oscillating_changes: bool = False
    read_only_progress: bool = False
    exploration: Literal["new","repeat","unknown","unrelated","none"] = "none"
    buffered: bool = False


class RecoveryDecision(str, Enum):
    CONTINUE = "continue"
    RETRY = "retry"
    ADJUST = "adjust"
    REPLAN = "replan"
    GIVE_UP = "give_up"  # 只供程序化终止条件使用，裁决模型不得自行产出。


class CompletionDecision(BaseModel):
    """完成门的结构化结论；模型自身不作完成判定。"""

    allowed: bool
    status: Literal["verified", "executed_only", "unverified"]
    reasons: list[str]
    evidence_ids: list[str]
    missing_checks: list[str] = Field(default_factory=list)
    unexecuted_submission_checks: list[str] = Field(default_factory=list)
    planner_only_checks: list[str] = Field(default_factory=list)
    invalid_checks: list[str] = Field(default_factory=list)
