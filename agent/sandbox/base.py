"""执行后端契约。

`run_command` / `run_python` / `run_tests` 最终都应构造 `ExecutionRequest` 交给某个
`SandboxBackend`，由后端决定命令在哪里、以什么权限执行。`ExecutionResult` 是 V 的
证据来源：`backend` 字段必须如实标注 `local` 或 `docker`，指标与报告按它分组。
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from agent.types import ExecutionResult


class ExecutionRequest(BaseModel):
    """一次命令执行的完整请求；`network` 为 False 时后端不得联网。"""

    argv: list[str] = Field(min_length=1)
    cwd: str | None = None
    timeout_s: int = Field(default=120, gt=0)
    env: dict[str, str] = Field(default_factory=dict)
    network: bool = False


@runtime_checkable
class SandboxBackend(Protocol):
    """执行后端的公共契约：启动工作区、执行请求、停止。"""

    name: str

    def start(self, workspace: Path) -> None: ...

    def execute(self, req: ExecutionRequest) -> ExecutionResult: ...

    def stop(self) -> None: ...
