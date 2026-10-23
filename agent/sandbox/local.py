"""LocalBackend：显式选择的本地执行路径（无 Docker 时的开发与 CI 路径）。

不复制 subprocess 逻辑：直接复用 `agent.tools.shell._execute_result` 的工作目录、
环境隔离（清掉模型 API Key）与超时回收语义，返回同一份 `ExecutionResult`。
使用 LocalBackend 时结果、trace 与报告都必须标注 `sandbox=local`；Docker 不可用时
默认是失败并提示，而不是静默退回这里。
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from agent.sandbox.base import ExecutionRequest
from agent.tools.shell import _execute_result
from agent.types import ExecutionResult

log = logging.getLogger(__name__)


class LocalBackend:
    """在宿主机上执行命令；接口与 DockerBackend 相同。"""

    name = "local"

    def __init__(self) -> None:
        self._root: Path | None = None

    def start(self, workspace: Path) -> None:
        self._root = Path(workspace).resolve()

    def stop(self) -> None:
        self._root = None

    def execute(self, req: ExecutionRequest) -> ExecutionResult:
        root = Path(req.cwd).resolve() if req.cwd else (self._root or Path.cwd())
        # `_execute_result` 只读取 ctx.workspace.root；用轻量对象复用同一份执行逻辑。
        ctx = SimpleNamespace(workspace=SimpleNamespace(root=root))
        result = _execute_result(list(req.argv), ctx, float(req.timeout_s))
        if req.network:
            log.debug("local backend ignores network=True; it cannot enforce isolation")
        return result
