"""LocalBackend：显式选择的本地执行路径（无 Docker 时的开发与 CI 路径）。

不复制 subprocess 逻辑：`shell.run_local_process` 是唯一的宿主机执行核心，
LocalBackend 在 `execute` 里延迟导入并复用它（延迟导入避免 shell ↔ sandbox 循环）。

使用 LocalBackend 时结果、trace 与报告都必须标注 `sandbox=local`；Docker 不可用时
默认是失败并提示，而不是静默退回这里。
"""

from __future__ import annotations

import logging
from pathlib import Path

from agent.sandbox.base import ExecutionRequest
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
        # 延迟导入：shell 顶层会导入本模块，避免循环导入。
        from agent.tools.shell import run_local_process

        root = Path(req.cwd).resolve() if req.cwd else (self._root or Path.cwd())
        result = run_local_process(list(req.argv), root, float(req.timeout_s))
        if req.network:
            log.debug("local backend ignores network=True; it cannot enforce isolation")
        return result
