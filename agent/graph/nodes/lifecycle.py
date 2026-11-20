"""运行生命周期节点：初始化运行状态，以及把程序终止原因落入最终状态。"""

from __future__ import annotations

import json
import time

from agent.graph.nodes.common import Deps
from agent.graph.nodes.recovery import terminal_reason
from agent.graph.state import AgentState, note
from agent.types import RunStatus


class LifecycleNodes:
    def __init__(self, deps: Deps) -> None:
        self.d = deps

    def start(self, state: AgentState) -> AgentState:
        updates = AgentState(
            deadline_at=(
                state.get("deadline_at")
                if state.get("deadline_at") is not None
                else time.time() + self.d.settings.task_timeout
            )
        )
        watcher = self.d.ctx.scratch.get("workspace_watcher")
        if watcher is not None and not state.get("digest_history"):
            updates["workspace_version"] = watcher.workspace_version
            updates["workspace_digest"] = watcher.workspace_digest
            updates["initial_workspace_files"] = dict(watcher.snapshot.digests)
            updates["workspace_files"] = dict(watcher.snapshot.digests)
            updates["digest_history"] = [watcher.workspace_digest]
        return updates

    def halt(self, state: AgentState) -> AgentState:
        reason = terminal_reason(state, self.d.settings) or state.get(
            "program_stop_reason"
        )
        reason = reason or "the run was stopped"
        stalled = reason.startswith(("condition A:", "condition B:"))
        error = reason
        if stalled:
            completion = state.get("completion")
            conclusion = completion.status if completion else "unverified"
            error = (
                f"{conclusion}: missing_checks="
                f"{json.dumps(completion.missing_checks if completion else [])}; "
                f"invalid_checks={json.dumps(completion.invalid_checks if completion else [])}; "
                f"{reason}"
            )
        return AgentState(
            error=error,
            status=RunStatus.FAILED if stalled else RunStatus.ABORTED,
            program_stop_reason=reason,
            recovery_decision=None,
            history=note(state, f"halted: {reason}"),
        )
