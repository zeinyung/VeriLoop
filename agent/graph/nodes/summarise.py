"""汇总结果。预算耗尽时使用已有证据，避免为总结再发起付费请求。"""

from agent import prompts
from agent.errors import ContextBudgetError, LLMError, TokenizerError
from agent.graph.nodes.common import ModelNode, over_budget
from agent.graph.state import AgentState, merge_usage
from agent.observability.events import EventType
from agent.types import RunStatus, Usage


class SummariseNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        status = state.get("status", RunStatus.FAILED)
        submitted = state.get("submission") or {} if state.get("submission_accepted") else {}
        outcome = state.get("error") or status.value
        summary = state.get("summary", "")
        usage = state.get("usage", Usage())
        completion = state.get("completion")
        if not summary:
            if over_budget(state, self.d.settings) or state.get("error"):
                summary = submitted.get("summary") or outcome
            else:
                try:
                    response = self._call(
                        system=prompts.SUMMARISER,
                        user=prompts.summariser_user(
                            state["task"],
                            state.get("plan"),
                            state.get("history", []),
                            outcome,
                            guidance=state.get("active_strategy") == "plan_execute",
                        ),
                        label="summarise",
                    )
                except (LLMError, ContextBudgetError, TokenizerError) as exc:
                    self.d.bus.emit(
                        EventType.WARNING, message=f"summary unavailable: {type(exc).__name__}"
                    )
                    summary = submitted.get("summary") or outcome
                else:
                    summary = response.text.strip() or submitted.get("summary", "") or outcome
                    usage = merge_usage(state, response.usage)
        self.d.bus.emit(
            EventType.RUN_FINISHED,
            status=status.value,
            summary=summary,
            iterations=state.get("iterations", 0),
            usd=usage.usd,
            completion_status=completion.status if completion is not None else "unverified",
        )
        return AgentState(
            run_ended=True,
            summary=summary,
            status=status,
            usage=usage,
            artifacts=state.get("artifacts", []),
        )
