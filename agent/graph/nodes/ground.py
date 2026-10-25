"""规划前检索本次任务的事实依据和长期记忆。"""

from agent.errors import StaleIndexError
from agent.graph.nodes.common import ModelNode
from agent.graph.state import AgentState, note
from agent.memory.governance import run_governance, run_scope
from agent.observability.events import EventType
from agent.types import RunStatus


class GroundNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        task = state["task"]
        memories_text = ""
        context_text = ""
        citations: list[str] = []
        if self.d.memory is not None:
            governed = run_governance(self.d.ctx)
            if governed is None:
                raise TypeError("long-term memory backend lacks the governance contract")
            records = governed.recall(task, scope=run_scope(self.d.ctx), k=4)
            memories_text = "\n".join(f"- [{r.kind}] {r.text}" for r in records)
            self.d.bus.emit(EventType.RETRIEVAL, kind="memory", query=task, hits=len(records))
        if self.d.retriever is not None:
            try:
                chunks = self.d.retriever.search(task)
            except StaleIndexError as exc:
                # Never give stale text to the planner; current files remain readable.
                chunks = []
                context_text = (
                    "Indexed sources are stale. Reindex or read_file; "
                    "no indexed text was used."
                )
                self.d.bus.emit(EventType.WARNING, message=str(exc))
            else:
                context_text = self.d.retriever.as_context_block(chunks)
            citations = [c.citation() for c in chunks]
            self.d.bus.emit(
                EventType.RETRIEVAL,
                kind="knowledge",
                query=task,
                hits=len(chunks),
                sources=citations,
            )
        return AgentState(
            context=context_text,
            memories=memories_text,
            citations=citations,
            status=RunStatus.PLANNING,
            history=note(
                state,
                f"grounded on {len(citations)} retrieved chunk(s) "
                f"and {len(memories_text.splitlines())} memory hit(s)",
            ),
        )
