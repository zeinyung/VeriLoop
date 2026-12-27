"""规划前检索本次任务的事实依据和长期记忆。"""

from agent.errors import StaleIndexError
from agent.graph.nodes.common import ModelNode
from agent.graph.state import AgentState, note
from agent.memory.scope import run_scope
from agent.observability.events import EventType
from agent.types import RetrievedChunk, RunStatus


class GroundNode(ModelNode):
    def __call__(self, state: AgentState) -> AgentState:
        task = state["task"]
        memories_text = ""
        context_text = ""
        citations: list[str] = []
        chunks: list[RetrievedChunk] = []
        memory_hits = 0
        memory_available = True
        memory_fact_ids: list[str] = []
        """根据task召回长期记忆"""
        if self.d.memory is not None:
            outcome = self.d.memory.recall_facts(
                task,
                scope=run_scope(self.d.ctx),
                k=4,
                token_budget=self.d.settings.memory_recall_tokens,
            )
            if outcome.status == "unavailable":
                memory_available = False
                self.d.bus.emit(EventType.WARNING, message=f"memory_unavailable: {outcome.detail}")
                memories_text = (
                    "Long-term memory could not be read for this run "
                    f"(memory_unavailable: {outcome.detail}). "
                    "Do not assume nothing is remembered."
                )
            else:
                memory_hits = len(outcome.facts)
                memory_fact_ids = [fact.id for fact in outcome.facts]
                memories_text = "\n".join(
                    f"- [{fact.id}; v{fact.metadata.version}; {fact.metadata.type}] "
                    f"{fact.description}: {fact.content}"
                    for fact in outcome.facts
                )
                self.d.bus.emit(EventType.RETRIEVAL, kind="memory", query=task, hits=memory_hits)
                for signal in outcome.review_signals:
                    self.d.bus.emit(
                        EventType.MEMORY_RECALL_REVIEW,
                        memory_ids=list(signal.memory_ids),
                        reason_code=signal.reason_code,
                        project=self.d.ctx.memory_project,
                    )
        if self.d.retriever is not None:
            try:
                chunks = self.d.retriever.search(task)
            except StaleIndexError as exc:
                # Never give stale text to the planner; current files remain readable.
                chunks = []
                context_text = (
                    "Indexed sources are stale. Reindex or read_file; no indexed text was used."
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
            retrieved_chunks=chunks,
            memories=memories_text,
            memory_fact_ids=memory_fact_ids,
            citations=citations,
            status=RunStatus.ACTING
            if state.get("active_strategy") == "react"
            else RunStatus.PLANNING,
            history=note(
                state,
                f"grounded on {len(citations)} retrieved chunk(s) "
                f"and {memory_hits} memory hit(s)"
                + ("" if memory_available else " (memory_unavailable)"),
            ),
        )
