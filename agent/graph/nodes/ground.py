"""规划前检索本次任务的事实依据和长期记忆。"""

from typing import Any

from agent.errors import StaleIndexError, StoreError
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
        memory_hits = 0
        memory_available = True
        if self.d.memory is not None:
            governed = run_governance(self.d.ctx)
            if governed is None:
                raise TypeError("long-term memory backend lacks the governance contract")
            try:
                records = governed.recall(task, scope=run_scope(self.d.ctx), k=4)
            except StoreError as exc:
                # 记忆不可用必须显式说明，不能伪装成“没有记忆”，也不阻断主任务。
                memory_available = False
                self.d.bus.emit(
                    EventType.WARNING, message=f"memory_unavailable: {exc}"
                )
                memories_text = (
                    "Long-term memory could not be read for this run "
                    f"(memory_unavailable: {exc}). Do not assume nothing is remembered."
                )
            else:
                memory_hits = len(records)
                memories_text = "\n".join(f"- [{r.kind}] {r.text}" for r in records)
                self.d.bus.emit(
                    EventType.RETRIEVAL, kind="memory", query=task, hits=memory_hits
                )
                self._emit_reviews(records)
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
                f"and {memory_hits} memory hit(s)"
                + ("" if memory_available else " (memory_unavailable)"),
            ),
        )

    def _emit_reviews(self, records: list[Any]) -> None:
        """召回发现相互冲突的 active 事实时只发 Review 事件，不在这里改事实。"""
        from agent.memory.reconciler import pairwise_conflicts

        pairs = pairwise_conflicts(
            [(record.id, record.kind, record.text) for record in records]
        )
        for left, right, reason in pairs:
            self.d.bus.emit(
                EventType.MEMORY_RECALL_REVIEW,
                memory_ids=[left, right],
                reason_code=reason,
                project=self.d.ctx.memory_project,
            )
