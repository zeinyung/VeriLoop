"""记忆与检索工具。

这些工具用于确保 Agent 基于事实作答。`search_knowledge` 返回带来源标签的文本块，
系统提示词要求 Agent 在陈述代码库或文档事实时引用该标签。无法引用的内容必须通过
`read_file` 验证，或者明确承认不了解。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agent.errors import StoreError, ToolError
from agent.memory.governance import run_governance, run_scope
from agent.memory.store import source_digest
from agent.observability.events import EventType
from agent.tools.registry import ToolContext, registry
from agent.types import MemoryRecord


def submission_already_recorded(
    ctx: ToolContext, state_submission: dict | None, args: dict[str, object]
) -> bool:
    """The candidate is a replaceable state value, not an external write."""
    candidate = state_submission or ctx.scratch.get("submitted")
    return bool(
        candidate
        and candidate.get("summary") == args.get("summary")
        and candidate.get("artifacts") == args.get("artifacts", [])
        and candidate.get("confidence") == args.get("confidence", 0.8)
    )


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(description="What you want to know, phrased as a question or a topic")
    k: int = Field(default=5, ge=1, le=12, description="How many chunks to return")


@registry.register(SearchKnowledgeArgs)
def search_knowledge(ctx: ToolContext, args: SearchKnowledgeArgs) -> str:
    """对已索引的文档和源文件执行语义搜索。

    每条结果都带有 `[来源]` 前缀，使用结果时必须引用该来源。如果没有结果超过相关性
    下限，应明确说明，而不是凭记忆填补空白。
    """
    if ctx.retriever is None:
        raise ToolError("no knowledge index is attached to this run")
    chunks = ctx.retriever.search(args.query, k=args.k)
    if not chunks:
        return (
            f"nothing in the index passed the relevance floor for {args.query!r}. "
            "Do not guess - read the files directly or tell the user it is unknown."
        )
    blocks = [f"[{c.citation()}] (score {c.score:.2f})\n{c.text.strip()}" for c in chunks]
    return "\n\n---\n\n".join(blocks)


class RecallArgs(BaseModel):
    query: str = Field(description="What to look for in past runs")
    k: int = Field(default=5, ge=1, le=10, description="How many memories to return")
    source_path: str | None = Field(
        default=None, description="Source file when recalling a volatile fact",
    )


@registry.register(RecallArgs)
def recall(ctx: ToolContext, args: RecallArgs) -> str:
    """在长期记忆中搜索以往运行中发生的事情。

    遇到似曾相识的任务时值得优先调用，例如需要特殊参数的构建命令、不稳定的测试，
    或此前已经梳理过的目录结构。
    """
    if ctx.memory is None:
        raise ToolError("long-term memory is not available on this run")
    governed = run_governance(ctx)
    if governed is None:
        raise ToolError("long-term memory backend lacks the governance contract")
    scope = run_scope(ctx)
    if args.source_path is not None:
        path = ctx.workspace.resolve(args.source_path)
        if not path.is_file():
            raise ToolError("memory source_path must name an existing file")
        scope["source_path"] = path.relative_to(ctx.workspace.root).as_posix()
        scope["source_digest"] = source_digest(path)
    watcher = ctx.scratch.get("workspace_watcher")
    if watcher is not None:
        change = watcher.scan(full=True)
        if ctx.on_files_changed is not None:
            ctx.on_files_changed(change)
    records = _safe_recall(governed, args.query, scope=scope, k=args.k)
    if not records:
        return f"no memories matched {args.query!r}"
    _emit_recall_reviews(ctx, records)
    return "\n\n".join(f"[{r.kind} - {r.score:.2f}] {r.text.strip()}" for r in records)


def _emit_recall_reviews(ctx: ToolContext, records: list[MemoryRecord]) -> None:
    """召回发现相互冲突的 active 事实时只记 Review 事件，不修改事实。"""
    from agent.memory.reconciler import pairwise_conflicts

    if ctx.events is None:
        return
    pairs = pairwise_conflicts([(record.id, record.kind, record.text) for record in records])
    for left, right, reason in pairs:
        ctx.events.emit(
            EventType.MEMORY_RECALL_REVIEW,
            memory_ids=[left, right],
            reason_code=reason,
            project=ctx.memory_project,
        )


def _safe_recall(
    governed: Any, query: str, *, scope: dict[str, Any], k: int
) -> list[MemoryRecord]:
    """记忆后端不可用时返回明确 ToolError，绝不返回空列表冒充“没有记忆”。"""
    try:
        return governed.recall(query, scope=scope, k=k)
    except StoreError as exc:
        raise ToolError(f"long-term memory is unavailable: {exc}") from exc


class RememberArgs(BaseModel):
    text: str = Field(description="The lesson, stated so it is useful without this run's context")
    kind: str = Field(default="lesson", description="One of: lesson, fact, preference, failure")
    subject: str | None = Field(
        default=None, description="Required stable topic key for a preference",
    )
    source_path: str | None = Field(
        default=None, description="Source file for a volatile fact",
    )
    stability: str | None = Field(
        default=None, description="Explicitly mark a file-independent fact as stable",
    )


@registry.register(RememberArgs, mutating=True)
def remember(ctx: ToolContext, args: RememberArgs) -> str:
    """保存值得带入未来运行的信息。

    只记录持久且可复用的内容。“测试套件需要 `-p no:randomly`”有价值，
    而“我运行了测试”没有价值。
    """
    if ctx.memory is None:
        raise ToolError("long-term memory is not available on this run")
    if len(args.text.strip()) < 12:
        raise ToolError("that memory is too thin to be useful later; be specific")
    if args.kind == "preference" and not (args.subject or "").strip():
        raise ToolError("preferences require an explicit subject")
    governed = run_governance(ctx)
    if governed is None:
        raise ToolError("long-term memory backend lacks the governance contract")
    scope = run_scope(ctx)
    if args.source_path is not None:
        path = ctx.workspace.resolve(args.source_path)
        if not path.is_file():
            raise ToolError("memory source_path must name an existing file")
        scope["source_path"] = path.relative_to(ctx.workspace.root).as_posix()
        scope["source_digest"] = source_digest(path)
    try:
        record_id = governed.add(
            args.text.strip(), kind=args.kind, scope=scope, source="tool",
            subject=args.subject.strip() if args.subject else None,
            run_id=ctx.run_id, evidence_ids=[], stability=args.stability,
        )
    except StoreError as exc:
        # 显式写入失败必须反馈，不能静默当作已记住。
        raise ToolError(f"long-term memory write failed: {exc}") from exc
    pending = any(
        record.id == record_id
        for record in governed.pending_for_run(run_id=ctx.run_id, scope=scope)
    )
    if pending and ctx.events is not None:
        ctx.events.emit(
            EventType.MEMORY_CANDIDATE, memory_id=record_id,
            kind=args.kind, project=scope["project"], run_id=ctx.run_id,
        )
    return (f"memory candidate {record_id} pending verification"
            if pending else f"memory {record_id} already active")


class SubmitArgs(BaseModel):
    summary: str = Field(description="What you did and how you verified it")
    artifacts: list[str] = Field(
        default_factory=list, description="Workspace-relative paths you created or changed"
    )
    confidence: float = Field(
        default=0.8, ge=0.0, le=1.0, description="How sure you are the task is actually done"
    )


@registry.register(SubmitArgs)
def submit_result(ctx: ToolContext, args: SubmitArgs) -> str:
    """登记待验收的交付候选；完成与接受由程序验证门决定。

    只有验证步骤真正通过后才能调用。需要说明运行了什么以及输出了什么；
    “应该可以工作”不属于结果。
    """
    from agent.graph.verification import record_submission_candidate

    return record_submission_candidate(
        ctx, summary=args.summary, artifacts=args.artifacts, confidence=args.confidence,
    )
