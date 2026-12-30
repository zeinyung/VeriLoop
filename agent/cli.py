"""命令行接口。

用户主要使用 `aca run "..."`，其他命令都用于支持它：`index` 填充检索存储，
`memory` 查看 Agent 决定保存的内容，`trace` 重放已结束的运行，`migrate` 初始化
Postgres。
"""

from __future__ import annotations

import ipaddress
import json
import logging
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from agent import __version__
from agent.config import get_settings
from agent.context.storage import app as context_app
from agent.errors import StaleIndexError
from agent.graph.strategy import Strategy
from agent.observability.events import Event, EventBus, EventType
from agent.observability.tracing import read_trace
from agent.types import RunStatus

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="An autonomous coding agent with long-term memory and retrieval.",
)
memory_app = typer.Typer(no_args_is_help=True, help="Inspect long-term memory.")
app.add_typer(memory_app, name="memory")
approvals_app = typer.Typer(no_args_is_help=True, help="Review paused tool calls.")
app.add_typer(approvals_app, name="approvals")
runs_app = typer.Typer(no_args_is_help=True, help="Resume interrupted runs.")
app.add_typer(runs_app, name="runs")
app.add_typer(context_app, name="context")

console = Console()

STATUS_STYLE = {
    RunStatus.SUCCEEDED: "bold green",
    RunStatus.FAILED: "bold red",
    RunStatus.ABORTED: "bold yellow",
}

EVENT_STYLE = {
    EventType.PLAN_CREATED: ("plan", "cyan"),
    EventType.PLAN_REVISED: ("replan", "yellow"),
    EventType.STEP_STARTED: ("step", "magenta"),
    EventType.THOUGHT: ("think", "dim white"),
    EventType.TOOL_CALLED: ("tool", "blue"),
    EventType.TOOL_RESULT: ("result", "green"),
    EventType.OBSERVATION: ("observe", "cyan"),
    EventType.WARNING: ("warn", "yellow"),
    EventType.RETRIEVAL: ("recall", "dim cyan"),
}


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
    )


def _printer(verbose: bool):
    def handle(event: Event) -> None:
        style = EVENT_STYLE.get(event.type)
        if style is None:
            return
        label, colour = style
        data = event.data
        if event.type is EventType.PLAN_CREATED or event.type is EventType.PLAN_REVISED:
            steps = "\n".join(f"  {i}. {s}" for i, s in enumerate(data.get("steps", []), 1))
            console.print(f"[{colour}]{label:>7}[/] the plan:\n{steps}")
        elif event.type is EventType.STEP_STARTED:
            console.print(
                f"[{colour}]{label:>7}[/] {data.get('iteration')}. {data.get('step')}"
            )
        elif event.type is EventType.TOOL_CALLED:
            args = json.dumps(data.get("arguments", {}))[:110]
            console.print(f"[{colour}]{label:>7}[/] {data.get('tool')} {args}")
        elif event.type is EventType.TOOL_RESULT:
            mark = "ok" if data.get("ok") else "failed"
            console.print(
                f"[{colour}]{label:>7}[/] {data.get('tool')} {mark} "
                f"({data.get('duration_ms')}ms)"
            )
        elif event.type is EventType.OBSERVATION:
            console.print(f"[{colour}]{label:>7}[/] {data.get('summary')}")
        elif event.type is EventType.WARNING:
            console.print(f"[{colour}]{label:>7}[/] {data.get('message')}")
        elif verbose:
            console.print(f"[{colour}]{label:>7}[/] {json.dumps(data)[:160]}")

    return handle


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Print the version and exit"),
) -> None:
    if version:
        console.print(f"aca {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())
        raise typer.Exit()


@app.command()
def run(
    task: str = typer.Argument(..., help="What the agent should do"),
    workspace: str = typer.Option(None, "--workspace", "-w", help="Directory to work in"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    strategy: Strategy = typer.Option("legacy", "--strategy", help="Execution strategy"),
    read_delivery: bool = typer.Option(
        False, "--read-only-delivery", help="Accept an unchanged, read-only answer without checks"
    ),
    no_memory: bool = typer.Option(False, "--no-memory", help="Run without long-term memory"),
    no_retrieval: bool = typer.Option(False, "--no-retrieval", help="Run without the RAG index"),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """端到端运行一个任务。"""
    _setup_logging(verbose)
    settings = get_settings()
    try:
        settings.assert_trusted_paths_outside_workspace(
            workspace or settings.workspace_root
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--workspace") from exc

    from agent.loop import Agent
    from agent.memory import db
    from agent.memory.embeddings import build_embedder
    from agent.memory.store import build_memory_store
    from agent.rag.retriever import build_retriever

    if not no_memory or not no_retrieval:
        embedder = build_embedder(settings)
        if db.is_available(settings.database_url):
            db.validate_dimensions(settings.database_url, embedder.dim)

    memory = None if no_memory else build_memory_store(settings)
    retriever = None if no_retrieval else build_retriever(settings)

    bus = EventBus()
    if not as_json:
        bus.subscribe(_printer(verbose))
        console.print(Panel(task, title="task", border_style="blue"))

    agent = Agent(settings=settings, memory=memory, retriever=retriever)
    result = agent.run(
        task, workspace=workspace, project=project, bus=bus,
        strategy=strategy,
        delivery_kind="read_only" if read_delivery else "execute",
    )

    if as_json:
        console.print_json(result.model_dump_json())
        raise typer.Exit(0 if result.status is RunStatus.SUCCEEDED else 1)

    style = STATUS_STYLE.get(result.status, "white")
    console.print(
        Panel(
            result.summary or "(no summary)",
            title=f"[{style}]{result.status.value}[/] in {result.duration_s}s "
            f"({result.requested_strategy} → {result.active_strategy}) "
            f"across {result.iterations} iteration(s) - ${result.usage.usd:.4f}",
            border_style="green" if result.status is RunStatus.SUCCEEDED else "red",
        )
    )
    if result.artifacts:
        console.print("artifacts: " + ", ".join(result.artifacts))
    raise typer.Exit(0 if result.status is RunStatus.SUCCEEDED else 1)


@app.command()
def demo(
    workspace: str = typer.Option(None, "--workspace", "-w"),
) -> None:
    """运行无需 API Key 的脚本化任务，检查各组件连接是否正常。"""
    _setup_logging(False)
    from agent.llm.scripted import ScriptedClient
    from agent.loop import Agent

    bus = EventBus()
    bus.subscribe(_printer(False))
    agent = Agent(
        _evaluation_gate_override=True, llm=ScriptedClient.demo(), memory=None, retriever=None
    )
    result = agent.run(
        "Write a fizzbuzz helper in solution.py and verify it runs", workspace=workspace, bus=bus
    )
    console.print(Panel(result.summary, title=result.status.value, border_style="green"))


@app.command()
def index(
    path: str = typer.Argument(..., help="File or directory to index"),
) -> None:
    """将代码库或文档集索引到检索存储中。"""
    _setup_logging(False)
    from agent.rag.indexer import build_indexer

    indexer = build_indexer()
    target = Path(path).expanduser()
    with console.status(f"indexing {target}..."):
        report = indexer.index_directory(target) if target.is_dir() else indexer.index_file(target)
    console.print(
        f"indexed [green]{report.indexed}[/] document(s) into "
        f"[green]{report.chunks}[/] chunk(s), skipped {report.skipped} unchanged"
    )
    for err in report.errors[:10]:
        console.print(f"[yellow]warn[/] {err}")


@app.command()
def search(
    query: str = typer.Argument(..., help="What to look for"),
    k: int = typer.Option(5, "-k", help="How many chunks to return"),
) -> None:
    """直接查询检索存储，便于调试质量不佳的回答。"""
    _setup_logging(False)
    from agent.rag.retriever import build_retriever

    try:
        chunks = build_retriever().search(query, k=k)
    except StaleIndexError as exc:
        console.print(f"[yellow]{exc}[/]")
        raise typer.Exit(1) from exc
    if not chunks:
        console.print("[yellow]nothing passed the relevance floor[/]")
        raise typer.Exit(1)
    for chunk in chunks:
        console.print(
            Panel(
                chunk.text[:800],
                title=f"{chunk.citation()}  score {chunk.score:.3f}",
                border_style="cyan",
            )
        )


@memory_app.command("list")
def memory_list(
    limit: int = typer.Option(20, "-n"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    status: str = typer.Option("active", "--status", help="Memory lifecycle status"),
) -> None:
    """显示当前项目的 active 记忆；其他状态需显式指定。"""
    from agent.memory.manual import list_project_facts
    from agent.memory.store import build_memory_store

    settings = get_settings()
    try:
        records = list_project_facts(
            build_memory_store(settings), settings,
            project=project, status=status, limit=limit,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table("id", "type", "version", "description", box=None)
    for record in records:
        table.add_row(
            record.id,
            record.metadata.type,
            str(record.metadata.version),
            record.description[:100],
        )
    console.print(table)


@memory_app.command("add")
def memory_add(
    text: str = typer.Argument(...),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    fact_type: str = typer.Option(
        "project",
        "--type",
        help="user|feedback|project|reference",
    ),
    description: str = typer.Option(
        None, "--description", help="Standalone description shown by recall"
    ),
) -> None:
    """手动添加一条初始记忆。"""
    from agent.memory.manual import remember_project_fact
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    try:
        result = remember_project_fact(
            store,
            settings,
            description=description or text,
            content=text,
            fact_type=fact_type,
            project=project,
            audit_dir=settings.trace_dir,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"{result.status} {result.memory_id or '-'}")
    if not result.done:
        console.print(f"[red]{result.error_code or ''} {result.detail}[/]")
        raise typer.Exit(1)


@memory_app.command("update")
def memory_update(
    memory_id: str = typer.Argument(...),
    expected_version: int = typer.Option(..., "--expected-version"),
    text: str = typer.Option(None, "--text", help="New fact body"),
    description: str = typer.Option(None, "--description", help="New description"),
    why: str = typer.Option(None, "--why"),
    how_to_apply: str = typer.Option(None, "--how-to-apply"),
    status: str = typer.Option(None, "--status", help="active|needs_review|superseded"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
) -> None:
    """按 expected_version 修改一条事实；版本不符返回 conflict，不覆盖。"""
    from agent.memory.manual import revise_project_fact
    from agent.memory.store import build_memory_store

    settings = get_settings()
    try:
        result = revise_project_fact(
            build_memory_store(settings),
            settings,
            memory_id,
            expected_version=expected_version,
            description=description,
            content=text,
            why=why,
            how_to_apply=how_to_apply,
            status=status,
            project=project,
            audit_dir=settings.trace_dir,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"{result.status} v{result.version or '-'} {memory_id}")
    if not result.done:
        console.print(f"[red]{result.error_code or ''} {result.detail}[/]")
        raise typer.Exit(1)


@memory_app.command("recall")
def memory_recall(
    query: str = typer.Argument(...),
    k: int = typer.Option(4, "-k"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
) -> None:
    """按当前授权作用域召回；索引未就绪会明确说明退化路径。"""
    from agent.memory.manual import recall_project_facts
    from agent.memory.store import build_memory_store

    settings = get_settings()
    signals: list[str] = []

    def _collect(signal: Any) -> None:
        signals.append(
            f"{signal.kind} {'/'.join(signal.memory_ids)} ({signal.reason_code})"
        )

    try:
        outcome = recall_project_facts(
            build_memory_store(settings),
            settings,
            query,
            k=k,
            project=project,
            on_signal=_collect,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if outcome.status == "unavailable":
        console.print(f"[red]memory_unavailable[/] {outcome.detail}")
        raise typer.Exit(1)
    table = Table("id", "type", "status", "content", box=None)
    for fact in outcome.facts:
        table.add_row(
            fact.id, fact.metadata.type, fact.metadata.status, fact.content[:100]
        )
    console.print(table)
    for signal in signals:
        console.print(f"[yellow]review[/] {signal}")


@memory_app.command("inbox")
def memory_inbox_list(
    limit: int = typer.Option(20, "-n"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    status: str = typer.Option("inbox", "--status", help="inbox|approved|rejected|deferred"),
) -> None:
    """列出自动提取候选；确认前它们不会成为可召回事实。"""
    from agent.memory.manual import list_candidates
    from agent.memory.store import build_memory_store

    settings = get_settings()
    try:
        records = list_candidates(
            build_memory_store(settings), settings,
            project=project, status=status, limit=limit,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table("candidate", "type", "status", "description", box=None)
    for record in records:
        table.add_row(
            record.candidate_id[:18], record.fact_type, record.status,
            record.description[:70],
        )
    console.print(table)


@memory_app.command("approve")
def memory_approve(
    candidate_id: str = typer.Argument(...),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
) -> None:
    """确认一条候选：重新核对 scope/证据 → 冲突裁决 → 写入 OpenViking。"""
    from agent.memory.manual import approve_candidate
    from agent.memory.store import build_memory_store

    settings = get_settings()
    try:
        result = approve_candidate(
            build_memory_store(settings), settings, candidate_id, project=project,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"{result.status} {result.decision or '-'} {result.memory_id or '-'}")
    if result.reason_code:
        console.print(f"[dim]{result.reason_code}[/]")
    if result.status not in {"done", "noop"}:
        raise typer.Exit(1)


@memory_app.command("reject")
def memory_reject(
    candidate_id: str = typer.Argument(...),
    reason: str = typer.Option("rejected_by_user", "--reason"),
) -> None:
    """拒绝一条候选；不会写入 OpenViking。"""
    from agent.memory.manual import reject_candidate
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    if not reject_candidate(store, settings, candidate_id, reason_code=reason):
        console.print(f"[red]candidate {candidate_id!r} is not pending[/]")
        raise typer.Exit(1)
    console.print(candidate_id)


@memory_app.command("replay-tombstones")
def memory_replay_tombstones(
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    all_projects: bool = typer.Option(
        False, "--all", help="Replay every registered scope, not just the selected project"
    ),
) -> None:
    """恢复备份后先重放墓碑：把被"恢复"回来的已删事实重新删掉。"""
    from agent.memory.manual import fact_scope_for
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    scope = None if all_projects else fact_scope_for(store, settings, project)
    report = store.replay_tombstones(scope=scope)
    console.print_json(json.dumps(report))


@memory_app.command("trace")
def memory_trace_show(
    limit: int = typer.Option(20, "-n"),
) -> None:
    """查看脱敏记忆 Trace（阶段、决策、结果码）；不含原文。"""
    from agent.memory.manual import memory_trace

    settings = get_settings()
    entries = memory_trace(settings).entries(limit=limit)
    table = Table("stage", "status", "decision", "reason", "id", box=None)
    for entry in entries:
        table.add_row(
            str(entry.get("stage", "")),
            str(entry.get("status", "")),
            str(entry.get("decision", "") or "-"),
            str(entry.get("reason_code", "") or "-"),
            str(entry.get("memory_id") or entry.get("candidate_id") or "-")[:20],
        )
    console.print(table)


@memory_app.command("forget")
def memory_forget(
    memory_id: str = typer.Argument(...),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    expected_version: int = typer.Option(None, "--expected-version"),
) -> None:
    """Forget one memory from the selected project and append an audit event."""
    from agent.memory.manual import forget_project_fact
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    try:
        result = forget_project_fact(
            store,
            settings,
            memory_id,
            expected_version=expected_version,
            project=project,
            audit_dir=settings.trace_dir,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(f"{result.status} {memory_id}")
    if not result.done:
        console.print(f"[red]{result.error_code or ''} {result.detail}[/]")
        raise typer.Exit(1)


@memory_app.command("audit")
def memory_audit(
    limit: int = typer.Option(100, "-n"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    run_id: str = typer.Option(None, "--run-id"),
    review_only: bool = typer.Option(False, "--review", help="Show only review entries"),
) -> None:
    """Inspect redacted Gate and lifecycle events for one project."""
    from agent.memory.audit import read_memory_audit
    from agent.memory.scope import memory_project

    settings = get_settings()
    project_id = memory_project(
        settings.workspace_root,
        explicit=project if project is not None else settings.memory_project,
    )
    try:
        entries = read_memory_audit(
            settings.trace_dir,
            project=project_id,
            run_id=run_id,
            review_only=review_only,
            limit=limit,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table("event", "run", "details", box=None)
    for entry in entries:
        details = json.dumps(entry.data, ensure_ascii=False, sort_keys=True)
        table.add_row(entry.type, entry.run_id, details[:160])
    console.print(table)


@memory_app.command("stats")
def memory_stats() -> None:
    """显示 OpenViking 事实与候选状态计数。"""
    from collections import Counter

    from agent.memory.manual import list_project_facts, memory_inbox
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    facts = []
    for status in ("active", "needs_review", "superseded"):
        facts.extend(list_project_facts(store, settings, status=status, limit=200))
    console.print_json(json.dumps({
        "backend": "openviking",
        "facts": dict(Counter(fact.metadata.status for fact in facts)),
        "inbox": memory_inbox(settings).stats(),
    }))


@memory_app.command("jobs")
def memory_jobs() -> None:
    """Show recent native OpenViking extraction jobs and their outcomes."""
    from agent.memory.native_session import NativeSessionJobs

    settings = get_settings()
    jobs = NativeSessionJobs(settings.effective_memory_state_path)
    console.print_json(json.dumps([
        {"job_id": job.job_id, "status": job.status, "task_id": job.task_id,
         "error": job.error}
        for job in jobs.recent(limit=100)
    ]))


@memory_app.command("worker")
def memory_worker(once: bool = typer.Option(False, "--once")) -> None:
    """Submit queued sessions and poll their OpenViking extraction tasks."""
    import threading

    from agent.memory.native_session import (
        NativeSessionCommitter,
        NativeSessionJobs,
        run_native_worker,
    )
    from agent.memory.store import build_memory_store

    settings = get_settings()
    if not settings.memory_native_sessions:
        raise typer.BadParameter("set ACA_MEMORY_NATIVE_SESSIONS=true first")
    jobs = NativeSessionJobs(settings.effective_memory_state_path)
    backend = build_memory_store(settings)
    if once:
        committer = NativeSessionCommitter(backend.client, jobs)
        for job_id in jobs.pending(limit=100):
            committer.step(job_id)
        return
    stop = threading.Event()
    try:
        run_native_worker(backend.client, jobs, stop)
    except KeyboardInterrupt:
        stop.set()


@app.command()
def trace(run_id: str = typer.Argument(..., help="Run id, or a path to a .jsonl trace")) -> None:
    """从追踪文件重放已经结束的运行。"""
    settings = get_settings()
    path = Path(run_id)
    if not path.exists():
        path = settings.trace_dir / f"{run_id}.jsonl"
    if not path.exists():
        console.print(f"[red]no trace at {path}[/]")
        raise typer.Exit(1)

    table = Table("t+", "event", "detail", box=None)
    events = read_trace(path)
    start = events[0]["ts"] if events else 0
    for event in events:
        detail = json.dumps(event.get("data", {}))
        table.add_row(f"{event['ts'] - start:6.2f}s", event["type"], detail[:120])
    console.print(table)


@app.command()
def migrate() -> None:
    """创建 Postgres 数据库结构，可安全地重复执行。"""
    from agent.memory import db
    from agent.memory.embeddings import build_embedder

    settings = get_settings()
    applied = db.migrate(settings.database_url, build_embedder(settings).dim)
    console.print(f"applied [green]{len(applied)}[/] statement(s)")


@runs_app.command("resume")
def runs_resume(run_id: str) -> None:
    """Continue one interrupted task from its latest checkpoint."""
    from agent.memory.store import build_memory_store
    from agent.rag.retriever import build_retriever
    from agent.runtime_state import RuntimeUnavailable
    from server.app import continue_run
    from server.run_views import resume_target

    settings = get_settings()
    try:
        target = resume_target(settings, run_id, scoped=False)
        if target is None:
            raise ValueError("no such run")
        result = continue_run(
            settings,
            target,
            memory=build_memory_store(settings) if target["memory_enabled"] else None,
            retriever=build_retriever(settings) if target["retrieval_enabled"] else None,
            scoped=False,
        )
    except (ValueError, RuntimeUnavailable) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1) from exc
    console.print_json(
        data={
            "run_id": result.run_id,
            "status": result.status.value,
            "summary": result.summary,
        }
    )
    if result.status in (RunStatus.FAILED, RunStatus.ABORTED):
        raise typer.Exit(1)


@approvals_app.command("list")
def approvals_list() -> None:
    """List tool calls waiting for a human decision."""
    from server.app import list_approvals

    items = list_approvals(get_settings())
    table = Table("id", "tool", "expires_at")
    for item in items:
        table.add_row(item["id"], item["tool"], str(item.get("expires_at", "")))
    console.print(table)


@approvals_app.command("show")
def approvals_show(approval_id: str) -> None:
    """Show the tool, arguments and risk reasons for one pending call."""
    from server.app import get_approval

    item = get_approval(get_settings(), approval_id)
    if item is None:
        console.print("[red]no such pending approval[/]")
        raise typer.Exit(1)
    console.print_json(data=item)


def _decide_approval(
    approval_id: str, approved: bool, reason: str, checks_file: Path | None = None,
) -> None:
    from agent.memory.store import build_memory_store
    from agent.rag.retriever import build_retriever
    from server.app import ApprovalDecision, get_approval, resolve_approval

    settings = get_settings()
    item = get_approval(settings, approval_id)
    if item is None or not item.get("workspace"):
        console.print("[red]no such pending approval or recorded workspace[/]")
        raise typer.Exit(1)
    try:
        settings.assert_trusted_paths_outside_workspace(item["workspace"])
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    memory = build_memory_store(settings)
    retriever = build_retriever(settings)
    checks = None
    if checks_file is not None:
        try:
            checks = json.loads(checks_file.read_text(encoding="utf-8"))
            if not isinstance(checks, list):
                raise ValueError("checklist JSON must be an array")
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(f"invalid checklist file: {exc}") from exc
    try:
        outcome = resolve_approval(
            settings, approval_id,
            ApprovalDecision(approved=approved, reason=reason, checks=checks),
            memory=memory, retriever=retriever, enforce_allowed_roots=False,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print_json(data={key: value for key, value in outcome.items()
                             if key != "result"})


@approvals_app.command("approve")
def approvals_approve(approval_id: str,
                      reason: str = typer.Option("approved by reviewer", "--reason"),
                      checks_file: Path | None = typer.Option(None, "--checks-file")) -> None:
    """Approve and resume the selected tool call."""
    _decide_approval(approval_id, True, reason, checks_file)


@approvals_app.command("deny")
def approvals_deny(approval_id: str,
                   reason: str = typer.Option("denied by reviewer", "--reason")) -> None:
    """Deny the selected tool call and resume the agent with that reason."""
    _decide_approval(approval_id, False, reason)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """启动仪表盘和 HTTP API。"""
    import uvicorn

    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and not get_settings().api_token:
        raise typer.BadParameter("ACA_API_TOKEN is required for non-loopback host")

    uvicorn.run("server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
