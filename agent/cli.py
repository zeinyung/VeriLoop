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
from agent.errors import StaleIndexError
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
    no_memory: bool = typer.Option(False, "--no-memory", help="Run without long-term memory"),
    no_retrieval: bool = typer.Option(False, "--no-retrieval", help="Run without the RAG index"),
    as_json: bool = typer.Option(False, "--json", help="Print the result as JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """端到端运行一个任务。"""
    _setup_logging(verbose)
    settings = get_settings()

    from agent.loop import Agent
    from agent.memory import db
    from agent.memory.embeddings import build_embedder
    from agent.memory.store import build_memory_store
    from agent.rag.retriever import build_retriever

    if not no_memory or not no_retrieval:
        embedder = build_embedder(settings)
        if db.is_available(settings.database_url):
            db.validate_dimensions(settings.database_url, embedder.dim)

    memory = None if no_memory else build_memory_store(settings, embedder)
    retriever = None if no_retrieval else build_retriever(settings)

    bus = EventBus()
    if not as_json:
        bus.subscribe(_printer(verbose))
        console.print(Panel(task, title="task", border_style="blue"))

    agent = Agent(settings=settings, memory=memory, retriever=retriever)
    result = agent.run(task, workspace=workspace, project=project, bus=bus)

    if as_json:
        console.print_json(result.model_dump_json())
        raise typer.Exit(0 if result.status is RunStatus.SUCCEEDED else 1)

    style = STATUS_STYLE.get(result.status, "white")
    console.print(
        Panel(
            result.summary or "(no summary)",
            title=f"[{style}]{result.status.value}[/] in {result.duration_s}s "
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
    from agent.memory.embeddings import HashingEmbedder
    from agent.memory.store import InMemoryStore

    bus = EventBus()
    bus.subscribe(_printer(False))
    agent = Agent(
        llm=ScriptedClient.demo(), memory=InMemoryStore(HashingEmbedder(256)), retriever=None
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
    from agent.memory.manual import browse_user_memory
    from agent.memory.store import build_memory_store

    settings = get_settings()
    try:
        records = browse_user_memory(
            build_memory_store(settings), settings,
            project=project, status=status, limit=limit,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table("kind", "text", "written", box=None)
    for record in records:
        table.add_row(record.kind, record.text[:100], f"{record.created_at:.0f}")
    console.print(table)


@memory_app.command("add")
def memory_add(
    text: str = typer.Argument(...),
    kind: str = typer.Option("fact", "--kind"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    subject: str = typer.Option(
        None,
        "--subject",
        help="Canonical dotted key for preference, project_config, or decision",
    ),
    stability: str = typer.Option(None, "--stability", help="'stable' for file-independent facts"),
    source_path: str = typer.Option(
        None, "--source-path", help="File inside workspace root for volatile facts",
    ),
    fact_type: str = typer.Option(
        None,
        "--type",
        help="Four-type vocabulary (user|feedback|project|reference); "
        "uses the OpenViking fact contract and reports done/conflict/retryable/rejected",
    ),
    description: str = typer.Option(
        None, "--description", help="Standalone description shown by recall"
    ),
) -> None:
    """手动添加一条初始记忆。"""
    from agent.memory.manual import add_user_memory, remember_project_fact
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    if fact_type is not None:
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
        return
    try:
        memory_id = add_user_memory(
            store, settings, text, kind=kind, project=project,
            subject=subject, stability=stability, source_path=source_path,
            audit_dir=settings.trace_dir,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(memory_id)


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
    if outcome.status == "index_not_ready":
        console.print(f"[yellow]index_not_ready[/] {outcome.detail}")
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
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    if not isinstance(store, OpenVikingMemoryBackend):
        raise typer.BadParameter(
            f"tombstones live in OpenViking only; current backend is {store.backend!r}"
        )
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


@memory_app.command("migrate")
def memory_migrate(
    source: str = typer.Option(
        "auto", "--source", help="auto|pg|mem0|dump；旧库只读"
    ),
    dump: str = typer.Option(None, "--dump", help="离线快照 JSON（无旧库时演练用）"),
    out: str = typer.Option(None, "--out", help="把只读导出写成离线快照"),
    report_path: str = typer.Option(None, "--report", help="迁移报告输出路径"),
    project_map: list[str] = typer.Option(
        None, "--project-map", help="OLD=NEW；旧项目标识到新项目的显式映射"
    ),
    keep_ambiguous: bool = typer.Option(
        False, "--keep-ambiguous", help="保留 default/空项目（仍以 needs_review 导入）"
    ),
    apply: bool = typer.Option(False, "--apply", help="真正写入 OpenViking（默认 dry-run）"),
    limit: int = typer.Option(5_000, "--limit"),
) -> None:
    """只读导出旧 mem0/PG 并幂等迁移到 OpenViking。"""
    from agent.memory.migrate import (
        apply_migration,
        build_report,
        dump_records,
        export_legacy,
        load_plans_from_dump,
        plan_migration,
        reconcile,
        write_report,
    )
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.memory.store import build_memory_store

    settings = get_settings()
    mapping: dict[str, str] = {}
    for item in project_map or []:
        old, _, new = item.partition("=")
        if not old.strip() or not new.strip():
            raise typer.BadParameter(f"--project-map expects OLD=NEW, got {item!r}")
        mapping[old.strip()] = new.strip()

    resolved = source
    if resolved == "auto":
        resolved = "dump" if dump else "pg"

    try:
        if resolved == "dump":
            if not dump:
                raise typer.BadParameter("--source dump requires --dump PATH")
            export = load_plans_from_dump(dump, source="dump")
        else:
            legacy = _legacy_backend(settings, resolved)
            export = export_legacy(legacy, limit=limit)
            if out:
                console.print(f"snapshot written to {dump_records(export, out)}")
    except (ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    plans = plan_migration(export, project_map=mapping, keep_ambiguous=keep_ambiguous)
    store = build_memory_store(settings)
    if not isinstance(store, OpenVikingMemoryBackend):
        raise typer.BadParameter(
            f"migration writes OpenViking only; current backend is {store.backend!r}"
        )
    try:
        outcome = apply_migration(store, export, plans, dry_run=not apply)
        reconciliation = reconcile(store, export, plans) if apply else {}
    finally:
        client = getattr(store, "client", None)
        if client is not None:
            client.close()

    report = build_report(
        export=export,
        plans=plans,
        outcome=outcome,
        reconciliation=reconciliation,
        dry_run=not apply,
    )
    console.print_json(json.dumps(report.as_dict(), ensure_ascii=False))
    if report_path:
        console.print(f"report written to {write_report(report, report_path)}")
    if not apply:
        console.print("[yellow]dry-run[/] 未写入 OpenViking；确认后用 --apply")


def _legacy_backend(settings: Any, source: str) -> Any:
    """构造只读旧后端；不可用就明确失败，不静默跳过迁移。"""
    from agent.memory.embeddings import build_embedder

    embedder = build_embedder(settings)
    if source == "pg":
        from agent.memory.pg_backend import PgMemoryBackend

        return PgMemoryBackend(settings.database_url, embedder)
    if source == "mem0":
        from agent.memory.mem0_backend import Mem0Backend

        try:
            return Mem0Backend(settings, embedder)
        except Exception as exc:  # noqa: BLE001 - mem0ai 已不是默认依赖
            raise RuntimeError(
                "the mem0 backend is legacy and optional; install mem0ai manually "
                f"to export old mem0 data ({exc})"
            ) from exc
    raise ValueError(f"unknown legacy source: {source!r}")


@memory_app.command("forget")
def memory_forget(
    memory_id: str = typer.Argument(...),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    expected_version: int = typer.Option(None, "--expected-version"),
) -> None:
    """Forget one memory from the selected project and append an audit event."""
    from agent.memory.manual import forget_project_fact, forget_user_memory
    from agent.memory.openviking_backend import OpenVikingMemoryBackend
    from agent.memory.store import build_memory_store

    settings = get_settings()
    store = build_memory_store(settings)
    if isinstance(store, OpenVikingMemoryBackend):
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
        return
    if not forget_user_memory(
        store,
        settings,
        memory_id,
        project=project,
        audit_dir=settings.trace_dir,
    ):
        console.print(f"[red]no memory {memory_id!r} in the selected project[/]")
        raise typer.Exit(1)
    console.print(memory_id)


@memory_app.command("audit")
def memory_audit(
    limit: int = typer.Option(100, "-n"),
    project: str = typer.Option(None, "--project", help="Stable memory project ID"),
    run_id: str = typer.Option(None, "--run-id"),
    review_only: bool = typer.Option(False, "--review", help="Show only review entries"),
) -> None:
    """Inspect redacted Gate and lifecycle events for one project."""
    from agent.memory.audit import read_memory_audit
    from agent.memory.governance import memory_project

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
    """显示各类型的数量以及当前实际使用的后端。"""
    from agent.memory.store import build_memory_store

    console.print_json(json.dumps(build_memory_store().stats()))


@memory_app.command("reject-pending")
def memory_reject_pending(
    run_id: str = typer.Argument(..., help="Abandoned run ID whose candidates to reject"),
    project: str = typer.Option(None, "--project", help="Memory project ID for that run"),
) -> None:
    """Explicitly reject an abandoned run's pending memories in one project."""
    from agent.memory.governance import MemoryGovernance, memory_project
    from agent.memory.store import build_memory_store

    if not run_id.strip():
        raise typer.BadParameter("run_id must not be empty")
    settings = get_settings()
    store = build_memory_store(settings)
    if store.backend != settings.memory_backend:
        raise typer.BadParameter("durable memory backend is unavailable; no cleanup attempted")
    project_id = memory_project(
        settings.workspace_root,
        explicit=project if project is not None else settings.memory_project,
    )
    rejected = MemoryGovernance(store).reject_pending_for_run(
        run_id=run_id.strip(), scope={"project": project_id},
    )
    console.print_json(json.dumps({
        "run_id": run_id.strip(), "project": project_id, "rejected": rejected,
    }))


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


def _decide_approval(approval_id: str, approved: bool, reason: str) -> None:
    from agent.memory.embeddings import build_embedder
    from agent.memory.store import build_memory_store
    from agent.rag.retriever import build_retriever
    from server.app import ApprovalDecision, resolve_approval

    settings = get_settings()
    embedder = build_embedder(settings)
    memory = build_memory_store(settings, embedder)
    retriever = build_retriever(settings)
    try:
        outcome = resolve_approval(
            settings, approval_id, ApprovalDecision(approved=approved, reason=reason),
            memory=memory, retriever=retriever, enforce_allowed_roots=False,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print_json(data={key: value for key, value in outcome.items()
                             if key != "result"})


@approvals_app.command("approve")
def approvals_approve(approval_id: str,
                      reason: str = typer.Option("approved by reviewer", "--reason")) -> None:
    """Approve and resume the selected tool call."""
    _decide_approval(approval_id, True, reason)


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
