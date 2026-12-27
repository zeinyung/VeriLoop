"""HTTP API 和仪表盘。

API 层被刻意保持轻量：负责启动运行、流式传输事件，并公开记忆和索引中的当前内容。
所有关键行为都位于 `agent/`，因此同一条代码路径既能通过 pytest 测试，也能从 CLI
使用，还能由浏览器驱动。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import logging
import sqlite3
import threading
from contextlib import asynccontextmanager, closing, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from agent import __version__
from agent.checks import DeliveryKind, ProposedCheck
from agent.config import Settings, get_settings
from agent.errors import StaleIndexError
from agent.graph.strategy import Strategy
from agent.loop import Agent
from agent.observability.metrics import registry as metrics_registry
from agent.observability.tracing import read_trace
from agent.tools import registry as tool_registry
from agent.workspace.protected import is_sensitive_path
from server.runs import RunManager

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class StartRunRequest(BaseModel):
    strategy: Strategy = "legacy"
    delivery_kind: DeliveryKind = "execute"
    task: str = Field(min_length=4, max_length=4000)
    workspace: str | None = None
    project: str | None = None


class MemoryRequest(BaseModel):
    text: str = Field(min_length=8, max_length=2000)
    project: str | None = None
    type: str = "project"
    description: str | None = None
    why: str | None = None
    how_to_apply: str | None = None


class MemoryUpdateRequest(BaseModel):
    expected_version: int = Field(ge=1)
    text: str | None = None
    description: str | None = None
    why: str | None = None
    how_to_apply: str | None = None
    status: str | None = None
    project: str | None = None


class IndexRequest(BaseModel):
    path: str


class ApprovalDecision(BaseModel):
    approved: bool
    reason: str = ""
    checks: list[ProposedCheck] | None = Field(default=None, min_length=1)


def _websocket_protocol_token(headers: dict[bytes, bytes]) -> str | None:
    """Decode the browser's bearer proof without putting the token in the URL."""
    protocols = [part.strip() for part in headers.get(b"sec-websocket-protocol", b"").decode(
        "ascii", "replace",
    ).split(",")]
    if "aca.v1" not in protocols:
        return None
    encoded = [part.removeprefix("aca.bearer.") for part in protocols
               if part.startswith("aca.bearer.")]
    if len(encoded) != 1 or not encoded[0]:
        return None
    try:
        padding = "=" * (-len(encoded[0]) % 4)
        raw = base64.b64decode(encoded[0] + padding, altchars=b"-_", validate=True)
        return raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


class ApiAuthMiddleware:
    """Apply the same bearer-token rule before HTTP routing and WS handshakes."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        guarded = ((path.startswith("/api/") and path != "/api/health")
                   or path.startswith("/ws/"))
        if guarded and scope["type"] in {"http", "websocket"}:
            settings = get_settings()
            headers = dict(scope.get("headers", []))
            supplied = headers.get(b"authorization", b"").decode("utf-8", "replace")
            expected = f"Bearer {settings.api_token}"
            authorized = bool(settings.api_token) and hmac.compare_digest(supplied, expected)
            if scope["type"] == "websocket" and not supplied:
                protocol_token = _websocket_protocol_token(headers)
                authorized = (bool(settings.api_token) and protocol_token is not None
                              and hmac.compare_digest(protocol_token, settings.api_token))
            if not authorized:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    response = JSONResponse({"detail": "unauthorized"}, status_code=401)
                    await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _allowed_path(raw: str | Path, settings: Settings, *, index: bool = False) -> Path:
    target = Path(raw).expanduser().resolve()
    roots = [root.expanduser().resolve()
             for root in settings.effective_allowed_workspace_roots]
    if not any(target == root or root in target.parents for root in roots):
        raise HTTPException(
            status_code=400,
            detail={"error": "path outside allowed workspace roots",
                    "allowed_roots": [str(root) for root in roots]},
        )
    if index and is_sensitive_path(target):
        raise HTTPException(status_code=400, detail="sensitive path cannot be indexed")
    return target


def _approval_metadata(settings: Settings, run_id: str) -> dict[str, str]:
    path = settings.trace_dir / f"{run_id}.jsonl"
    if not path.exists():
        return {}
    for event in read_trace(path):
        if event.get("type") == "run.started":
            data = event.get("data", {})
            return {"task": data.get("task", ""),
                    "workspace": data.get("workspace", ""),
                    "project": data.get("project", "")}
    return {}


def _pending_approval(checkpoint: Any) -> dict[str, Any] | None:
    for _, channel, value in checkpoint.pending_writes:
        if channel != "__interrupt__":
            continue
        for item in value if isinstance(value, (list, tuple)) else (value,):
            payload = getattr(item, "value", None)
            if isinstance(payload, dict) and payload.get("call_id"):
                return payload
    return None


def list_approvals(settings: Settings) -> list[dict[str, Any]]:
    """Read the latest durable checkpoint for each run, including across restarts."""
    path = settings.trace_dir / "checkpoints.sqlite"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        saver = SqliteSaver(conn)
        approvals = []
        for (run_id,) in rows:
            snapshot = saver.get_tuple({"configurable": {"thread_id": run_id}})
            if snapshot is None or (payload := _pending_approval(snapshot)) is None:
                continue
            metadata = _approval_metadata(settings, run_id)
            checkpoint_task = snapshot.checkpoint.get("channel_values", {}).get("task")
            if isinstance(checkpoint_task, str):
                metadata["task"] = checkpoint_task
            approvals.append({
                "id": f"{run_id}:{payload['call_id']}", "run_id": run_id,
                **payload, **metadata,
            })
    return approvals


def get_approval(settings: Settings, approval_id: str) -> dict[str, Any] | None:
    return next((item for item in list_approvals(settings)
                 if item["id"] == approval_id), None)


def resolve_approval(settings: Settings, approval_id: str,
                     decision: ApprovalDecision, *, memory: Any = None,
                     retriever: Any = None, bus: Any = None,
                     enforce_allowed_roots: bool = True) -> dict[str, Any]:
    """Resume exactly the currently pending call; stale IDs never resume a new call."""
    item = get_approval(settings, approval_id)
    if item is None:
        raise ValueError("no such pending approval")
    if not item.get("task") or not item.get("workspace"):
        raise ValueError("approval has no recorded task or workspace")
    kind = item.get("kind")
    if decision.checks is not None and kind != "checklist_confirmation":
        raise ValueError("checklist edits are valid only for checklist confirmation")
    workspace = (_allowed_path(item["workspace"], settings)
                 if enforce_allowed_roots else Path(item["workspace"]).expanduser().resolve())
    settings.assert_trusted_paths_outside_workspace(workspace)
    agent = Agent(
        settings=settings, memory=memory, retriever=retriever,
        allowed_roots=(settings.effective_allowed_workspace_roots
                       if enforce_allowed_roots else None),
    )
    resume: dict[str, Any] = {
        "approved": decision.approved, "reason": decision.reason,
        "approval_id": approval_id,
    }
    if kind == "checklist_confirmation":
        resume["wait_started_at"] = item.get("wait_started_at")
        if decision.checks is not None:
            resume["checks"] = [
                check.model_dump(mode="json", exclude_defaults=True)
                for check in decision.checks
            ]
    elif kind == "check_execution_approval":
        resume["expires_at"] = item.get("expires_at")
    result = agent.run(
        item["task"], run_id=item["run_id"], workspace=workspace,
        project=item.get("project") or None, bus=bus,
        resume=resume,
    )
    return {"run_id": item["run_id"], "status": result.status.value,
            "result": result}


_approval_locks: dict[str, threading.Lock] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    for root in settings.effective_allowed_workspace_roots:
        settings.assert_trusted_paths_outside_workspace(root)
    from agent.memory.embeddings import build_embedder
    from agent.memory.store import build_memory_store
    from agent.rag.indexer import Indexer
    from agent.rag.retriever import Retriever
    from agent.rag.store import build_chunk_store

    # 索引器和检索器共享同一个向量嵌入器和文本块存储。分别构建时，Postgres 后端可以
    # 正常工作，但内存回退会悄然失效，因为两者会分别持有不同副本。
    embedder = build_embedder(settings)
    chunk_store = build_chunk_store(settings)

    app.state.settings = settings
    app.state.memory = build_memory_store(settings)
    native_stop = None
    native_thread = None
    if settings.memory_native_sessions:
        from agent.memory.native_session import NativeSessionJobs, run_native_worker

        native_stop = threading.Event()
        native_jobs = NativeSessionJobs(settings.effective_memory_state_path)
        native_thread = threading.Thread(
            target=run_native_worker,
            args=(app.state.memory.client, native_jobs, native_stop),
            name="aca-native-memory-worker",
            daemon=True,
        )
        native_thread.start()
    app.state.retriever = Retriever(
        chunk_store,
        embedder,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )
    app.state.indexer = Indexer(
        chunk_store,
        embedder,
        chunk_tokens=settings.chunk_tokens,
        chunk_overlap=settings.chunk_overlap,
    )
    app.state.runs = RunManager(
        lambda: Agent(
            settings=settings, memory=app.state.memory, retriever=app.state.retriever,
            allowed_roots=settings.effective_allowed_workspace_roots,
        )
    )
    log.info("aca %s ready (memory backend: %s)", __version__,
             getattr(app.state.memory, "backend", "?"))
    try:
        yield
    finally:
        if native_stop is not None and native_thread is not None:
            native_stop.set()
            native_thread.join(timeout=5.0)
        app.state.runs.shutdown()


app = FastAPI(title="aca", version=__version__, lifespan=lifespan)
app.add_middleware(ApiAuthMiddleware)


# -- 页面 ------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# -- 运行 ------------------------------------------------------------------

@app.post("/api/runs", status_code=202)
async def start_run(payload: StartRunRequest) -> dict[str, Any]:
    workspace = (payload.workspace or
                 str(app.state.settings.workspace_root / "pending"))
    validated = _allowed_path(workspace, app.state.settings)
    try:
        app.state.settings.assert_trusted_paths_outside_workspace(validated)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    record = app.state.runs.start(
        payload.task, str(validated) if payload.workspace else None,
        project=payload.project, delivery_kind=payload.delivery_kind, strategy=payload.strategy,
    )
    return {"id": record.id, "status": record.status.value}


@app.get("/api/runs")
async def list_runs(limit: int = 30) -> dict[str, Any]:
    return {"runs": [r.summary() for r in app.state.runs.list(limit)]}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    record = app.state.runs.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="no such run")
    return record.detail()


@app.get("/api/approvals")
async def api_list_approvals() -> dict[str, Any]:
    return {"approvals": await asyncio.to_thread(list_approvals, app.state.settings)}


@app.get("/api/approvals/{approval_id}")
async def api_get_approval(approval_id: str) -> dict[str, Any]:
    item = await asyncio.to_thread(get_approval, app.state.settings, approval_id)
    if item is None:
        raise HTTPException(status_code=404, detail="no such pending approval")
    return item


@app.post("/api/approvals/{approval_id}")
async def api_resolve_approval(approval_id: str,
                               decision: ApprovalDecision) -> dict[str, Any]:
    lock = _approval_locks.setdefault(approval_id, threading.Lock())
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="approval already being resolved")
    try:
        item = await asyncio.to_thread(get_approval, app.state.settings, approval_id)
        if item is None:
            raise HTTPException(status_code=404, detail="no such pending approval")
        record = app.state.runs.get(item["run_id"])
        try:
            response = await asyncio.to_thread(
                resolve_approval, app.state.settings, approval_id, decision,
                memory=app.state.memory, retriever=app.state.retriever,
                bus=record.bus if record is not None else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        result = response.pop("result")
        if record is not None:
            record.result = result
            record.status = result.status
        return {**response, "next_approval": await asyncio.to_thread(
            get_approval_for_run, app.state.settings, item["run_id"])}
    finally:
        lock.release()


def get_approval_for_run(settings: Settings, run_id: str) -> dict[str, Any] | None:
    return next((item for item in list_approvals(settings)
                 if item["run_id"] == run_id), None)


@app.websocket("/ws/runs/{run_id}")
async def stream_run(websocket: WebSocket, run_id: str) -> None:
    subprotocol = "aca.v1" if "aca.v1" in websocket.scope.get("subprotocols", []) else None
    await websocket.accept(subprotocol=subprotocol)
    record = app.state.runs.get(run_id)
    if record is None:
        await websocket.send_json({"type": "error", "detail": "no such run"})
        await websocket.close()
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    def forward(event: Any) -> None:
        # 此函数由运行任务的工作线程调用，因此需要切回事件循环。
        loop.call_soon_threadsafe(queue.put_nowait, event.model_dump(mode="json"))

    unsubscribe = record.bus.subscribe(forward, replay=True)
    try:
        while True:
            try:
                payload = await asyncio.wait_for(queue.get(), timeout=1.0)
            except TimeoutError:
                if record.status.terminal and queue.empty():
                    await websocket.send_json(
                        {"type": "run.closed", "data": record.summary()}
                    )
                    break
                continue
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        unsubscribe()
        await _close_quietly(websocket)


async def _close_quietly(websocket: WebSocket) -> None:
    with suppress(RuntimeError):
        await websocket.close()


# -- 记忆 ------------------------------------------------------------------

@app.get("/api/memory")
def list_memory(
    limit: int = 25, q: str | None = None,
    project: str | None = None, status: str = "active",
) -> dict[str, Any]:
    from agent.memory.manual import fact_view, list_project_facts, recall_project_facts

    store = app.state.memory
    try:
        if q:
            outcome = recall_project_facts(
                store, app.state.settings, q, project=project, k=limit
            )
            if outcome.status == "unavailable":
                raise HTTPException(status_code=503, detail="memory_unavailable")
            records = outcome.facts
        else:
            records = list_project_facts(
                store, app.state.settings, project=project, status=status, limit=limit
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "stats": {"backend": "openviking", "count": len(records)},
        "memories": [fact_view(record) for record in records],
    }


@app.get("/api/memory/jobs/{job_id}")
def get_native_memory_job(job_id: str) -> dict[str, Any]:
    """Report the asynchronous outcome of a native session extraction."""
    from agent.memory.native_session import NativeSessionJobs

    job = NativeSessionJobs(app.state.settings.effective_memory_state_path).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such memory job")
    return {"job_id": job.job_id, "status": job.status, "task_id": job.task_id,
            "error": job.error, "scope_id": job.scope_id}


@app.get("/api/memory/audit")
def list_memory_audit(
    limit: int = 100,
    project: str | None = None,
    run_id: str | None = None,
    review_only: bool = False,
) -> dict[str, Any]:
    from agent.memory.audit import read_memory_audit
    from agent.memory.scope import memory_project

    settings = app.state.settings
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
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "project": project_id,
        "review_only": review_only,
        "events": [entry.model_dump(mode="json") for entry in entries],
    }


@app.post("/api/memory", status_code=201)
def add_memory(payload: MemoryRequest) -> dict[str, Any]:
    from agent.memory.manual import remember_project_fact

    try:
        result = remember_project_fact(
            app.state.memory,
            app.state.settings,
            description=payload.description or payload.text,
            content=payload.text,
            fact_type=payload.type,
            why=payload.why,
            how_to_apply=payload.how_to_apply,
            project=payload.project,
            audit_dir=app.state.settings.trace_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.status == "queued":
        return JSONResponse(
            status_code=202, content={"status": "queued", "job_id": result.operation_id}
        )
    if not result.done:
        raise HTTPException(
            status_code=_memory_status_code(result.status),
            detail={
                "status": result.status,
                "error_code": result.error_code,
                "detail": result.detail,
                "memory_id": result.memory_id,
            },
        )
    return {
        "id": result.memory_id,
        "status": result.status,
        "version": result.version,
        "index_ready": result.index_ready,
    }


@app.patch("/api/memory/{memory_id}")
def update_memory(memory_id: str, payload: MemoryUpdateRequest) -> dict[str, Any]:
    """显式修改：必须带 expected_version，版本不符返回 409 而不是覆盖。"""
    from agent.memory.manual import revise_project_fact

    try:
        result = revise_project_fact(
            app.state.memory,
            app.state.settings,
            memory_id,
            expected_version=payload.expected_version,
            description=payload.description,
            content=payload.text,
            why=payload.why,
            how_to_apply=payload.how_to_apply,
            status=payload.status,
            project=payload.project,
            audit_dir=app.state.settings.trace_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.status == "queued":
        return JSONResponse(
            status_code=202, content={"status": "queued", "job_id": result.operation_id}
        )
    if not result.done:
        raise HTTPException(
            status_code=_memory_status_code(result.status),
            detail={
                "status": result.status,
                "error_code": result.error_code,
                "detail": result.detail,
                "version": result.version,
            },
        )
    return {
        "id": memory_id,
        "status": result.status,
        "version": result.version,
        "index_ready": result.index_ready,
    }


@app.get("/api/memory/recall")
def recall_memory(
    q: str, k: int = 4, project: str | None = None
) -> dict[str, Any]:
    """按授权 scope 召回；服务不可用返回 503，索引未就绪如实说明。"""
    from agent.memory.manual import recall_project_facts
    from agent.memory.trace import MemoryTrace

    signals: list[dict[str, Any]] = []
    trace = MemoryTrace(
        app.state.settings.trace_dir,
        retention_days=app.state.settings.memory_trace_retention_days,
    )

    def _record(signal: Any) -> None:
        signals.append(
            {
                "kind": signal.kind,
                "memory_ids": list(signal.memory_ids),
                "reason_code": signal.reason_code,
            }
        )
        trace.emit(
            "recall.review",
            status="review",
            decision="REVIEW",
            reason_code=signal.reason_code,
            memory_id=signal.memory_ids[0] if signal.memory_ids else None,
        )

    try:
        outcome = recall_project_facts(
            app.state.memory,
            app.state.settings,
            q,
            k=k,
            project=project,
            on_signal=_record,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if outcome.status == "unavailable":
        raise HTTPException(status_code=503, detail="memory_unavailable")
    return {
        "status": outcome.status,
        "detail": outcome.detail,
        "dropped": outcome.dropped,
        "review_signals": signals,
        "memories": [
            {
                "id": fact.id,
                "type": fact.metadata.type,
                "status": fact.metadata.status,
                "version": fact.metadata.version,
                "content": fact.content,
                "description": fact.description,
                "source": {
                    "kind": fact.metadata.source.kind,
                    "ref": fact.metadata.source.ref,
                },
            }
            for fact in outcome.facts
        ],
    }


@app.get("/api/memory/candidates")
def list_memory_candidates(
    limit: int = 25, project: str | None = None, status: str = "inbox"
) -> dict[str, Any]:
    """列出自动提取候选；这些候选在确认前不可召回。"""
    from agent.memory.manual import candidate_view, list_candidates

    try:
        records = list_candidates(
            app.state.memory,
            app.state.settings,
            project=project,
            status=status,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"candidates": [candidate_view(record) for record in records]}


@app.post("/api/memory/candidates/{candidate_id}/approve")
def approve_memory_candidate(
    candidate_id: str, project: str | None = None
) -> dict[str, Any]:
    """逐条确认：重新核对 scope/job/证据 → 冲突裁决 → 写入 OpenViking。"""
    from agent.memory.manual import approve_candidate

    try:
        result = approve_candidate(
            app.state.memory, app.state.settings, candidate_id, project=project
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.status == "not_found":
        raise HTTPException(status_code=404, detail="no such candidate")
    body = {
        "candidate_id": candidate_id,
        "status": result.status,
        "decision": result.decision,
        "relation": result.relation,
        "memory_id": result.memory_id,
        "job_id": result.job_id,
        "reason_code": result.reason_code,
    }
    if result.status == "retryable":
        raise HTTPException(status_code=503, detail=body)
    if result.status == "rejected":
        raise HTTPException(status_code=422, detail=body)
    if result.status == "queued":
        return JSONResponse(status_code=202, content=body)
    return body


@app.post("/api/memory/candidates/{candidate_id}/reject")
def reject_memory_candidate(
    candidate_id: str, reason: str = "rejected_by_user"
) -> dict[str, Any]:
    """拒绝候选：不写入 OpenViking。"""
    from agent.memory.manual import reject_candidate

    if not reject_candidate(
        app.state.memory, app.state.settings, candidate_id, reason_code=reason
    ):
        raise HTTPException(status_code=404, detail="no pending candidate")
    return {"candidate_id": candidate_id, "status": "rejected"}


@app.delete("/api/memory/{memory_id}")
def forget_memory(memory_id: str, project: str | None = None) -> dict[str, Any]:
    from agent.memory.manual import forget_project_fact

    store = app.state.memory
    result = forget_project_fact(
        store,
        app.state.settings,
        memory_id,
        project=project,
        audit_dir=app.state.settings.trace_dir,
    )
    if not result.done:
        raise HTTPException(
            status_code=_memory_status_code(result.status),
            detail={
                "status": result.status,
                "error_code": result.error_code,
                "detail": result.detail,
            },
        )
    return {"deleted": memory_id, "status": result.status}


def _memory_status_code(status: str) -> int:
    """把记忆操作结果码映射成 HTTP 状态，调用方据此决定是否重试。"""
    return {
        "conflict": 409,
        "retryable": 503,
        "rejected": 422,
    }.get(status, 500)


# -- 知识库 ----------------------------------------------------------------

@app.get("/api/knowledge")
def knowledge(q: str | None = None, k: int = 6) -> dict[str, Any]:
    retriever = app.state.retriever
    if q:
        try:
            chunks = retriever.search(q, k=k)
        except StaleIndexError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"query": q, "chunks": [c.model_dump(mode="json") for c in chunks]}
    return {
        "stats": retriever.store.stats(),
        "documents": retriever.store.documents()[:200],
    }


@app.post("/api/knowledge/index")
async def index_path(payload: IndexRequest) -> dict[str, Any]:
    target = _allowed_path(payload.path, app.state.settings, index=True)
    if not target.exists():
        raise HTTPException(status_code=400, detail=f"{target} does not exist")
    indexer = app.state.indexer
    report = await asyncio.to_thread(
        indexer.index_directory if target.is_dir() else indexer.index_file, target
    )
    return report.as_dict()


# -- 自省接口 ---------------------------------------------------------------

@app.get("/api/tools")
async def tools() -> dict[str, Any]:
    return {
        "tools": [
            {
                "name": schema["name"],
                "description": schema["description"].split("\n")[0],
                "parameters": sorted(schema["input_schema"].get("properties", {})),
            }
            for schema in tool_registry.schemas()
        ]
    }


@app.get("/api/metrics")
async def metrics() -> dict[str, Any]:
    return {"rollup": metrics_registry.rollup(), "recent": metrics_registry.recent(20)}


@app.get("/api/evals")
async def evals() -> dict[str, Any]:
    reports = sorted(Path("eval_reports").glob("*.json"), reverse=True)
    if not reports:
        return {"report": None}
    return {"report": json.loads(reports[0].read_text(encoding="utf-8")),
            "file": reports[0].name}


@app.get("/api/health")
async def health() -> JSONResponse:
    settings = app.state.settings
    return JSONResponse(
        {
            "version": __version__,
            "model": settings.model,
            "memory_backend": getattr(app.state.memory, "backend", "unknown"),
            "index_backend": getattr(app.state.retriever.store, "backend", "unknown"),
            "llm_configured": settings.has_llm_credentials,
            "tools": len(tool_registry),
        }
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
