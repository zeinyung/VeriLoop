"""Real checkpoint and process boundaries for the durable service view."""

import asyncio
import json
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from types import SimpleNamespace

import httpx
import ormsgpack
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Interrupt
from starlette.datastructures import State
from starlette.websockets import WebSocketDisconnect

from agent.context.storage import cleanup_run
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.runtime_state import read_snapshots
from agent.types import RunStatus, ToolCall
from server.app import app, get_approval, list_approvals
from server.runs import RunManager


def pause(settings, workspace):
    calls = [
        ToolCall(id=key, name="write_file", arguments={"path": path, "content": "ok"})
        for key, path in [("first", "requirements.txt"), ("second", "pyproject.toml")]
    ]
    agent = Agent(settings=settings, llm=ScriptedClient([LLMResponse(tool_calls=calls)]))
    result = agent.run("write files", strategy="react", run_id="race", workspace=workspace)
    assert result.status == RunStatus.ACTING, result.summary
    assert get_approval(settings, "race:first")


def test_stale_approval_process_barrier(settings):
    root = settings.workspace_root / "repo"
    pause(settings, root)
    worker = """
from pathlib import Path
import sys
from agent.config import Settings
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from server.app import get_approval
settings = Settings(_env_file=None, trace_dir=Path(sys.argv[1]), sandbox="local")
item = get_approval(settings, "race:first")
assert item
print("ready", flush=True)
input()
try:
    Agent(settings=settings, llm=ScriptedClient()).run(
        item["task"], workspace=item["workspace"], run_id="race",
        resume={"approval_id":item["id"], "approved":True})
except ValueError as exc:
    assert "approval" in str(exc)
else:
    raise AssertionError("stale approval accepted")
"""
    with subprocess.Popen(
        [sys.executable, "-B", "-c", worker, str(settings.trace_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            assert proc.stdout.readline().strip() == "ready"
            result = Agent(settings=settings, llm=ScriptedClient()).run(
                "write files",
                workspace=root,
                run_id="race",
                resume={"approval_id": "race:first", "approved": False},
            )
            assert result.status == RunStatus.ACTING
            assert get_approval(settings, "race:second")
            before = {
                p: p.stat().st_mtime_ns
                for p in settings.trace_dir.rglob("*")
                if p.is_file() and p.suffix in {".jsonl", ".sqlite"}
            }
            proc.communicate("\n", timeout=35)
            assert all(p.stat().st_mtime_ns == mtime for p, mtime in before.items())
            assert not (root / "pyproject.toml").exists()
            assert proc.returncode == 0
            assert get_approval(settings, "race:second")
        finally:
            if proc.poll() is None:
                proc.kill()


@pytest.fixture
def client(settings, monkeypatch):
    manager = RunManager(lambda: pytest.fail("query started Agent"))
    settings.api_token = "local"
    monkeypatch.setattr("server.app.get_settings", lambda: settings)
    state = State(dict(
        settings=settings, runs=manager, memory=None, retriever=SimpleNamespace(store=None)
    ))
    monkeypatch.setattr(app, "state", state)
    yield TestClient(app, headers={"Authorization": "Bearer local"})
    manager.shutdown()


def test_review_uses_original_diff_and_distinguishes_stale_write(settings, client, monkeypatch):
    root = settings.workspace_root / "repo"
    root.mkdir(parents=True)
    path = root / "requirements.txt"
    path.write_text("v1")
    pause(settings, root)
    path.write_text("v3")
    monkeypatch.setattr(app.state, "retriever", None)
    # Use the actual API, graph, checkpoints and writes with a local scripted model.
    import server.app as service

    monkeypatch.setattr(service, "Agent", lambda **kw: Agent(llm=ScriptedClient(), **kw))
    item = client.get("/api/approvals/race:first").json()
    assert item["can_approve"]
    assert "-v1" in item["preview"]["diff"] and "+ok" in item["preview"]["diff"]
    assert "v3" not in item["preview"]["diff"]
    first = client.post("/api/approvals/race:first", json={"approved": True})
    assert first.json()["next_approval"]["id"] == "race:second"
    assert first.json()["next_approval"]["preview"]["operation"] == "create"
    second = client.post("/api/approvals/race:second", json={"approved": False, "reason": "no"})
    assert second.json()["stale_calls"] == ["first"]
    assert path.read_text() == "v3" and not (root / "pyproject.toml").exists()
    assert client.post("/api/approvals/race:first", json={"approved": True}).status_code == 404


@pytest.mark.parametrize(
    "content", ["password=SAMPLE_PRIVATE", "line\n" * 1800], ids=["secret", "large"]
)
def test_incomplete_review_blocks_web_approval(settings, client, content):
    root = settings.workspace_root / "repo"
    root.mkdir(parents=True)
    (root / "requirements.txt").write_text("access_token=ORIGINAL_SECRET")
    call = ToolCall(
        id="edit", name="write_file", arguments={"path": "requirements.txt", "content": content}
    )
    Agent(settings=settings, llm=ScriptedClient([LLMResponse(tool_calls=[call])])).run(
        "write files", strategy="react", run_id="review", workspace=root
    )
    url = "/api/approvals/review:edit"
    item = client.get(url)
    assert not item.json()["can_approve"]
    assert item.json()["review_issue"] == ("too_large" if len(content) > 2000 else "redacted")
    assert item.json()["args"] == {"path": "requirements.txt"}
    assert "SAMPLE_PRIVATE" not in item.text and "ORIGINAL_SECRET" not in item.text
    assert client.post(url, json={"approved": True}).status_code == 409
    assert get_approval(settings, "review:edit")


def test_command_review_exposes_execution_context(settings, client):
    call = ToolCall(id="cmd", name="run_command", arguments={"command": "echo ok", "timeout": 61})
    settings.shell_timeout = 20
    Agent(settings=settings, llm=ScriptedClient([LLMResponse(tool_calls=[call])])).run(
        "run command", strategy="react", run_id="review", workspace=settings.workspace_root / "repo"
    )
    item = client.get("/api/approvals/review:cmd").json()
    assert item["can_approve"] and item["args"]["command"] == "echo ok"
    assert item["preview"]["sandbox"] == "local" and item["preview"]["timeout"] == 61


def test_restart_and_scope(settings, client):
    pause(settings, settings.workspace_root / "repo")
    assert len(list_approvals(settings)) == 1
    assert client.get("/api/runs/race?view=durable").status_code == 200
    settings.allowed_workspace_roots = [settings.workspace_root / "another"]
    assert client.get("/api/approvals").json() == {"approvals": []}
    assert client.get("/api/approvals/race:first").status_code == 404
    assert client.get("/api/runs/race?view=durable").status_code == 404


def seed(settings, rid="saved", version=1, *, pending=False, payload=None, **updates):
    settings.trace_dir.mkdir(exist_ok=True, parents=True)
    trusted = dict(
        workspace=str(settings.workspace_root.resolve() / rid),
        version=version,
        checks=[],
        protected_tests={},
        run_id=rid,
    )
    if version >= 2:
        trusted["contract"] = {"delivery_kind": "execute"}
    values = dict(task="inspect", trusted_run=trusted, status="succeeded", finished=True)
    values.update(updates)
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = values
    with closing(sqlite3.connect(settings.trace_dir / "checkpoints.sqlite")) as db:
        saver = SqliteSaver(db)
        cfg = saver.put(
            {"configurable": {"thread_id": rid, "checkpoint_ns": ""}}, checkpoint, {}, {}
        )
        if pending:
            saver.put_writes(
                cfg,
                [
                    (
                        "__interrupt__",
                        [
                            Interrupt(
                                payload
                                or {
                                    "call_id": "call",
                                    "tool": "write_file",
                                    "args": {"password": "must-hide"},
                                }
                            )
                        ],
                    )
                ],
                "task",
            )
    return checkpoint["id"]


def test_legacy_docker_approval_preserves_workspace_and_history(settings, client):
    settings.sandbox = "docker"
    root = settings.workspace_root.resolve() / "saved"
    root.mkdir(parents=True)
    (root / "work.txt").write_text("saved")
    trusted = dict(
        version=1,
        sandbox="docker",
        run_id="saved",
        workspace=str(root),
        checks=[],
        protected_tests={},
    )
    cid = seed(settings, pending=True, trusted_run=trusted, status="acting", finished=False)
    url = "/api/approvals/saved:call"
    item = client.get(url).json()
    assert not item["can_approve"] and item["review_issue"] == "docker_image_id_missing"
    for approved in (True, False):
        assert client.post(url, json={"approved": approved}).status_code == 409
    with pytest.raises(ValueError, match="docker_image_id_missing"):
        Agent(settings=settings, llm=ScriptedClient()).run(
            "inspect", run_id="saved", workspace=root, resume={}
        )
    assert (root / "work.txt").read_text() == "saved"
    assert read_snapshots(settings.trace_dir, "saved")["saved"].checkpoint_id == cid


def test_sensitive_path_hides_file_arguments_and_preview(settings, client):
    seed(
        settings,
        pending=True,
        payload={
            "call_id": "call",
            "tool": "write_file",
            "args": {"path": ".env", "content": "private-fragment"},
            "preview": {"diff": "+private-fragment"},
        },
    )
    response = client.get("/api/approvals/saved:call")
    assert response.json()["review_issue"] == "sensitive"
    assert "private-fragment" not in response.text
    assert "private-fragment" not in client.get("/api/approvals").text
    assert client.post("/api/approvals/saved:call", json={"approved": True}).status_code == 409


def interrupted_run(settings):
    root = settings.workspace_root / "recovery"
    root.mkdir(parents=True)
    (root / "a.py").write_text("x = 42")

    def stop(*args):
        raise RuntimeError("simulated stop after read")

    model = ScriptedClient(
        [LLMResponse(tool_calls=[ToolCall(name="read_file", arguments={"path": "a.py"})])],
        responder=stop,
    )
    result = Agent(settings=settings, llm=model).run(
        "inspect a.py",
        workspace=root,
        run_id="recover",
        strategy="react",
        project="my-scope",
        delivery_kind="read_only",
    )
    assert "simulated stop" in result.error
    return read_snapshots(settings.trace_dir, "recover")["recover"]


def resuming_agent(monkeypatch):
    import server.app as service

    model = ScriptedClient(
        [
            LLMResponse(tool_calls=[ToolCall(name="submit_result", arguments={"summary": "42"})]),
            LLMResponse(text="42"),
        ]
    )
    monkeypatch.setattr(service, "Agent", lambda **kw: Agent(llm=model, **kw))
    return model


def test_explicit_resume_after_restart(settings, client, monkeypatch):
    snap = interrupted_run(settings)
    model = resuming_agent(monkeypatch)
    monkeypatch.setattr(app.state, "retriever", None)
    url = "/api/runs/recover"
    view = client.get(url + "?view=durable").json()
    assert view["state"] == "indeterminate" and view["resume"]["readiness"] == "candidate"
    assert view["checkpoint_id"] == snap.checkpoint_id
    assert not model.calls
    assert client.post(url + "/resume", json={"strategy": "legacy"}).status_code == 422
    assert client.post(url + "/resume", json={"checkpoint_id": "old"}).status_code == 409
    assert app.state.runs.get("recover") is None
    assert not model.calls
    response = client.post(url + "/resume", json={"checkpoint_id": snap.checkpoint_id})
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "succeeded", response.text
    final = client.get(url + "?view=durable").json()
    assert final["state"] == "terminal" and final["iterations"] == 2
    events = [event for event in final["events"] if event["type"] == "run.resumed"]
    assert [event["data"]["checkpoint_id"] for event in events] == [snap.checkpoint_id]
    assert client.post(url + "/resume").status_code == 409
    assert len(model.calls) == 2


def test_resume_conflicts_and_visibility(settings, client):
    pause(settings, settings.workspace_root / "repo")
    assert client.post("/api/runs/race/resume").status_code == 409
    assert get_approval(settings, "race:first")
    seed(
        settings,
        rid="manual",
        pending=True,
        payload={
            "call_id": "call",
            "kind": "unknown_side_effect",
            "tool": "run_command",
        },
    )
    assert client.post("/api/runs/manual/resume").status_code == 409
    view = client.get("/api/runs/manual?view=durable").json()
    assert view["resume"] == {"readiness": "blocked", "reason": "manual_review"}
    seed(settings, rid="ambiguous", status="acting", finished=False)
    assert client.post("/api/runs/ambiguous/resume").status_code == 409
    assert client.post("/api/runs/absent/resume").status_code == 404
    settings.allowed_workspace_roots = [settings.workspace_root / "another"]
    assert client.post("/api/runs/race/resume").status_code == 404


def test_resume_limits_and_ledger(settings, client, monkeypatch):
    from agent.context.usage import UsageLedger
    from agent.types import Usage

    settings.usd_budget = 0.25
    snap = interrupted_run(settings)
    assert snap.values["trusted_run"]["project"] == "my-scope"
    settings.usd_budget = 0
    settings.max_iterations = 99
    model = resuming_agent(monkeypatch)
    monkeypatch.setattr(app.state, "retriever", None)
    ledger = UsageLedger(settings.trace_dir, "recover", Usage())
    ledger.record("act", Usage(usd=0.26))
    response = client.post("/api/runs/recover/resume")
    assert response.status_code == 409, response.text
    assert not model.calls
    assert settings.usd_budget == 0 and settings.max_iterations == 99
    current = read_snapshots(settings.trace_dir, "recover")["recover"]
    assert current.checkpoint_id == snap.checkpoint_id


def test_resume_reconciles_usage_and_excludes_second_caller(settings, client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from agent.context.usage import UsageLedger
    from agent.types import Usage

    snap = interrupted_run(settings)
    root = settings.workspace_root / "recovery"
    (root / "a.py").write_text("x = 43")
    ledger = UsageLedger(settings.trace_dir, "recover", Usage())
    ledger.record("act", Usage(usd=0.02))
    entered, release = threading.Event(), threading.Event()
    original = Agent._run_owned
    calls = []

    def barrier(self, *args, **kwargs):
        calls.append(kwargs["run_id"])
        entered.set()
        assert release.wait(10)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "_run_owned", barrier)
    monkeypatch.setattr(app.state, "retriever", None)
    resuming_agent(monkeypatch)
    url = "/api/runs/recover/resume"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.post, url)
        try:
            assert entered.wait(5)
            assert client.post(url).status_code == 409
            view = client.get("/api/runs/recover?view=durable").json()
            assert view["state"] == "executing"
        finally:
            release.set()
        response = future.result(20)
    assert calls == ["recover"] and response.status_code == 200, response.text
    assert response.json()["status"] != "succeeded"  # Changed workspace voids read-only delivery.
    current = read_snapshots(settings.trace_dir, "recover")["recover"]
    assert current.checkpoint_id != snap.checkpoint_id
    assert current.values["usage"]["usd"] == pytest.approx(0.02)
    assert current.values["iterations"] >= 2


def test_resume_rejects_stale_checkpoint_before_workspace_setup(settings, client, monkeypatch):
    from server.run_views import resume_target

    original = interrupted_run(settings)
    target = resume_target(settings, "recover")
    assert target["checkpoint_id"] == original.checkpoint_id
    seed(settings, rid="recover", pending=True)

    def forbidden(*args, **kwargs):
        pytest.fail("stale resume initialized workspace")

    monkeypatch.setattr("agent.loop.Workspace", forbidden)
    with pytest.raises(ValueError, match="checkpoint_changed"):
        Agent(settings=settings, llm=ScriptedClient()).run(
            target["task"],
            workspace=target["workspace"],
            run_id="recover",
            resume_checkpoint_id=target["checkpoint_id"],
        )


@pytest.mark.parametrize("tool", ["append_file", "run_python"])
def test_resume_between_effect_and_intent_post(tool, settings, client, monkeypatch):
    from agent.graph.nodes.tools import ToolExecutionNode

    root = settings.workspace_root / "effects"
    target = root / "hit.txt"
    args = (
        {"path": "hit.txt", "content": "hit"}
        if tool == "append_file"
        else {"code": "from pathlib import Path; Path('hit.txt').open('a').write('hit')"}
    )
    original = ToolExecutionNode._append_intent

    def interrupt_post(self, record):
        if record["phase"] == "post":
            raise RuntimeError("stop after effect")
        return original(self, record)

    model = ScriptedClient(
        [LLMResponse(tool_calls=[ToolCall(id="effect", name=tool, arguments=args)])]
    )
    with monkeypatch.context() as patch:
        patch.setattr(ToolExecutionNode, "_append_intent", interrupt_post)
        result = Agent(settings=settings, llm=model).run(
            "append once", workspace=root, run_id="effects", strategy="react"
        )
    assert "stop after effect" in result.error
    assert target.read_text().strip() == "hit"
    monkeypatch.setattr(app.state, "retriever", None)
    followup = ScriptedClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="write_file",
                        arguments={"path": "requirements.txt", "content": "ok"},
                    )
                ]
            )
        ]
    )
    monkeypatch.setattr("server.app.Agent", lambda **kw: Agent(llm=followup, **kw))
    response = client.post("/api/runs/effects/resume")
    assert response.status_code == 200, response.text
    assert target.read_text().strip() == "hit"
    pending = read_snapshots(settings.trace_dir, "effects")["effects"].approval
    if tool == "run_python":
        assert pending["kind"] == "unknown_side_effect" and not followup.calls
    else:
        assert pending["call_id"] == "write" and len(followup.calls) == 1
    assert client.post("/api/runs/effects/resume").status_code == 409


def test_resume_cli(settings, monkeypatch):
    from typer.testing import CliRunner

    import agent.cli as cli

    interrupted_run(settings)
    model = resuming_agent(monkeypatch)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    def disabled(*_args):
        pytest.fail("resume enabled a backend disabled on the original run")

    monkeypatch.setattr("agent.memory.store.build_memory_store", disabled)
    monkeypatch.setattr("agent.rag.retriever.build_retriever", disabled)
    result = CliRunner().invoke(cli.app, ["runs", "resume", "recover"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "succeeded" in result.output and len(model.calls) == 2
    assert CliRunner().invoke(cli.app, ["runs", "resume", "recover"]).exit_code == 1


def test_manual_review_and_expiry_cannot_be_approved(settings, client):
    for kind in ("unknown_side_effect", "check_execution_approval"):
        manual = kind == "unknown_side_effect"
        seed(
            settings,
            rid=kind,
            pending=True,
            payload={
                "call_id": "call",
                "kind": kind,
                "tool": "run_check",
                "reason": "operation interrupted",
                "expires_at": None if manual else 1,
            },
        )
        url = f"/api/approvals/{kind}:call"
        item = client.get(url).json()
        assert not item["can_approve"]
        assert item["review_issue"] == ("manual_review" if manual else "expired")
        assert client.post(url, json={"approved": True}).status_code == 409
        if kind == "unknown_side_effect":
            assert client.post(url, json={"approved": False}).status_code == 409
        assert client.get(url).status_code == 200


def test_projection_old_schema_corruption_and_latest_only(settings, client, monkeypatch):
    import agent.runtime_state as runtime

    for rid in (
        "ok",
        "failed",
        "aborted",
        "next",
        "unknown",
        "bad",
        "missing",
        "future",
        "pending",
    ):
        seed(settings, rid)
    latest = seed(settings, "ok", 2)
    seed(settings, "failed", status="failed")
    seed(settings, "aborted", status="aborted", run_ended=True)
    seed(settings, "next", **{"branch:to:summarise": None})
    seed(settings, "unknown", status="not-a-status")
    seed(settings, "missing", trusted_run=None, pending=True)
    seed(settings, "future", 99, pending=True)
    seed(settings, "pending", pending=True)
    path = settings.trace_dir / "checkpoints.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("ALTER TABLE writes DROP COLUMN task_path")
        db.execute("UPDATE checkpoints SET checkpoint=x'ff' WHERE thread_id='bad'")
        db.commit()
    (settings.trace_dir / "missing.jsonl").write_text(
        json.dumps({"type": "run.started", "data": {"workspace": str(settings.workspace_root)}})
    )
    counted = []
    decode = runtime._snapshot

    def count(*args):
        counted.append(args[0])
        return decode(*args)

    monkeypatch.setattr(runtime, "_snapshot", count)
    result = client.get("/api/runs/ok?view=durable").json()
    assert counted == [latest]
    assert result["created_at"] is result["duration_s"] is result["usd"] is None
    assert "trusted_run" not in result and "messages" not in result
    counted.clear()
    items = client.get("/api/runs?view=durable").json()
    assert len(counted) == 9
    rows = {i["id"]: i for i in items["runs"]}
    assert all(rows[k]["state"] == "terminal" for k in ("ok", "failed", "aborted"))
    assert rows["next"]["state"] == "indeterminate"
    assert rows["unknown"]["status"] is None
    assert rows["pending"]["state"] == "awaiting_approval"
    assert rows["future"]["state"] == "unavailable" and rows["future"]["task"] is None
    assert "bad" not in rows and "missing" not in rows
    assert client.get("/api/approvals/missing:call").status_code == 404
    assert client.get("/api/runs?view=durable&limit=0").status_code == 422
    assert client.get("/api/runs?view=durable&limit=1").json()["truncated"]
    [item] = client.get("/api/approvals").json()["approvals"]
    assert item["id"] == "pending:call" and "must-hide" not in str(item)


def test_readonly_no_reconstruction_or_application_writes(settings, client, monkeypatch, tmp_path):
    import builtins
    import importlib
    import io

    import agent.runtime_state as runtime

    seed(settings, pending=True)
    seed(settings, "unsafe")
    path = settings.trace_dir / "checkpoints.sqlite"
    tag = ormsgpack.Ext(2, ormsgpack.packb(["test_side_effect", "Create", {}]))
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "UPDATE checkpoints SET checkpoint=? WHERE thread_id='unsafe'",
            (ormsgpack.packb({"channel_values": {"x": tag}}),),
        )
        db.commit()

    def files():
        return {
            p: (p.stat().st_mtime_ns, p.read_bytes())
            for p in settings.trace_dir.rglob("*")
            if p.is_file() and not p.name.endswith(("-shm", "-wal"))
        }

    before = files()
    sql = []
    connect = sqlite3.connect

    def readonly(database, **kwargs):
        assert database.endswith("?mode=ro") and kwargs["uri"]
        db = connect(database, **kwargs)
        db.set_trace_callback(sql.append)
        return db

    monkeypatch.setattr(runtime.sqlite3, "connect", readonly)

    def fail(*args, **kwargs):
        pytest.fail("unexpected setup, reconstruction or execution")

    monkeypatch.setattr(SqliteSaver, "setup", fail)
    monkeypatch.setattr(Agent, "__init__", fail)
    monkeypatch.setattr(ScriptedClient, "complete", fail)
    original = importlib.import_module

    def guarded(name, *args, **kwargs):
        assert name != "test_side_effect"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", guarded)

    def watch(fn):
        def checked(file, mode="r", *args, **kwargs):
            if str(settings.trace_dir) in str(file):
                assert not set(mode) & set("wax+")
            return fn(file, mode, *args, **kwargs)

        return checked

    for module in (builtins, io):
        monkeypatch.setattr(module, "open", watch(module.open))
    assert read_snapshots(settings.trace_dir)["unsafe"].invalid
    assert client.get("/api/runs/saved?view=durable").status_code == 200
    assert client.get("/api/approvals").status_code == 200
    assert files() == before
    assert sql and all(q.strip().upper().startswith(("SELECT", "BEGIN")) for q in sql)


def test_cleanup_beats_cache_across_interruption(settings, client, monkeypatch):
    from agent.types import RunResult

    seed(settings)
    manager = app.state.runs
    manager.resume(
        {"run_id": "saved", "task": "inspect", "workspace": str(settings.workspace_root / "saved")},
        lambda _: RunResult(task="inspect", run_id="saved", status=RunStatus.SUCCEEDED),
    )
    assert cleanup_run(settings, "saved")["eligible"]
    original = SqliteSaver.delete_thread

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(SqliteSaver, "delete_thread", fail)
    with pytest.raises(OSError, match="interrupted"):
        cleanup_run(settings, "saved", execute=True)
    for phase in ("cleaning", "deleted"):
        assert client.post("/api/runs/saved/resume").status_code == 404
        assert client.get("/api/runs/saved").status_code == 404
        assert client.get("/api/runs?view=durable").json()["runs"] == []
        item = client.get("/api/runs/saved?view=durable").json()
        assert item["state"] == phase and "task" not in item and not item["live"]
        with pytest.raises(ValueError, match="cleanup"):
            Agent(settings=settings, llm=ScriptedClient()).run("inspect", run_id="saved", resume={})
        monkeypatch.setattr(SqliteSaver, "delete_thread", original)
        assert cleanup_run(settings, "saved", execute=True)["deleted"]


def test_database_unreadable_and_absent(settings, client):
    assert client.get("/api/runs?view=durable").json()["runs"] == []
    assert not settings.trace_dir.exists()
    settings.trace_dir.mkdir()
    (settings.trace_dir / "checkpoints.sqlite").write_bytes(b"broken" * 100)
    for url in ["/api/runs?view=durable", "/api/runs/missing?view=durable", "/api/approvals"]:
        assert client.get(url).status_code == 503


async def test_slow_snapshot_keeps_health_responsive(client, monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    def block(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return []

    monkeypatch.setattr("server.app.views", block)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=client.headers
    ) as http:
        slow = asyncio.create_task(http.get("/api/runs?view=durable"))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert (await http.get("/api/health")).status_code == 200
            assert not slow.done()
        finally:
            release.set()
        assert (await slow).status_code == 200


@pytest.mark.parametrize("paused", [True, False])
def test_active_ws_eviction_reconnect(settings, client, monkeypatch, paused):
    from concurrent.futures import ThreadPoolExecutor

    from agent.observability.events import EventType
    from agent.types import RunResult

    monkeypatch.setattr("server.runs.MAX_KEPT_RUNS", 0)
    seed(settings, pending=paused)
    ready, release = threading.Event(), threading.Event()
    manager = app.state.runs

    def invoke(bus):
        ready.set()
        assert release.wait(10)
        bus.emit(EventType.WARNING, message="local")
        return RunResult(
            run_id="saved",
            task="inspect",
            status=RunStatus.ACTING if paused else RunStatus.SUCCEEDED,
        )

    item = {
        "run_id": "saved",
        "task": "inspect",
        "workspace": str(settings.workspace_root / "saved"),
    }
    url = "/ws/runs/saved?view=durable"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(manager.resume, item, invoke)
        try:
            assert ready.wait(5)
            with pytest.raises(ValueError, match="active"):
                manager.resume(item, invoke)
            with client.websocket_connect(url, headers=client.headers) as ws:
                first = ws.receive_json()
                assert first["type"] == "run.snapshot" and first["data"]["live"]
                assert first["data"]["state"] == "executing"
                release.set()
                future.result(timeout=5)
                assert manager.get("saved") is None
                assert ws.receive_json()["type"] == "run.warning"
                closed = ws.receive_json()
                assert closed["type"] == "run.closed"
                assert closed["data"]["terminal"] is (not paused)
                assert closed["data"]["close_reason"] == (
                    "awaiting_approval" if paused else "terminal"
                )
        finally:
            release.set()
    with client.websocket_connect(url, headers=client.headers) as ws:
        snapshot = ws.receive_json()["data"]
        assert not snapshot["live"] and snapshot["state"] == closed["data"]["state"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_two_services_lock_and_killed_owner(settings, client, monkeypatch):
    pause(settings, settings.workspace_root / "repo")
    code = """
from pathlib import Path
from agent.loop import Agent
from agent.llm.scripted import ScriptedClient
import os
import signal
import sys
from fastapi.testclient import TestClient
from agent.config import Settings
from agent.context.ownership import run_lock
from server import app as module
from server.runs import RunManager
s=Settings(_env_file=None,trace_dir=Path(sys.argv[1]),workspace_root=Path(sys.argv[2]),api_token="local",sandbox="local")
module.get_settings=lambda:s
app=module.app
app.state.settings=s
app.state.runs=RunManager(lambda:None)
client=TestClient(app,headers={"Authorization":"Bearer local"})
def blocked_model(*args):
    print(snapshot["checkpoint_id"],flush=True)
    assert input()=="kill"
    # On Windows the venv executable can be a launcher. Terminate the
    # interpreter holding the lock, without unwinding its Python frames.
    os.kill(os.getpid(),signal.SIGTERM)
    raise AssertionError("process should have stopped")

with run_lock(s.trace_dir,"race"):
    snapshot=client.get("/api/runs/race?view=durable").json()
    assert snapshot["execution"]=="not_local"
    assert snapshot["pending_approval_id"]=="race:first"
    Agent(settings=s,llm=ScriptedClient(responder=blocked_model)).run(
        "inspect",run_id="unfinished",strategy="react")
"""
    monkeypatch.setattr("server.app.Agent", lambda **kw: Agent(**kw, llm=ScriptedClient()))
    with subprocess.Popen(
        [sys.executable, "-B", "-c", code, str(settings.trace_dir), str(settings.workspace_root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as owner:
        try:
            cid = owner.stdout.readline().strip()
            assert cid and client.get("/api/runs/race?view=durable").json()["checkpoint_id"] == cid
            assert (
                client.post("/api/approvals/race:first", json={"approved": True}).status_code == 409
            )
            assert get_approval(settings, "race:first")
            assert not (settings.workspace_root / "repo" / "requirements.txt").exists()
            url = "/api/runs/unfinished?view=durable"
            before = client.get(url)
            assert before.status_code == 200, before.text
            assert before.json()["state"] == "indeterminate"
            assert before.json()["resume"]["readiness"] == "candidate"
            assert client.post("/api/runs/unfinished/resume").status_code == 409
            assert app.state.runs.get("unfinished") is None
            owner.communicate("kill\n", timeout=15)
            assert owner.returncode not in (None, 0)
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.communicate(timeout=10)
    after = client.get(url)
    assert after.status_code == 200, after.text
    assert after.json()["checkpoint_id"] == before.json()["checkpoint_id"]
    assert after.json()["state"] == "indeterminate"
    assert app.state.runs.get("race") is None
    monkeypatch.setattr(app.state, "retriever", None)
    model = ScriptedClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="new",
                        name="write_file",
                        arguments={"path": "requirements.txt", "content": "ok"},
                    )
                ]
            )
        ]
    )
    monkeypatch.setattr("server.app.Agent", lambda **kw: Agent(**kw, llm=model))
    resumed = client.post("/api/runs/unfinished/resume")
    assert resumed.status_code == 200 and get_approval(settings, "unfinished:new")
    assert not (settings.workspace_root / "unfinished" / "requirements.txt").exists()
    assert client.post("/api/runs/unfinished/resume").status_code == 409
    assert len(model.calls) == 1
    # Only the current decision can advance the real scripted graph.
    result = client.post("/api/approvals/race:first", json={"approved": False})
    assert result.status_code == 200 and result.json()["next_approval"]["id"] == "race:second"
    assert app.state.runs.get("race").activity is None


def test_initialization_failure_and_no_checkpoint(settings, client, monkeypatch):
    def fail():
        raise ValueError("cannot initialize")

    monkeypatch.setattr(app.state.runs, "_agent_factory", fail)
    record = app.state.runs.start("inspect")
    with pytest.raises(ValueError, match="initialize"):
        record.future.result(5)
    data = client.get(f"/api/runs/{record.id}?view=durable").json()
    assert data["state"] == "unavailable" and not data["live"]
    assert data["status"] is None and data["last_attempt"]["status"] == "aborted"
    assert not settings.trace_dir.exists()


def test_live_attempt_failure_keeps_checkpoint_and_history_is_inert(settings, client):
    from agent.types import RunResult

    seed(settings, pending=True)
    trace = settings.trace_dir / "saved.jsonl"
    event = {"type": "run.finished", "data": {"status": "failed"}, "seq": 1, "run_id": "saved"}
    trace.write_text("bad\n" + (json.dumps(event) + "\n") * 105)
    manager = app.state.runs
    manager.resume(
        {"run_id": "saved", "task": "inspect", "workspace": str(settings.workspace_root / "saved")},
        lambda _: RunResult(run_id="saved", task="inspect", status=RunStatus.ABORTED),
    )
    data = client.get("/api/runs/saved?view=durable").json()
    assert data["last_attempt"]["status"] == "aborted"
    assert data["state"] == "awaiting_approval" and not data["live"]
    assert len(data["events"]) == 100 and data["events_truncated"]
    assert manager.get("saved").bus.history() == []


def test_scripted_completion_and_hard_stop(settings, client):
    from agent.graph.verification_types import CheckSpec

    root = settings.workspace_root / "demo"
    root.mkdir(parents=True)
    (root / "test_basic.py").write_text("def test_basic():\n    assert True\n")
    checks = [
        CheckSpec(
            check_id="required_unit_tests",
            name="unit",
            tool="run_tests",
            command_template=[sys.executable, "-m", "pytest", "-q"],
            source="task_meta",
        )
    ]
    for key, status in [("demo", RunStatus.SUCCEEDED), ("ceiling", RunStatus.ABORTED)]:
        if key == "ceiling":
            settings.max_iterations = 1
        result = Agent(
            settings=settings, _evaluation_gate_override=True, llm=ScriptedClient.demo()
        ).run("write fizzbuzz", run_id=key, workspace=root, task_checks=checks)
        assert result.status == status
        data = client.get(f"/api/runs/{key}?view=durable").json()
        assert data["state"] == "terminal" and data["status"] == status.value, data


def test_stale_http_conflict_before_owned_execution(settings, client, monkeypatch):
    root = settings.workspace_root / "repo"
    pause(settings, root)
    original = Agent.run

    def advance(self, *args, **kwargs):
        original(
            Agent(settings=settings, llm=ScriptedClient()),
            "write files",
            workspace=root,
            run_id="race",
            resume={"approval_id": "race:first", "approved": False},
        )
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "run", advance)
    response = client.post("/api/approvals/race:first", json={"approved": True})
    assert response.status_code == 409
    assert get_approval(settings, "race:second")
    assert not (root / "pyproject.toml").exists()
    assert app.state.runs.get("race") is None


def test_concurrent_resume_only_one_owned_invocation(settings, client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    pause(settings, settings.workspace_root / "repo")
    monkeypatch.setattr(app.state, "retriever", None)
    monkeypatch.setattr("server.app.Agent", lambda **kw: Agent(**kw, llm=ScriptedClient()))
    entered, release = threading.Event(), threading.Event()
    original = Agent._run_owned
    calls = []

    def barrier(self, *args, **kwargs):
        calls.append(kwargs["run_id"])
        entered.set()
        assert release.wait(8)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Agent, "_run_owned", barrier)
    url = "/api/approvals/race:first"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.post, url, json={"approved": False})
        try:
            assert entered.wait(5)
            assert client.post(url, json={"approved": True}).status_code == 409
            view = client.get("/api/runs/race?view=durable").json()
            assert view["state"] == "executing" and view["resume"]["readiness"] == "blocked"
        finally:
            release.set()
        assert future.result(10).status_code == 200
    assert calls == ["race"] and get_approval(settings, "race:second")


def test_changed_workspace_and_linked_db_rejected(settings, client, monkeypatch):
    from pathlib import Path

    seed(settings, pending=True)
    original = Path.resolve
    workspace = settings.workspace_root / "saved"
    database = settings.trace_dir / "checkpoints.sqlite"
    # Simulate a directory retargeted after authorization without requiring Windows link rights.
    targets = {workspace: settings.workspace_root / "different"}

    def resolve(self, *args, **kwargs):
        return targets.get(self, original(self, *args, **kwargs))

    monkeypatch.setattr(Path, "resolve", resolve)
    assert client.get("/api/runs/saved?view=durable").status_code == 404
    assert client.get("/api/approvals/saved:call").status_code == 404
    assert client.post("/api/approvals/saved:call", json={"approved": True}).status_code == 404
    targets[database] = settings.trace_dir / "different.sqlite"
    assert client.get("/api/runs?view=durable").status_code == 503
