"""P6-4 API boundary, authentication and durable approval entry tests."""

from __future__ import annotations

import base64
import json
import time

import pytest
from fastapi.testclient import TestClient
from ov_fakes import FakeOpenViking, make_store
from starlette.websockets import WebSocketDisconnect

from agent.config import get_settings
from server.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ACA_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setenv("ACA_ALLOWED_WORKSPACE_ROOTS", f'["{tmp_path.as_posix()}"]')
    runtime = tmp_path.parent / f"{tmp_path.name}-runtime"
    monkeypatch.setenv("ACA_TRACE_DIR", str(runtime))
    monkeypatch.setenv("ACA_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    monkeypatch.setenv("ACA_EMBEDDING_PROVIDER", "hashing")
    monkeypatch.setenv("ACA_MEMORY_STATE_PATH", str(runtime / "memory.sqlite3"))
    monkeypatch.setenv("ACA_API_TOKEN", "test-secret")
    fake = FakeOpenViking()
    monkeypatch.setattr(
        "agent.memory.store.build_memory_store",
        lambda settings=None: make_store(settings, fake),
    )
    get_settings.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()


def _auth() -> dict[str, str]:
    return {"Authorization": "Bearer test-secret"}


def test_service_rejects_overlap_before_memory_backend(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("ACA_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setenv("ACA_ALLOWED_WORKSPACE_ROOTS", f'["{tmp_path.as_posix()}"]')
    monkeypatch.setenv("ACA_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("ACA_MEMORY_STATE_PATH", str(tmp_path / "memory.sqlite3"))
    get_settings.cache_clear()

    def unexpected_memory(_settings):
        pytest.fail("memory backend was created before the path check")

    monkeypatch.setattr("agent.memory.store.build_memory_store", unexpected_memory)
    with pytest.raises(ValueError, match="ACA_TRACE_DIR"), TestClient(app):
        pass
    get_settings.cache_clear()


def test_api_new_run_rejects_overlap_with_400(client, tmp_path, monkeypatch):
    workspace = tmp_path / "workspaces" / "project"
    app.state.settings.trace_dir = workspace / "traces"
    monkeypatch.setattr(
        app.state.runs, "start", lambda *_args, **_kwargs: pytest.fail("run was queued")
    )

    response = client.post(
        "/api/runs", json={"task": "inspect", "workspace": str(workspace)}, headers=_auth(),
    )
    assert response.status_code == 400
    assert "ACA_TRACE_DIR" in response.json()["detail"]
    assert not workspace.exists()


def test_approval_resume_rejects_overlap_before_creating_agent(
    client, tmp_path, monkeypatch,
):
    from server import app as module

    workspace = tmp_path / "workspaces" / "project"
    app.state.settings.trace_dir = workspace / "traces"
    monkeypatch.setattr(module, "get_approval", lambda *_args: {
        "id": "run_test:call_test", "run_id": "run_test", "call_id": "call_test",
        "task": "inspect", "workspace": str(workspace), "kind": "tool_approval",
    })
    monkeypatch.setattr(module, "Agent", lambda **_kwargs: pytest.fail("agent was created"))

    with pytest.raises(ValueError, match="ACA_TRACE_DIR"):
        module.resolve_approval(
            app.state.settings, "run_test:call_test",
            module.ApprovalDecision(approved=True),
        )
    response = client.post(
        "/api/approvals/run_test:call_test",
        json={"approved": True}, headers=_auth(),
    )
    assert response.status_code == 409
    assert "ACA_TRACE_DIR" in response.json()["detail"]


def test_explicit_memory_write_requires_bearer_token(client):
    payload = {
        "text": "Always show concise test output",
        "description": "User output preference",
        "type": "user",
    }
    denied = client.post("/api/memory", json=payload)
    assert denied.status_code == 401
    allowed = client.post("/api/memory", json=payload, headers=_auth())
    assert allowed.status_code == 201


def test_read_routes_and_websocket_require_token(client):
    for path in ("/api/runs/run_missing", "/api/memory", "/api/knowledge",
                 "/api/metrics", "/api/approvals"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=_auth()).status_code != 401
    assert client.get("/api/health").status_code == 200
    with pytest.raises(WebSocketDisconnect) as error, client.websocket_connect(
        "/ws/runs/run_missing"
    ):
        pass
    assert error.value.code == 1008


def test_browser_websocket_subprotocol_authenticates_without_url_token(client):
    encoded = base64.urlsafe_b64encode(b"test-secret").decode("ascii").rstrip("=")
    protocols = ["aca.v1", f"aca.bearer.{encoded}"]
    with client.websocket_connect("/ws/runs/run_missing", subprotocols=protocols) as ws:
        assert ws.accepted_subprotocol == "aca.v1"
        assert ws.receive_json() == {"type": "error", "detail": "no such run"}

    with client.websocket_connect("/ws/runs/run_missing", headers=_auth()) as ws:
        assert ws.receive_json() == {"type": "error", "detail": "no such run"}

    with pytest.raises(WebSocketDisconnect) as error, client.websocket_connect(
        "/ws/runs/run_missing", headers={"Authorization": "Bearer wrong"},
        subprotocols=protocols,
    ):
        pass
    assert error.value.code == 1008


def test_browser_dashboard_shows_token_entry_without_exposing_token(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="auth-token" type="password"' in response.text
    assert "test-secret" not in response.text


@pytest.mark.parametrize("protocols", [
    ["aca.v1", "aca.bearer.invalid!"],
    ["aca.v1", "aca.bearer.d3Jvbmc"],
    ["aca.v1"],
    ["aca.bearer.dGVzdC1zZWNyZXQ"],
])
def test_browser_websocket_rejects_invalid_protocol_proof(client, protocols):
    with pytest.raises(WebSocketDisconnect) as error, client.websocket_connect(
        "/ws/runs/run_missing", subprotocols=protocols,
    ):
        pass
    assert error.value.code == 1008


def test_browser_websocket_does_not_accept_token_in_url(client):
    with pytest.raises(WebSocketDisconnect) as query_error, client.websocket_connect(
        "/ws/runs/run_missing?token=test-secret",
    ):
        pass
    assert query_error.value.code == 1008


def test_workspace_and_index_paths_are_confined(client, tmp_path, monkeypatch):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path.parent / f"outside-{tmp_path.name}"
    # An existing outside path is unnecessary: resolve() must reject before any creation.
    payload = {"task": "Write a small helper", "workspace": str(outside)}
    denied = client.post("/api/runs", json=payload, headers=_auth())
    assert denied.status_code == 400
    assert str(tmp_path) in denied.json()["detail"]["allowed_roots"]
    assert not outside.exists()

    started: list[tuple[str, str | None, str | None]] = []

    def fake_start(
        task: str, workspace: str | None, project: str | None = None, *, delivery_kind: str,
        strategy: str,
    ):
        assert delivery_kind == "read_only"
        assert strategy == "react"
        started.append((task, workspace, project))
        return type(
            "Record", (), {"id": "run_test", "status": type("Status", (), {"value": "queued"})()}
        )()

    monkeypatch.setattr(app.state.runs, "start", fake_start)
    valid = client.post("/api/runs", json={**payload, "workspace": str(root),
                                           "project": "aca", "delivery_kind": "read_only",
                                           "strategy": "react"},
                        headers=_auth())
    assert valid.status_code == 202
    assert started == [(payload["task"], str(root.resolve()), "aca")]

    denied_index = client.post("/api/knowledge/index", json={"path": str(outside)},
                               headers=_auth())
    assert denied_index.status_code == 400
    assert str(tmp_path) in denied_index.json()["detail"]["allowed_roots"]
    secret = root / ".env"
    secret.write_text("SECRET=test", encoding="utf-8")
    assert client.post("/api/knowledge/index", json={"path": str(secret)},
                       headers=_auth()).status_code == 400
    safe = root / "notes.txt"
    safe.write_text("safe notes for indexing", encoding="utf-8")
    assert client.post("/api/knowledge/index", json={"path": str(safe)},
                       headers=_auth()).status_code == 200


def test_non_loopback_serve_requires_token(monkeypatch):
    from agent.cli import serve

    monkeypatch.setenv("ACA_API_TOKEN", "")
    get_settings.cache_clear()
    with pytest.raises(Exception, match="ACA_API_TOKEN"):
        serve(host="0.0.0.0", port=8000, reload=False)
    get_settings.cache_clear()


def test_fake_pending_checkpoint_is_listed_after_restart(client, tmp_path):
    """Fake graph call; real SQLite saver persists the interrupt for API lookup."""
    import sqlite3
    from typing import TypedDict

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import StateGraph
    from langgraph.types import interrupt

    class State(TypedDict):
        answer: str
        task: str
        trusted_run: dict

    def pause(state: State) -> State:
        decision = interrupt({"call_id": "call-1", "tool": "write_file",
                              "args": {"path": "requirements.txt"},
                              "risk": {"level": "approve", "reasons": ["dependency"]},
                              "expires_at": time.time() + 300})
        return {"answer": str(decision)}

    path = get_settings().trace_dir / "checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        graph = StateGraph(State)
        graph.add_node("approval", pause)
        graph.set_entry_point("approval")
        graph.set_finish_point("approval")
        paused = graph.compile(checkpointer=SqliteSaver(conn)).invoke(
            {"answer": "", "task": "T" * 2500,
             "trusted_run": {"version": 1, "workspace": str(tmp_path.resolve()),
                             "run_id": "run_fake", "checks": [], "protected_tests": {}}},
            {"configurable": {"thread_id": "run_fake"}},
        )
        assert paused["__interrupt__"]
    finally:
        conn.close()
    trace = get_settings().trace_dir / "run_fake.jsonl"
    trace.write_text(json.dumps({"type": "run.started", "data": {
        "task": "Write a small helper", "workspace": str(tmp_path)}}) + "\n",
                     encoding="utf-8")
    response = client.get("/api/approvals", headers=_auth())
    assert response.status_code == 200
    assert response.json()["approvals"][0]["id"] == "run_fake:call-1"
    assert response.json()["approvals"][0]["task"] == "T" * 2500
    assert client.get("/api/approvals/run_fake:call-1", headers=_auth()).status_code == 200


def test_fake_api_resumes_two_approvals_one_at_a_time(client, tmp_path, monkeypatch):
    """Fake Agent; real checkpoint advances and stale approvals cannot be reused."""
    import importlib
    import sqlite3
    from types import SimpleNamespace

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import StateGraph
    from langgraph.types import Command, interrupt

    from agent.types import RunStatus

    module = importlib.import_module("server.app")
    path = get_settings().trace_dir / "checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)

    from typing import TypedDict

    class State(TypedDict):
        task: str
        answer: str
        trusted_run: dict

    def make_graph(conn):
        def pause(state):
            first = interrupt({"call_id": "first", "tool": "write_file",
                               "args": {"path": "requirements.txt"},
                               "risk": {"level": "approve", "reasons": ["dependency"]}})
            second = interrupt({"call_id": "second", "tool": "write_file",
                                "args": {"path": "pyproject.toml"},
                                "risk": {"level": "approve", "reasons": ["dependency"]}})
            return {"answer": f"{first['approved']}:{second['approved']}"}

        graph = StateGraph(State)
        graph.add_node("approval", pause)
        graph.set_entry_point("approval")
        graph.set_finish_point("approval")
        return graph.compile(checkpointer=SqliteSaver(conn))

    config = {"configurable": {"thread_id": "run_two"}}
    conn = sqlite3.connect(path, check_same_thread=False)
    try:
        assert make_graph(conn).invoke({
            "answer": "", "task": "Write a small helper",
            "trusted_run": {"version": 1, "workspace": str(tmp_path.resolve()),
                            "run_id": "run_two", "checks": [], "protected_tests": {}},
        }, config)["__interrupt__"]
    finally:
        conn.close()
    (get_settings().trace_dir / "run_two.jsonl").write_text(json.dumps({
        "type": "run.started", "data": {"task": "Write a small helper",
                                         "workspace": str(tmp_path), "project": "aca"},
    }) + "\n", encoding="utf-8")

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run(self, task, *, run_id, workspace, project, bus, resume):
            assert project == "aca"
            connection = sqlite3.connect(path, check_same_thread=False)
            try:
                state = make_graph(connection).invoke(Command(resume=resume), config)
                status = (RunStatus.ACTING if "__interrupt__" in state
                          else RunStatus.SUCCEEDED)
                return SimpleNamespace(status=status)
            finally:
                connection.close()

    monkeypatch.setattr(module, "Agent", FakeAgent)
    first = client.post("/api/approvals/run_two:first",
                        json={"approved": True, "reason": "reviewed"}, headers=_auth())
    assert first.status_code == 200
    assert first.json()["next_approval"]["id"] == "run_two:second"
    assert client.post("/api/approvals/run_two:first", json={"approved": True},
                       headers=_auth()).status_code == 404
    second = client.post("/api/approvals/run_two:second",
                         json={"approved": False, "reason": "no"}, headers=_auth())
    assert second.status_code == 200
    assert second.json()["next_approval"] is None


def test_fake_cli_can_resume_its_explicit_workspace_outside_api_roots(
    client, tmp_path, monkeypatch,
):
    """Fake Agent isolates the CLI path rule from the API's allowed-root rule."""
    import importlib
    from types import SimpleNamespace

    from agent.types import RunStatus

    module = importlib.import_module("server.app")
    outside = tmp_path.parent / f"cli-{tmp_path.name}"
    seen = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            seen["allowed_roots"] = kwargs["allowed_roots"]

        def run(self, task, *, run_id, workspace, project, bus, resume):
            seen["workspace"] = workspace
            seen["project"] = project
            return SimpleNamespace(status=RunStatus.SUCCEEDED)

    monkeypatch.setattr(module, "Agent", FakeAgent)
    monkeypatch.setattr(module, "get_approval", lambda settings, approval_id: {
        "task": "Write a small helper", "workspace": str(outside), "run_id": "run_cli",
    })
    result = module.resolve_approval(
        get_settings(), "run_cli:call", module.ApprovalDecision(approved=True),
        enforce_allowed_roots=False,
    )
    assert result["status"] == "succeeded"
    assert seen == {"allowed_roots": None, "workspace": outside.resolve(),
                    "project": None}


def test_checklist_edit_and_wait_time_reach_only_the_pending_confirmation(
    client, tmp_path, monkeypatch,
):
    import importlib
    from types import SimpleNamespace

    from agent.types import RunStatus

    module = importlib.import_module("server.app")
    seen = {}
    pending = {
        "task": "Check behavior", "workspace": str(tmp_path), "run_id": "run_checks",
        "kind": "checklist_confirmation", "wait_started_at": 123.0,
    }

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run(self, task, *, run_id, workspace, project, bus, resume):
            seen.update(resume)
            return SimpleNamespace(status=RunStatus.ACTING)

    monkeypatch.setattr(module, "Agent", FakeAgent)
    monkeypatch.setattr(module, "get_approval", lambda settings, approval_id: pending)
    edited = [{"requirement": "Run focused test",
               "command": ["python", "-m", "pytest", "tests/test_one.py"],
               "coverage": "Checks the changed behavior"}]
    module.resolve_approval(
        get_settings(), "run_checks:checks-abc",
        module.ApprovalDecision(approved=True, checks=edited),
        enforce_allowed_roots=False,
    )
    assert seen["approval_id"] == "run_checks:checks-abc"
    assert seen["wait_started_at"] == 123.0
    assert seen["checks"] == edited

    pending["kind"] = "check_execution_approval"
    with pytest.raises(ValueError, match="only for checklist"):
        module.resolve_approval(
            get_settings(), "run_checks:confirmed_abc",
            module.ApprovalDecision(approved=True, checks=edited),
            enforce_allowed_roots=False,
        )
