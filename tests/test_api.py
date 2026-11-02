"""API 测试。

这些测试使用真实应用及其真实 lifespan；CI 中没有启动 Postgres，因此存储会回退到
内存实现，这也正是首次参与项目的贡献者会遇到的路径。
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.memory.audit import append_memory_audit
from agent.memory.governance import MemoryGovernance, memory_project
from agent.memory.store import source_digest
from agent.observability.events import EventType
from server.app import app


@pytest.fixture
def checked_workspace(tmp_path: Path) -> str:
    """补真实仓库验收输入，不改变 API 的 succeeded 断言。"""
    root = tmp_path / "checked_workspace"
    root.mkdir()
    (root / "test_required.py").write_text(
        "def test_fizzbuzz():\n"
        "    from solution import fizzbuzz\n"
        "    assert [fizzbuzz(n) for n in (3, 5, 15, 2)] == ['Fizz', 'Buzz', 'FizzBuzz', '2']\n",
        encoding="utf-8",
    )
    return str(root)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ACA_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setenv("ACA_ALLOWED_WORKSPACE_ROOTS", f'["{tmp_path.as_posix()}"]')
    monkeypatch.setenv("ACA_API_TOKEN", "test-api-token")
    monkeypatch.setenv("ACA_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("ACA_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("ACA_EMBEDDING_PROVIDER", "hashing")
    # 这些用例验证 HTTP 契约，不需要外部记忆服务：显式选 pg + 不可达数据库，
    # 走 InMemoryStore 回退。OpenViking 真实路径由
    # tests/test_memory_openviking_integration.py 单独覆盖。
    monkeypatch.setenv("ACA_MEMORY_BACKEND", "pg")

    from agent.config import get_settings

    get_settings.cache_clear()
    with TestClient(app) as test_client:
        test_client.headers["Authorization"] = "Bearer test-api-token"
        yield test_client
    get_settings.cache_clear()


def test_health_reports_the_active_backends(client):
    body = client.get("/api/health").json()
    assert body["memory_backend"] == "in-memory"
    assert body["tools"] > 5
    assert body["llm_configured"] is False


def test_the_dashboard_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "aca" in response.text


def test_tools_are_listed_with_their_parameters(client):
    tools = client.get("/api/tools").json()["tools"]
    names = {t["name"] for t in tools}
    assert {"read_file", "write_file", "run_tests", "submit_result"} <= names
    read_file = next(t for t in tools if t["name"] == "read_file")
    assert "path" in read_file["parameters"]


def test_a_short_task_is_rejected(client):
    assert client.post("/api/runs", json={"task": "hi"}).status_code == 422


def test_a_run_starts_and_finishes(client, checked_workspace):
    started = client.post(
        "/api/runs", json={"task": "Write a fizzbuzz helper and verify it",
                           "workspace": checked_workspace}
    )
    assert started.status_code == 202
    run_id = started.json()["id"]

    deadline = time.time() + 15
    while time.time() < deadline:
        detail = client.get(f"/api/runs/{run_id}").json()
        if detail["status"] in {"succeeded", "failed", "aborted"}:
            break
        time.sleep(0.1)

    assert detail["status"] == "succeeded"
    assert detail["events"]
    assert detail["summary"]
    assert any(e["type"] == "tool.called" for e in detail["events"])


def test_a_missing_run_is_a_404(client):
    assert client.get("/api/runs/run_nope").status_code == 404


def test_memory_can_be_written_read_and_forgotten(client):
    created = client.post(
        "/api/memory", json={
            "text": "the release script must run from the repo root",
            "stability": "stable",
        },
    )
    assert created.status_code == 201
    memory_id = created.json()["id"]

    found = client.get("/api/memory", params={"q": "release script"}).json()
    assert any(m["id"] == memory_id for m in found["memories"])

    assert client.delete(f"/api/memory/{memory_id}").status_code == 200
    assert client.delete(f"/api/memory/{memory_id}").status_code == 404
    audit = client.get("/api/memory/audit").json()["events"]
    assert [event["type"] for event in audit[:2]] == [
        "memory.forgotten",
        "memory.write",
    ]
    assert all("text" not in event["data"] for event in audit)


def test_authenticated_user_preference_is_active_and_project_scoped(client):
    created = client.post(
        "/api/memory", json={
            "text": "Always use concise test output", "kind": "preference",
            "project": "aca", "subject": "preference.testing.output_verbosity",
        },
    )
    assert created.status_code == 201
    memory_id = created.json()["id"]
    governed = MemoryGovernance(app.state.memory)
    assert [record.id for record in governed.recall(
        "concise test output", scope={"project": "aca"},
    )] == [memory_id]
    assert governed.recall("concise test output", scope={"project": "other"}) == []
    record = app.state.memory.list(scope={"project": "aca"}, statuses=["active"])[0]
    assert record.metadata["source"] == "user"
    assert record.metadata["status"] == "active"
    assert record.metadata["subject"] == "preference.testing.output_verbosity"

    default = client.post(
        "/api/memory", json={"text": "Prefer short explanations", "kind": "preference",
                             "subject": "preference.response.explanation_style"},
    )
    assert default.status_code == 201
    project = memory_project(app.state.settings.workspace_root)
    assert default.json()["id"] in {record.id for record in governed.recall(
        "short explanations", scope={"project": project},
    )}


def test_authenticated_preference_requires_subject(client):
    response = client.post("/api/memory", json={
        "text": "Always use concise test output", "kind": "preference", "project": "aca",
    })
    assert response.status_code == 400


def test_manual_keyed_memory_requires_canonical_subject(client):
    invalid = client.post("/api/memory", json={
        "text": "Use PostgreSQL for the primary database",
        "kind": "decision",
        "subject": "database-choice",
    })
    assert invalid.status_code == 400

    created = client.post("/api/memory", json={
        "text": "Use PostgreSQL for the primary database",
        "kind": "decision",
        "subject": "decision.database.primary",
    })
    assert created.status_code == 201


def test_manual_fact_needs_basis_and_is_project_scoped(client):
    text = "The project runs its checks with pytest"
    missing = client.post("/api/memory", json={"text": text})
    assert missing.status_code == 400

    created = client.post("/api/memory", json={
        "text": text, "kind": "fact", "project": "aca", "stability": "stable",
    })
    assert created.status_code == 201
    memory_id = created.json()["id"]
    record = app.state.memory.list(scope={"project": "aca"}, statuses=["active"])[0]
    assert record.id == memory_id
    assert record.metadata["source"] == "user"
    assert record.metadata["stability"] == "stable"
    assert client.get("/api/memory").json()["memories"] == []
    assert [row["id"] for row in client.get(
        "/api/memory", params={"project": "aca", "q": "pytest"},
    ).json()["memories"]] == [memory_id]
    assert client.get("/api/memory", params={"project": "other"}).json()["memories"] == []


def test_manual_volatile_fact_binds_computed_digest(client):
    root = app.state.settings.workspace_root
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    created = client.post("/api/memory", json={
        "text": "source.py currently defines VALUE as one",
        "kind": "fact", "source_path": "source.py", "stability": "volatile",
    })
    assert created.status_code == 201
    project = memory_project(root)
    record = app.state.memory.list(scope={"project": project}, statuses=["active"])[0]
    assert record.metadata["scope"]["source_path"] == "source.py"
    assert record.metadata["scope"]["source_digest"] == source_digest(source)
    assert record.metadata["stability"] == "volatile"

    outside = client.post("/api/memory", json={
        "text": "A source outside this workspace must be rejected",
        "kind": "fact", "source_path": "../outside.py",
    })
    assert outside.status_code == 400


def test_memory_browse_defaults_to_current_project_active(client):
    store = app.state.memory
    current = memory_project(app.state.settings.workspace_root)
    active = store.add(
        "current project guidance", scope={"project": current},
        source="user", status="active",
    )
    pending = store.add(
        "pending project guidance", scope={"project": current},
        source="tool", status="pending",
    )
    archived = store.add(
        "legacy default guidance", scope={"project": "default"},
        source="tool", status="active",
    )
    assert [row["id"] for row in client.get("/api/memory").json()["memories"]] == [active]
    assert [row["id"] for row in client.get(
        "/api/memory", params={"status": "pending"},
    ).json()["memories"]] == [pending]
    assert [row["id"] for row in client.get(
        "/api/memory", params={"project": "default"},
    ).json()["memories"]] == [archived]
    assert client.get("/api/memory", params={"status": "bogus"}).status_code == 400


def test_memory_audit_review_query_is_project_scoped(client):
    trace_dir = app.state.settings.trace_dir
    append_memory_audit(
        trace_dir,
        EventType.MEMORY_REVIEW_REQUIRED,
        run_id="run-review",
        project=memory_project(app.state.settings.workspace_root),
        candidate_id="candidate-current",
        summary="Resolve the subject before writing.",
        reasons=["ambiguous_alias"],
    )
    append_memory_audit(
        trace_dir,
        EventType.MEMORY_REVIEW_REQUIRED,
        run_id="run-other",
        project="other",
        candidate_id="candidate-other",
        summary="Other project.",
        reasons=["key_required"],
    )

    response = client.get("/api/memory/audit", params={"review_only": True})

    assert response.status_code == 200
    assert [event["data"]["candidate_id"] for event in response.json()["events"]] == [
        "candidate-current"
    ]
    assert client.get(
        "/api/memory/audit",
        params={"project": "other", "review_only": True},
    ).json()["events"][0]["data"]["candidate_id"] == "candidate-other"


def test_indexing_a_directory_makes_it_searchable(client, tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "client.py").write_text(
        "def retry_with_backoff(attempt):\n    return 2 ** attempt\n"
    )

    report = client.post("/api/knowledge/index", json={"path": str(source)}).json()
    assert report["indexed"] == 1
    assert report["chunks"] >= 1

    hits = client.get("/api/knowledge", params={"q": "retry backoff"}).json()["chunks"]
    assert hits
    assert hits[0]["source"] == "client.py"


def test_all_stale_knowledge_returns_conflict_and_recovers_after_reindex(client, tmp_path):
    source = tmp_path / "stale-src"
    source.mkdir()
    target = source / "client.py"
    target.write_text("def obsolete_symbol(): return 1\n", encoding="utf-8")
    assert client.post("/api/knowledge/index", json={"path": str(source)}).status_code == 200

    target.write_text("def current_symbol(): return 2\n", encoding="utf-8")
    stale = client.get("/api/knowledge", params={"q": "obsolete_symbol"})
    assert stale.status_code == 409
    assert "重新索引" in stale.json()["detail"]
    assert "return 1" not in stale.text

    assert client.post("/api/knowledge/index", json={"path": str(source)}).status_code == 200
    fresh = client.get("/api/knowledge", params={"q": "current_symbol"})
    assert fresh.status_code == 200
    assert any("current_symbol" in chunk["text"] for chunk in fresh.json()["chunks"])


def test_indexing_a_missing_path_is_rejected(client):
    response = client.post("/api/knowledge/index", json={"path": "/definitely/not/here"})
    assert response.status_code == 400


def test_the_websocket_replays_the_whole_run(client, checked_workspace):
    run_id = client.post(
        "/api/runs", json={"task": "Write a fizzbuzz helper and verify it",
                           "workspace": checked_workspace}
    ).json()["id"]

    types: list[str] = []
    with client.websocket_connect(f"/ws/runs/{run_id}") as socket:
        for _ in range(200):
            message = socket.receive_json()
            if message.get("type") == "run.closed":
                break
            types.append(message["type"])

    assert "run.started" in types
    assert "run.finished" in types
