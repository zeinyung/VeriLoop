"""HTTP smoke tests for the native OpenViking memory contract."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ov_fakes import FakeOpenViking, make_store

from server.app import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACA_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setenv("ACA_ALLOWED_WORKSPACE_ROOTS", f'["{tmp_path.as_posix()}"]')
    monkeypatch.setenv("ACA_API_TOKEN", "test-api-token")
    runtime = tmp_path.parent / f"{tmp_path.name}-runtime"
    monkeypatch.setenv("ACA_TRACE_DIR", str(runtime))
    monkeypatch.setenv("ACA_MEMORY_STATE_PATH", str(runtime / "memory.sqlite3"))
    monkeypatch.setenv("ACA_DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("ACA_EMBEDDING_PROVIDER", "hashing")

    fake = FakeOpenViking()
    monkeypatch.setattr(
        "agent.memory.store.build_memory_store",
        lambda settings=None: make_store(settings, fake),
    )
    from agent.config import get_settings

    get_settings.cache_clear()
    with TestClient(app) as test_client:
        test_client.headers["Authorization"] = "Bearer test-api-token"
        yield test_client
    get_settings.cache_clear()


def test_health_reports_openviking(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["memory_backend"] == "openviking"
    assert body["tools"] > 5


def test_dashboard_and_tools_are_served(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    tools = client.get("/api/tools").json()["tools"]
    assert {"read_file", "write_file", "remember", "recall"} <= {
        tool["name"] for tool in tools
    }


def test_memory_crud_uses_four_type_contract(client: TestClient) -> None:
    created = client.post(
        "/api/memory",
        json={
            "text": "The project runs unit tests with pytest.",
            "description": "Project test runner",
            "type": "project",
            "project": "api-project",
        },
    )
    assert created.status_code == 201, created.text
    body = created.json()
    memory_id = body["id"]
    assert body["version"] == 1

    listed = client.get("/api/memory", params={"project": "api-project"})
    assert [item["id"] for item in listed.json()["memories"]] == [memory_id]
    assert client.get("/api/memory", params={"project": "other"}).json()["memories"] == []

    updated = client.patch(
        f"/api/memory/{memory_id}",
        json={
            "expected_version": 1,
            "text": "The project runs all unit tests with pytest -q.",
            "project": "api-project",
        },
    )
    assert updated.status_code == 200
    assert updated.json()["version"] == 2

    stale = client.patch(
        f"/api/memory/{memory_id}",
        json={"expected_version": 1, "text": "stale overwrite", "project": "api-project"},
    )
    assert stale.status_code == 409

    deleted = client.delete(
        f"/api/memory/{memory_id}", params={"project": "api-project"}
    )
    assert deleted.status_code == 200
    assert client.get("/api/memory", params={"project": "api-project"}).json()[
        "memories"
    ] == []


def test_invalid_fact_type_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/memory", json={"text": "A sufficiently long body", "type": "lesson"}
    )
    assert response.status_code == 400
