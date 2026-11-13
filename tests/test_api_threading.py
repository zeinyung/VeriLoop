"""Synchronous memory and RAG I/O must not block the API event loop."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent.config import get_settings
from agent.rag.store import InMemoryChunkStore
from server.app import app
from tests.ov_fakes import FakeOpenViking, make_settings, make_store


@pytest.mark.parametrize("endpoint", ["/api/memory", "/api/knowledge?q=slow"])
async def test_slow_external_request_does_not_block_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setenv("ACA_API_TOKEN", "thread-test-token")
    get_settings.cache_clear()
    settings = make_settings(tmp_path).model_copy(update={"api_token": "thread-test-token"})
    fake = FakeOpenViking()
    entered = threading.Event()
    release = threading.Event()

    if endpoint == "/api/memory":
        original_ls = fake._ls

        def slow_ls(request: httpx.Request) -> httpx.Response:
            entered.set()
            release.wait(timeout=0.6)
            return original_ls(request)

        monkeypatch.setattr(fake, "_ls", slow_ls)
        retriever = SimpleNamespace(store=InMemoryChunkStore())
    else:

        def slow_search(_query: str, *, k: int) -> list:
            entered.set()
            release.wait(timeout=0.6)
            return []

        retriever = SimpleNamespace(store=InMemoryChunkStore(), search=slow_search)

    monkeypatch.setattr(app.state, "settings", settings, raising=False)
    monkeypatch.setattr(app.state, "memory", make_store(settings, fake), raising=False)
    monkeypatch.setattr(app.state, "retriever", retriever, raising=False)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            slow = asyncio.create_task(
                client.get(endpoint, headers={"Authorization": "Bearer thread-test-token"})
            )
            assert await asyncio.to_thread(entered.wait, 1.0)
            healthy = await client.get("/api/health")
            slow_finished_before_health = slow.done()
            release.set()
            result = await slow
    finally:
        release.set()
        get_settings.cache_clear()

    assert healthy.status_code == 200
    assert result.status_code == 200
    assert not slow_finished_before_health


def test_in_memory_store_keeps_both_concurrent_transactions() -> None:
    store = InMemoryChunkStore()
    first_entered = threading.Event()
    release_first = threading.Event()
    second_done = threading.Event()

    def first() -> None:
        with store.transaction() as writer:
            writer.upsert_document("first.py", "first.py", "doc", "first")
            first_entered.set()
            release_first.wait(timeout=1.0)

    def second() -> None:
        assert first_entered.wait(timeout=1.0)
        with store.transaction() as writer:
            writer.upsert_document("second.py", "second.py", "doc", "second")
        second_done.set()

    a = threading.Thread(target=first)
    b = threading.Thread(target=second)
    a.start()
    b.start()
    second_done.wait(timeout=0.2)
    release_first.set()
    a.join(timeout=2)
    b.join(timeout=2)

    assert not a.is_alive() and not b.is_alive()
    assert {doc["source"] for doc in store.documents()} == {"first.py", "second.py"}
