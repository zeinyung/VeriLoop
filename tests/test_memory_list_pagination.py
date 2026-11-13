"""Listing must rank facts across complete old and native OpenViking directories."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from agent.memory.facts import build_fact
from agent.memory.manual import list_project_facts
from agent.memory.native_reader import native_id
from agent.memory.openviking_backend import FactScope
from agent.memory.openviking_client import OpenVikingClient, OpenVikingError
from tests.ov_fakes import FakeOpenViking, make_settings, make_store


def _timestamp(index: int) -> str:
    return (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=index)).isoformat()


def _seed_old(
    fake: FakeOpenViking, scope: FactScope, index: int, *, timestamp: str | None = None
) -> str:
    memory_id = f"mem_{index:032x}"
    fact = build_fact(
        memory_id=memory_id,
        description=f"Old fact {index}",
        content=f"Old fact {index}",
        fact_type="project",
        scope_id_value=scope.scope_id,
        version=1,
        status="active",
        source_kind="user_message",
        source_ref="test",
        created_at=timestamp or _timestamp(index),
        updated_at=timestamp or _timestamp(index),
    )
    fake.files[scope.fact_uri(memory_id)] = fact.render()
    return memory_id


def _seed_native(
    fake: FakeOpenViking, scope: FactScope, index: int, *, timestamp: str | None = None
) -> str:
    key = f"native-{index:04d}"
    uri = f"viking://~/peers/aca_{scope.key}/memories/project/{key}.md"
    fields = {
        "memory_type": "project",
        "fact_key": key,
        "subject": "Native",
        "attribute": "index",
        "value": str(index),
        "created_at": timestamp or _timestamp(index),
        "updated_at": timestamp or _timestamp(index),
    }
    fake.files[uri] = f"Native fact {index}\n\n<!-- MEMORY_FIELDS\n{json.dumps(fields)}\n-->"
    return native_id(uri)


@pytest.mark.parametrize("old_count", [1, 2, 3])
def test_native_fact_competes_with_old_facts_at_limit(tmp_path: Path, old_count: int) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    scope = store.scope_for({"project": settings.memory_project})
    old_ids = [_seed_old(fake, scope, index) for index in range(1, old_count + 1)]
    native_id_value = _seed_native(fake, scope, old_count + 1)

    listed = list_project_facts(store, settings, limit=2)

    assert [fact.id for fact in listed] == [native_id_value, old_ids[-1]]


def test_latest_old_fact_after_first_page_is_visible(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    scope = store.scope_for({"project": settings.memory_project})
    for index in range(1, 260):
        _seed_old(fake, scope, index)

    listed = list_project_facts(store, settings, limit=2)

    assert [fact.id for fact in listed] == [f"mem_{259:032x}", f"mem_{258:032x}"]


def test_latest_native_fact_after_first_page_is_visible(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    scope = store.scope_for({"project": settings.memory_project})
    for index in range(1, 260):
        _seed_native(fake, scope, index)

    listed = list_project_facts(store, settings, limit=2)

    expected = [
        native_id(f"viking://~/peers/aca_{scope.key}/memories/project/native-{index:04d}.md")
        for index in (259, 258)
    ]
    assert [fact.id for fact in listed] == expected


def test_mixed_timezone_timestamps_are_ordered_by_instant(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    scope = store.scope_for({"project": settings.memory_project})
    old_id = _seed_old(fake, scope, 1, timestamp="2026-01-01T12:00:00+00:00")
    native_id_value = _seed_native(fake, scope, 1, timestamp="2026-01-01T19:00:00+08:00")

    assert [fact.id for fact in list_project_facts(store, settings, limit=2)] == [
        old_id,
        native_id_value,
    ]


def test_listing_rejects_response_without_pagination_state() -> None:
    def missing_has_more(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "result": []})

    client = OpenVikingClient("http://ov.test", transport=httpx.MockTransport(missing_has_more))
    with pytest.raises(OpenVikingError, match="has_more"):
        client.ls_page("viking://~/memories/aca")
