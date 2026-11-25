"""Unified fact admission for explicit and approved-candidate writes."""

from __future__ import annotations

import pytest
from ov_fakes import FakeOpenViking, make_settings, make_store, run_concurrently

from agent.errors import StoreError
from agent.memory.manual import remember_project_fact


def test_two_explicit_duplicate_submissions_create_one_active_fact(tmp_path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store_a = make_store(settings, fake)
    store_b = make_store(settings, fake)

    results = run_concurrently(
        [
            lambda: remember_project_fact(
                store_a,
                settings,
                description="测试框架",
                content="本项目统一使用 pytest 运行测试。",
                operation_id="explicit-a",
            ),
            lambda: remember_project_fact(
                store_b,
                settings,
                description="测试框架",
                content="本项目统一使用 pytest 运行测试。",
                operation_id="explicit-b",
            ),
        ]
    )

    scope = store_a.scope_for({"project": "aca-test-project"})
    facts = store_a.list_facts(scope=scope, statuses=["active"], limit=10)
    assert all(result.status == "done" for result in results)
    assert len(facts) == 1
    assert {result.memory_id for result in results} == {facts[0].id}


def test_incomplete_fact_listing_cannot_admit_a_new_fact(tmp_path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)
    existing = remember_project_fact(
        store, settings, description="测试框架", content="本项目使用 pytest。",
        operation_id="existing",
    )
    scope = store.scope_for({"project": settings.memory_project})
    fake.fail_read_uris.add(scope.fact_uri(existing.memory_id))
    writes_before = len(fake.write_calls)

    with pytest.raises(StoreError, match="cannot list memory"):
        remember_project_fact(
            store, settings, description="测试框架", content="本项目使用 unittest。",
            operation_id="candidate",
        )
    assert len(fake.write_calls) == writes_before


def test_explicit_user_correction_updates_instead_of_adding_conflict(tmp_path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)

    first = remember_project_fact(
        store,
        settings,
        description="测试框架",
        content="本项目统一使用 pytest 运行测试。",
        operation_id="explicit-first",
    )
    second = remember_project_fact(
        store,
        settings,
        description="测试框架",
        content="本项目以后统一使用 unittest 运行测试。",
        operation_id="explicit-correction",
    )

    scope = store.scope_for({"project": "aca-test-project"})
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert first.memory_id == second.memory_id
    assert second.status == "done"
    assert second.version == 2
    assert len(facts) == 1
    assert "unittest" in facts[0].content


def test_normalized_duplicate_keeps_existing_body_as_noop(tmp_path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path)
    store = make_store(settings, fake)

    first = remember_project_fact(
        store,
        settings,
        description="测试框架",
        content="本项目统一使用 pytest 运行测试。",
        operation_id="normalized-first",
    )
    duplicate = remember_project_fact(
        store,
        settings,
        description="测试框架",
        content="  本项目统一使用 PYTEST   运行测试。  ",
        operation_id="normalized-duplicate",
    )

    scope = store.scope_for({"project": "aca-test-project"})
    facts = store.list_facts(scope=scope, statuses=["active"], limit=10)
    assert duplicate.status == "done"
    assert duplicate.memory_id == first.memory_id
    assert duplicate.version == 1
    assert len(facts) == 1
    assert facts[0].content == "本项目统一使用 pytest 运行测试。"
