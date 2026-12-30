"""Safety and transport checks for the native OpenViking session route."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from agent.llm.scripted import ScriptedClient
from agent.memory.capture import CapturePipeline
from agent.memory.inbox import MemoryInbox
from agent.memory.manual import (
    approve_candidate,
    list_candidates,
    remember_project_fact,
    revise_project_fact,
)
from agent.memory.native_reader import native_id, parse_native_fact
from agent.memory.native_session import NativeSessionCommitter, NativeSessionJobs, SessionMessage
from agent.memory.openviking_backend import FactScope
from agent.memory.openviking_client import OpenVikingClient
from agent.observability.events import EventBus, EventType
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from agent.types import ToolCall
from tests.ov_fakes import FakeOpenViking, make_settings, make_store

ROOT = Path(__file__).resolve().parents[1]


def _client(handler) -> OpenVikingClient:
    return OpenVikingClient(
        "http://ov.test", api_key="test", transport=httpx.MockTransport(handler)
    )


def test_native_read_requests_raw_memory_fields() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "success", "result": {"content": "body"}})

    client = _client(handler)
    assert client.read("viking://~/memories/a.md", raw=True) == "body"
    assert requests[0].url.params["raw"] == "true"


def test_session_job_submits_only_four_types_to_one_project_peer(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    fake.native_extraction_tokens = 42
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return fake.handler(request)

    scope = FactScope.project("example-project")
    jobs = NativeSessionJobs(tmp_path / "memory.sqlite3")
    messages = [
        SessionMessage("user", "Remember the user's explicit instruction.", "run:task"),
        SessionMessage("assistant", "Verified result: tests passed.", "test:1"),
    ]
    job = jobs.enqueue(scope=scope, source_key="run-1", messages=messages)
    assert jobs.enqueue(scope=scope, source_key="run-1", messages=messages).job_id == job.job_id

    writer = NativeSessionCommitter(_client(handler), jobs)
    submitted = writer.step(job.job_id)
    assert submitted.status == "extracting"
    assert submitted.next_message == 2
    assert submitted.task_id
    create = next(req for req in requests if req.url.path == "/api/v1/sessions")
    policy = json.loads(create.content)["memory_policy"]
    assert policy == {
        "self": {"enabled": False}, "peer": {"enabled": True},
        "memory_types": ["user", "feedback", "project", "reference"],
    }
    appended = [req for req in requests if req.url.path.endswith("/messages")]
    assert [json.loads(req.content)["peer_id"] for req in appended] == [
        f"aca_{scope.key}", f"aca_{scope.key}"
    ]
    assert writer.step(job.job_id).status == "done"
    assert writer.step(job.job_id).status == "done"
    assert len([req for req in requests if req.url.path.endswith("/messages")]) == 2
    assert not fake.write_calls


def test_uncertain_append_is_never_retried_blindly(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    append_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal append_requests
        if request.url.path.endswith("/messages"):
            append_requests += 1
            return httpx.Response(
                504, json={"status": "error", "error": {"code": "DEADLINE_EXCEEDED"}}
            )
        return fake.handler(request)

    jobs = NativeSessionJobs(tmp_path / "memory.sqlite3")
    job = jobs.enqueue(
        scope=FactScope.project("example-project"), source_key="run-1",
        messages=[SessionMessage("user", "A durable explicit preference.", "run:task")],
    )
    writer = NativeSessionCommitter(_client(handler), jobs)
    assert writer.step(job.job_id).status == "uncertain"
    assert writer.step(job.job_id).status == "uncertain"
    assert append_requests == 1


def test_completed_task_without_extraction_is_not_reported_as_success(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    jobs = NativeSessionJobs(tmp_path / "memory.sqlite3")
    job = jobs.enqueue(
        scope=FactScope.project("example-project"), source_key="run-1",
        messages=[SessionMessage("user", "Remember this durable rule.", "run:task")],
    )
    writer = NativeSessionCommitter(_client(fake.handler), jobs)
    assert writer.step(job.job_id).status == "extracting"
    failed = writer.step(job.job_id)
    assert failed.status == "failed"
    assert "did not call" in (failed.error or "")


@pytest.mark.parametrize(
    ("kind", "source_kind"),
    [
        ("user", "user_message"),
        ("feedback", "user_message"),
        ("project", "tool_observation"),
        ("reference", "document"),
    ],
)
def test_native_fact_reader_requires_matching_peer_and_schema(kind: str, source_kind: str) -> None:
    scope = FactScope.project("example-project")
    uri = f"viking://user/alice/peers/aca_{scope.key}/memories/{kind}/testing.md"
    body = "Testing — command: pytest -q"
    fields = {
        "memory_type": kind, "fact_key": "testing", "subject": "Testing",
        "attribute": "command", "value": "pytest -q", "version": 2,
    }
    text = body + "\n\n<!-- MEMORY_FIELDS\n" + json.dumps(fields) + "\n-->"
    fact = parse_native_fact(text, uri=uri, scope=scope)
    assert fact.content == body
    assert fact.metadata.version == 2
    assert fact.metadata.type == kind
    assert fact.metadata.source.kind == source_kind
    with pytest.raises(ValueError):
        parse_native_fact(text, uri=uri, scope=FactScope.project("other-project"))
    with pytest.raises(ValueError):
        parse_native_fact(text, uri=uri.replace(f"/{kind}/", "/unknown/"), scope=scope)


def test_native_recall_reads_custom_schema_file(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    scope = FactScope.project("example-project")
    uri = f"viking://~/peers/aca_{scope.key}/memories/project/testing.md"
    fields = {
        "memory_type": "project", "fact_key": "testing", "subject": "Testing",
        "attribute": "command", "value": "pytest -q", "version": 1,
    }
    fake.files[uri] = (
        "Testing command pytest -q\n\n<!-- MEMORY_FIELDS\n" + json.dumps(fields) + "\n-->"
    )
    outcome = store.recall_facts("pytest", scope=scope)
    assert outcome.status == "ok"
    assert [fact.metadata.type for fact in outcome.facts] == ["project"]
    removed = store.forget_fact(native_id(uri), scope=scope, operation_id="forget-native-1")
    assert removed.status == "done"
    assert uri not in fake.files
    tombstone = next(t for t in store.state.tombstones() if t.memory_id == native_id(uri))
    assert tombstone.uri == uri


def test_native_capture_queues_source_without_project_extractor(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    bus = EventBus("run_1")
    ctx = ToolContext(
        workspace=Workspace(tmp_path / "ws"), settings=settings, run_id="run_1",
        memory=store, memory_project="example-project", events=bus,
        scratch={"memory_source_task": "Please use pytest for this project."},
    )
    bus.emit(
        EventType.TOOL_RESULT, call_id="call-1", tool="run_tests", ok=True,
        exit_code=0, preview="pytest passed",
    )
    pipeline = CapturePipeline(
        ScriptedClient(queue=[]), ctx, bus,
        MemoryInbox(settings.effective_memory_state_path),
    )
    result = pipeline.capture([])
    assert result.status == "ok"
    assert result.candidates == 0
    assert result.job_id
    job = NativeSessionJobs(settings.effective_memory_state_path).get(result.job_id)
    assert job is not None and job.status == "queued"
    assert [message.role for message in job.messages] == ["user", "assistant"]
    assert not fake.write_calls


def test_approved_agent_candidate_has_user_routing_message(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    ctx = ToolContext(
        workspace=Workspace(settings.workspace_root), settings=settings,
        run_id="run_approved", memory=store, memory_project="example-project",
    )
    proposed = registry.invoke(ToolCall(
        name="remember",
        arguments={"description": "Project test command",
                   "content": "Use pytest -q", "type": "project"},
    ), ctx)
    assert proposed.ok
    [candidate] = list_candidates(store, settings, project="example-project")
    approved = approve_candidate(
        store, settings, candidate.candidate_id, project="example-project"
    )
    assert approved.status == "queued" and approved.job_id
    job = NativeSessionJobs(settings.effective_memory_state_path).get(approved.job_id)
    assert job is not None
    assert [message.role for message in job.messages] == ["user", "assistant"]
    assert not fake.write_calls


def test_explicit_add_queues_session_instead_of_direct_file_write(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    settings = make_settings(tmp_path).model_copy(update={"memory_native_sessions": True})
    store = make_store(settings, fake)
    result = remember_project_fact(
        store, settings, description="Project test command", content="Use pytest -q for tests",
        fact_type="project", project="example-project", operation_id="manual-1",
    )
    assert result.status == "queued"
    job = NativeSessionJobs(settings.effective_memory_state_path).get(result.operation_id)
    assert job is not None and job.messages[0].role == "user"
    assert not fake.write_calls


def test_native_revision_rejects_legacy_fact_until_migrated(tmp_path: Path) -> None:
    fake = FakeOpenViking()
    old_settings = make_settings(tmp_path)
    old_store = make_store(old_settings, fake)
    created = remember_project_fact(
        old_store, old_settings, description="Project test command",
        content="Use pytest -q for tests", project="example-project",
        operation_id="old-1",
    )
    assert created.status == "done" and created.memory_id
    native_settings = old_settings.model_copy(update={"memory_native_sessions": True})
    native_store = make_store(native_settings, fake)
    revised = revise_project_fact(
        native_store, native_settings, created.memory_id,
        expected_version=created.version or 1, content="Use pytest -x",
        project="example-project",
    )
    assert revised.status == "rejected"
    assert revised.error_code == "legacy_memory_requires_migration"
    assert not NativeSessionJobs(native_settings.effective_memory_state_path).pending()


def test_custom_schemas_are_upsert_and_have_atomic_fields() -> None:
    templates = ROOT / "docker" / "openviking" / "memory_templates"
    schemas = [
        yaml.safe_load(path.read_text(encoding="utf-8")) for path in templates.glob("*.yaml")
    ]
    assert {schema["memory_type"] for schema in schemas} == {
        "user", "feedback", "project", "reference"
    }
    for schema in schemas:
        assert schema["operation_mode"] == "upsert"
        assert schema["stage"] == "user"
        assert {field["name"] for field in schema["fields"]} >= {
            "fact_key", "subject", "attribute", "value"
        }


def test_guard_rejects_nonatomic_or_wrong_project_plan_before_write() -> None:
    path = ROOT / "docker" / "openviking" / "aca_atomic_guard.py"
    spec = importlib.util.spec_from_file_location("aca_atomic_guard_test", path)
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    guard.validate_memory_operations(
        SimpleNamespace(upsert_operations=[], delete_file_contents=[]), None, None
    )
    peer = "aca_" + "a" * 26
    uri = f"viking://user/alice/peers/{peer}/memories/project/testing.md"
    fields = {
        "fact_key": "testing",
        "subject": "Testing",
        "attribute": "command",
        "value": "pytest -q",
    }
    operation = SimpleNamespace(
        memory_type="project", uris=[uri], memory_fields=fields,
        old_memory_file_content=None,
    )
    plan = SimpleNamespace(upsert_operations=[operation], delete_file_contents=[])
    isolation = SimpleNamespace(get_read_scope=lambda: SimpleNamespace(peer_ids={peer}))
    guard.validate_memory_operations(plan, None, isolation)

    fields["fact_key"] = "different_fact"
    with pytest.raises(ValueError, match="must match"):
        guard.validate_memory_operations(plan, None, isolation)
    fields["fact_key"] = "testing"

    fields["value"] = "pytest -q\nunittest"
    with pytest.raises(ValueError, match="multiple lines"):
        guard.validate_memory_operations(plan, None, isolation)
    fields["value"] = "pytest -q"
    other = SimpleNamespace(get_read_scope=lambda: SimpleNamespace(peer_ids={"aca_" + "b" * 26}))
    with pytest.raises(ValueError, match="outside the project peer scope"):
        guard.validate_memory_operations(plan, None, other)
