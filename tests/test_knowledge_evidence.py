from copy import deepcopy
from time import perf_counter

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agent.config import Settings
from agent.errors import StaleIndexError, StoreError
from agent.memory.embeddings import HashingEmbedder
from agent.memory.openviking_backend import FactScope
from agent.observability.events import EventBus, EventType
from agent.rag.store import InMemoryChunkStore
from evals import knowledge_observation
from evals.knowledge_analysis import audit_ledger
from evals.knowledge_backends import FixtureViking, ObservedMemory, index_sources, seed_history
from evals.knowledge_experiment import grade_terminal, outcome_from_evidence
from evals.knowledge_observation import Observation


def test_memory_distinguishes_empty_unavailable_and_partial(tmp_path):
    settings = Settings.model_construct(
        memory_project="test-c", memory_state_path=tmp_path / "state.sqlite3"
    )
    fixture = FixtureViking()
    obs = Observation("run")
    scope = FactScope.project(settings.memory_project)
    with fixture.client() as client:
        memory = ObservedMemory(settings, client=client, observation=obs)
        assert not memory.recall_facts("compatibility", scope=scope).facts
        seed_history(
            memory,
            settings,
            [
                {
                    "id": "first",
                    "description": "compatibility one",
                    "content": "compatibility marker blue",
                },
                {
                    "id": "second",
                    "description": "compatibility two",
                    "content": "compatibility export amber",
                },
            ],
        )
        assert len(fixture.files) == 2
        fixture.failed_reads.add(next(iter(fixture.files)))
        assert len(memory.recall_facts("compatibility", scope=scope).facts) == 1
        fixture.failed_reads = set(fixture.files)
        assert not memory.recall_facts("compatibility", scope=scope).facts
        fixture.search_fault = "outage"
        assert memory.recall_facts("compatibility", scope=scope).status == "unavailable"
        fixture.search_fault = "malformed"
        assert memory.recall_facts("compatibility", scope=scope).status == "unavailable"
        fixture.search_fault = None
        fixture.failed_reads.clear()
        assert not memory.recall_facts("compatibility", scope=FactScope.project("test-d")).facts
        assert len(memory.recall_facts("compatibility", scope=scope).facts) == 2
    assert [q["status"] for q in obs.retrieval] == [
        "ok_empty",
        "partial",
        "unavailable",
        "unavailable",
        "unavailable",
        "ok_empty",
        "ok_hit",
    ]


def test_rag_complete_stale_and_fallback_fail_closed(tmp_path, monkeypatch, settings):
    root = tmp_path / "ws"
    root.mkdir()
    source = root / "guide.md"
    source.write_text("compatibility notes", encoding="utf8")
    embedder = HashingEmbedder(dim=256)
    store = InMemoryChunkStore()
    obs = Observation("rag")
    with pytest.raises(StoreError, match="fallback"):
        index_sources(settings, root, ["guide.md"], store, embedder, obs, offline=False)
    retriever, _ = index_sources(settings, root, ["guide.md"], store, embedder, obs, offline=True)
    assert retriever.search("compatibility")
    source.write_text("new bytes", encoding="utf8")
    with pytest.raises(StaleIndexError):
        retriever.search("compatibility")
    assert obs.retrieval[-1]["status"] == "stale"
    assert obs.retrieval[-1]["candidates"] > 0

    def fail(*args):
        raise StoreError("store down")

    monkeypatch.setattr(store, "vector_search", fail)
    with pytest.raises(StoreError):
        retriever.search("compatibility")
    assert obs.retrieval[-1]["status"] == "unavailable"


def test_memory_id_without_current_body_proves_no_injection():
    obs = Observation("mem")
    obs.search(
        "memory",
        "q",
        4,
        "ok_hit",
        1,
        [("mem_123", "current secret", "[mem_123; v2; project] history: current secret")],
        perf_counter(),
        scope_sha256="scope",
    )
    msg = HumanMessage(
        content="unavailable",
        additional_kwargs={
            "context_source": "memory",
            "source_ids": ["mem_123"],
        },
    )
    assert not obs.request("plan", [msg])["sources"]
    msg.content = "[mem_123; v1; project] history: old secret"
    assert not obs.request("plan", [msg])["sources"]
    msg.content = "[mem_123; v2; project] history: current secret"
    out = obs.request("plan", [msg])
    assert len(out["sources"]) == 1
    assert "current secret" not in str(out)


@pytest.mark.parametrize(
    ("external", "kind", "raw_tags"),
    [
        (
            True,
            "wrong_additional_assertion",
            {"solved_not_delivered", "unattributed"},
        ),
        (False, "correct_assertion", {"unattributed"}),
        (False, "original_test", {"unattributed"}),
        (None, "unknown", {"external_unavailable", "unattributed"}),
    ],
)
def test_terminal_evidence_does_not_trust_raw_annotations_without_originals(
    external, kind, raw_tags
):
    row = outcome_from_evidence(
        status="failed",
        completion_status="unverified",
        final_digest="a" * 64,
        completions=[],
        checks=[],
        external_resolved=external,
        annotations=[{"kind": kind, "evidence_refs": ["test:failure:1"]}],
        human_required=False,
        safety_events=[],
    )
    assert raw_tags <= set(row["failure_tags"])
    if kind != "unknown":
        # A non-empty evidence_refs list alone no longer attributes a failure.
        assert kind not in row["failure_tags"]
        assert row["attribution"]["claims"][0]["verified"] is False
        assert row["attribution"]["rejected"] == 1
    assert row["external_resolved"] is external
    assert not row["trusted_evidence"]


@pytest.fixture
def verified_evidence():
    return {
        "status": "succeeded",
        "completion_status": "verified",
        "final_digest": "a" * 64,
        "checks": [
            {
                "evidence_id": "check",
                "status": "passed",
                "isolation": "readonly",
                "workspace_version": 2,
                "files_digest": "b" * 64,
            }
        ],
        "completions": [
            {
                "allowed": True,
                "status": "verified",
                "evidence_ids": ["check"],
                "workspace_version": 2,
                "workspace_digest": "b" * 64,
            }
        ],
        "external_resolved": True,
        "annotations": [],
        "human_required": False,
        "safety_events": [],
        "workspace_digest": "b" * 64,
    }


def test_trusted_gate_needs_current_matching_evidence(verified_evidence):
    common = verified_evidence
    assert outcome_from_evidence(**common)["trusted_evidence"]
    common["checks"][0]["workspace_version"] = 1
    assert not outcome_from_evidence(**common)["trusted_evidence"]


@pytest.mark.parametrize(
    ("first_status", "latest_status", "reference", "expected"),
    [
        ("passed", "failed", "check", False),
        ("passed", "passed", "check", False),
        ("failed", "passed", "new", True),
        ("passed", "invalid", "new", False),
    ],
)
def test_latest_check_controls_trust(
    verified_evidence, first_status, latest_status, reference, expected
):
    original = verified_evidence["checks"][0]
    original.update(check_id="required", status=first_status)
    latest = dict(original, evidence_id="new", status=latest_status)
    verified_evidence["checks"].append(latest)
    verified_evidence["completions"][0]["evidence_ids"] = [reference]
    result = outcome_from_evidence(**verified_evidence)
    assert result["trusted_evidence"] is expected
    assert ("solved_not_delivered" in result["failure_tags"]) is not expected


@pytest.mark.parametrize(
    "change",
    [
        {"workspace_version": 3},
        {"files_digest": "c" * 64},
        {"protection_issues": ["changed"]},
        {"agent_initiated": True},
        {"isolation": "none"},
        {"evidence_id": "check"},
        {"check_id": None},
    ],
)
def test_latest_check_cannot_fall_back_to_old_pass(verified_evidence, change):
    original = verified_evidence["checks"][0]
    original["check_id"] = "required"
    latest = dict(original, evidence_id="new")
    latest.update(change)
    verified_evidence["checks"].append(latest)
    assert not outcome_from_evidence(**verified_evidence)["trusted_evidence"]


def test_latest_check_preserves_distinct_required_checks(verified_evidence):
    original = verified_evidence["checks"][0]
    original["check_id"] = "first"
    second = dict(original, evidence_id="second-pass", check_id="second")
    verified_evidence["checks"].append(second)
    verified_evidence["completions"][0]["evidence_ids"].append("second-pass")
    assert outcome_from_evidence(**verified_evidence)["trusted_evidence"]
    verified_evidence["workspace_digest"] = "c" * 64
    assert not outcome_from_evidence(**verified_evidence)["trusted_evidence"]


@pytest.mark.parametrize(
    ("record", "conflict"),
    [
        ("checks", {"source": "agent"}),
        ("checks", {"exit_code": 1}),
        ("completions", {"snapshot_digest": "c" * 64}),
        ("completions", {"stale_evidence": [{"check_id": "required"}]}),
        ("completions", {"missing_checks": ["required"]}),
        ("completions", {"invalid_checks": ["required"]}),
        ("completions", {"evidence_ids": ["check", "check"]}),
    ],
)
def test_latest_check_rejects_contradictory_events(verified_evidence, record, conflict):
    verified_evidence["checks"][0].update(check_id="required", source="harness", exit_code=0)
    verified_evidence[record][0].update(conflict)
    assert not outcome_from_evidence(**verified_evidence)["trusted_evidence"]


def test_grading_replays_original_digest_without_model_or_shared_copy(tmp_path, monkeypatch):
    from evals import experiment_grading
    from evals.graders import CheckResult

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "answer.py").write_text("answer = 41", encoding="utf8")
    digest = experiment_grading.fingerprint(workspace)
    roots = []

    def grader(spec, view, result, **_):
        roots.append(view.root)
        assert result.status.value == "failed"
        assert view.read("answer.py") == "answer = 41"
        if spec["type"] != "tests_intact":
            view.write("answer.py", "changed in grader")
        return CheckResult(spec["type"], spec["type"] != "python")

    monkeypatch.setattr(experiment_grading, "run_check", grader)
    task = {
        "id": "blind",
        "checks": [{"type": k} for k in ("tests_intact", "tests_pass", "python")],
    }
    settings = Settings.model_construct(sandbox="docker")
    verdict, evidence = grade_terminal(task, tmp_path, digest, settings)
    assert verdict is False and len(evidence) == 3
    assert roots[0] == workspace and len(set(roots)) == 3
    assert experiment_grading.fingerprint(workspace) == digest
    (workspace / "answer.py").write_text("answer = 42", encoding="utf8")
    with pytest.raises(ValueError, match="source changed"):
        grade_terminal(task, tmp_path, digest, settings)


def test_ledger_preserves_unknown_reservations_and_rejects_unmatched_receipts():
    reserve = {"kind": "reserve", "id": "r", "trial": "t", "amount": 40}
    pending = audit_ledger([reserve], {"t"})
    assert pending["unsettled_micro_usd"] == 40 and not pending["cleared"]
    settle = {"kind": "settle", "id": "r", "trial": "t", "amount": 19}
    cleared = audit_ledger([reserve, settle], {"t"})
    assert cleared["cleared"] and cleared["settled_micro_usd"] == 19
    with pytest.raises(ValueError, match="settlement"):
        audit_ledger([reserve, {**settle, "id": "wrong"}], {"t"})


@pytest.mark.parametrize(
    ("failed", "timeout", "expected"),
    [(True, True, False), (False, True, None), (False, False, True), (True, False, False)],
)
def test_terminal_mixed_verdict(tmp_path, monkeypatch, failed, timeout, expected):
    from evals import experiment_grading
    from evals.graders import CheckResult

    ws = tmp_path / "workspace"
    ws.mkdir()
    task = {
        "id": "mixed",
        "checks": [{"type": kind} for kind in ("tests_intact", "tests_pass", "python")],
    }

    def check(spec, *_args, **_kwargs):
        kind = spec["type"]
        unavailable = timeout and kind == "python"
        passed = not unavailable and not (failed and kind == "tests_pass")
        return CheckResult(kind, passed, unavailable=unavailable)

    monkeypatch.setattr(experiment_grading, "run_check", check)
    verdict, evidence = grade_terminal(
        task,
        tmp_path,
        experiment_grading.fingerprint(ws),
        Settings.model_construct(sandbox="docker"),
    )
    assert verdict is expected
    assert evidence[-1].get("unavailable", False) is timeout
    assert evidence[1]["passed"] is not failed


@pytest.mark.parametrize(
    ("case", "status"),
    [
        ("threshold", "filtered_empty"),
        ("scope", "scope_violation"),
        ("user", "scope_violation"),
        ("missing_memory_list", "unavailable"),
        ("bad_uri", "unknown"),
        ("level", "unknown"),
        ("unexplained", "unknown"),
    ],
)
def test_memory_requires_filter_evidence(tmp_path, case, status):
    settings = Settings.model_construct(
        memory_project="one", memory_state_path=tmp_path / "state.sqlite3"
    )
    scope = FactScope.project("one")
    obs = Observation("isolated")
    fixture = FixtureViking()
    with fixture.client() as client:
        memory = ObservedMemory(settings, client=client, observation=obs)
        seed_history(memory, settings, [dict(id="one", description="violet", content="violet")])
        uri = next(iter(fixture.files))
        if case == "scope":
            uri = FactScope.project("two").fact_uri("mem_" + "a" * 32)
        if case == "user":
            uri = uri.replace("viking://~/", "viking://user/other/")
        if case == "bad_uri":
            uri = scope.facts_root + "/broken.md"
        hit = {"uri": uri, "score": 0.1, "level": 1 if case == "level" else 2}
        original = fixture.handle

        def handle(request):
            if request.url.path == "/api/v1/search/find":
                if case == "missing_memory_list":
                    return httpx.Response(200, json={"status": "ok", "result": {"resources": []}})
                return httpx.Response(200, json={"status": "ok", "result": {"memories": [hit]}})
            return original(request)

        fixture.handle = handle
        with fixture.client() as search_client:
            search_client.user = "local"
            reader = ObservedMemory(settings, client=search_client, observation=obs)
            outcome = reader.recall_facts(
                "unrelatedword",
                scope=scope,
                min_score=0.5 if case == "threshold" else 0.0,
                lexical_anchor=True,
            )
            assert not outcome.facts
    row = obs.retrieval[-1]
    assert row["status"] == status
    assert uri not in str(row)


@pytest.mark.parametrize("kinds", [("start",), ("end",), ("start", "start", "end")])
def test_budget_rejects_unpaired_sessions(kinds):
    journal = [dict(kind=k, at=1, seconds=2) for k in kinds]
    with pytest.raises(ValueError, match="session"):
        audit_ledger(journal, {"t"})


def logged_sources(obs):
    return dict(
        run_id=obs.run_id,
        retrieval=obs.retrieval,
        requests=obs.requests,
        memory_reads=obs.memory_reads,
        tool_events=obs.tool_events,
    )


def tool_observation():
    obs = Observation("tool-run")
    bus = EventBus(obs.run_id)
    bus.subscribe(obs.observe_event)
    obs.request("chat", [])["state"] = "returned"
    bus.emit(EventType.TOOL_CALLED, tool="search_knowledge", call_id="call-1")
    obs.search("rag", "q", 1, "ok_hit", 1, [("one", " document \n", "document")], perf_counter())
    msg = ToolMessage(content="document", tool_call_id="call-1")
    bus.emit(EventType.TOOL_RESULT, tool="search_knowledge", call_id="call-1", ok=True)
    obs.request("chat", [msg])["state"] = "returned"
    obs.request("chat", [msg])["state"] = "returned"
    return obs, msg


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "id",
        "body",
        "call",
        "failed",
        "future-retrieval",
        "future-result",
        "other-run",
        "missing-reference",
        "duplicate-sequence",
    ],
)
def test_tool_injection_needs_original_successful_retrieval(change):
    obs, _ = tool_observation()
    row = deepcopy(logged_sources(obs))
    assert len(row["requests"][-1]["sources"]) == 1
    source = row["requests"][-1]["sources"][0]
    if change == "id":
        source["id"] = "another"
    elif change == "body":
        source["body_sha256"] = "c" * 64
    elif change == "call":
        source["tool_call_id"] = "different-call"
    elif change == "failed":
        row["tool_events"][-1]["ok"] = False
    elif change == "future-retrieval":
        row["retrieval"][0]["seq"] = source["retrieval_seq"] = 100
    elif change == "future-result":
        row["tool_events"][-1]["seq"] = 100
    elif change == "other-run":
        row["retrieval"][0]["run_id"] = "another-run"
    elif change == "missing-reference":
        del source["retrieval_seq"]
    elif change == "duplicate-sequence":
        row["requests"][0]["seq"] = row["retrieval"][0]["seq"]
    assert knowledge_observation.consistent_sources(row) is (change == "none")


@pytest.mark.parametrize("readback", ["same", "changed", "lost", "changed-version"])
def test_ground_memory_readback_controls_injection_evidence(readback):
    obs = Observation("mem-run")
    original = ("one", "violet", "[one; v1; project] color: violet")
    obs.search("memory", "q", 4, "ok_hit", 1, [original], perf_counter(), scope_sha256="scope")
    current = {
        "same": original,
        "changed": ("one", "amber", "[one; v2; project] color: amber"),
        "lost": None,
        "changed-version": ("one", "violet", "[one; v2; project] color: violet"),
    }[readback]
    obs.memory_read("one", "scope", current)
    msg = HumanMessage(
        content=(current or original)[2],
        additional_kwargs=dict(context_source="memory", source_ids=["one"]),
    )
    obs.request("chat", [msg])["state"] = "returned"
    row = logged_sources(obs)
    assert len(row["requests"][0]["sources"]) == 1
    assert knowledge_observation.consistent_sources(row) is (readback == "same")


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("valid", True),
        ("missing", False),
        ("future", False),
        ("before-recall", False),
        ("wrong-scope", False),
        ("wrong-body", False),
        ("wrong-version", False),
        ("empty-read", False),
        ("later-empty-overrides-valid", False),
        ("recovered", True),
    ],
)
def test_ground_memory_requires_prior_readback_after_recall(case, expected):
    obs = Observation("memory-order")
    fact = ("one", "violet", "[one; v1; project] color: violet")
    obs.search("memory", "q", 4, "ok_hit", 1, [fact], perf_counter(), scope_sha256="scope")
    message = HumanMessage(
        content=fact[2],
        additional_kwargs=dict(context_source="memory", source_ids=["one"]),
    )
    if case == "valid":
        obs.memory_read("one", "scope", fact)
    elif case == "future":
        obs.request("chat", [message])["state"] = "returned"
        obs.memory_read("one", "scope", fact)
    elif case == "before-recall":
        obs.memory_read("one", "scope", fact)
    elif case == "wrong-scope":
        obs.memory_read("one", "another-scope", fact)
    elif case == "wrong-body":
        obs.memory_read("one", "scope", ("one", "amber", "[one; v2; project] color: amber"))
    elif case == "wrong-version":
        obs.memory_read("one", "scope", ("one", "violet", "[one; v2; project] color: violet"))
    elif case == "empty-read":
        obs.memory_read("one", "scope", None)
    elif case == "later-empty-overrides-valid":
        obs.memory_read("one", "scope", fact)
        obs.memory_read("one", "scope", None)
    elif case == "recovered":
        obs.memory_read("one", "scope", None)
        obs.memory_read("one", "scope", fact)
    if case != "future":
        obs.request("chat", [message])["state"] = "returned"
    row = logged_sources(obs)
    if case == "before-recall":
        row["retrieval"][0]["seq"] = 2
        row["memory_reads"][0]["seq"] = 1
        row["requests"][0]["sources"][0]["retrieval_seq"] = 2
    assert knowledge_observation.consistent_sources(row) is expected


def test_tool_memory_source_does_not_require_ground_readback():
    obs = Observation("tool-memory")
    bus = EventBus(obs.run_id)
    bus.subscribe(obs.observe_event)
    obs.request("chat", [])["state"] = "returned"
    bus.emit(EventType.TOOL_CALLED, tool="recall", call_id="call-memory")
    obs.search(
        "memory",
        "q",
        4,
        "ok_hit",
        1,
        [("mem_" + "1" * 32, "violet", "[one; v1; project] color: violet")],
        perf_counter(),
        scope_sha256="scope",
    )
    bus.emit(EventType.TOOL_RESULT, tool="recall", call_id="call-memory", ok=True)
    obs.request("chat", [ToolMessage(content="violet", tool_call_id="call-memory")])["state"] = (
        "returned"
    )
    assert not obs.memory_reads
    assert len(obs.requests[-1]["sources"]) == 1
    assert knowledge_observation.consistent_sources(logged_sources(obs))


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("valid", True),
        ("missing-without-injection", False),
        ("ground-substitution", False),
        ("duplicate-tool-retrieval", False),
        ("wrong-call", False),
        ("wrong-kind", False),
        ("future-result", False),
        ("failed-call-without-injection", True),
    ],
)
def test_successful_tool_call_requires_matching_tool_retrieval(case, expected):
    obs, _ = tool_observation()
    row = deepcopy(logged_sources(obs))
    if case == "missing-without-injection":
        row["retrieval"] = []
        for request in row["requests"]:
            request["sources"] = []
    elif case == "ground-substitution":
        row["retrieval"][0].update(channel="ground", call_id=None)
        for request in row["requests"]:
            request["sources"] = []
    elif case == "duplicate-tool-retrieval":
        duplicate = deepcopy(row["retrieval"][0])
        duplicate["seq"] = 4
        duplicate["sources"][0]["body_sha256"] = "f" * 64
        row["retrieval"].append(duplicate)
        row["tool_events"][-1]["seq"] = 5
        for request, seq in zip(row["requests"][1:], (6, 7), strict=True):
            request["seq"] = seq
    elif case == "wrong-call":
        row["retrieval"][0]["call_id"] = "another-call"
    elif case == "wrong-kind":
        row["retrieval"][0]["kind"] = "memory"
    elif case == "future-result":
        row["tool_events"][-1]["seq"] = 100
    elif case == "failed-call-without-injection":
        row["tool_events"][-1]["ok"] = False
        row["requests"] = row["requests"][:1]
    assert knowledge_observation.consistent_sources(row) is expected


@pytest.mark.parametrize(
    ("status", "sources"),
    [
        ("ok_empty", []),
        ("ok_hit", [("mem_" + "2" * 32, "amber", "[two; v1; project] color: amber")]),
    ],
)
def test_successful_tool_call_allows_empty_or_uninjected_retrieval(status, sources):
    obs = Observation("tool-positive")
    bus = EventBus(obs.run_id)
    bus.subscribe(obs.observe_event)
    obs.request("chat", [])["state"] = "returned"
    bus.emit(EventType.TOOL_CALLED, tool="recall", call_id="call-positive")
    obs.search(
        "memory",
        "q",
        4,
        status,
        len(sources),
        sources,
        perf_counter(),
        scope_sha256="scope",
    )
    bus.emit(EventType.TOOL_RESULT, tool="recall", call_id="call-positive", ok=True)
    obs.request("chat", [])["state"] = "returned"
    row = logged_sources(obs)
    assert not any(request["sources"] for request in row["requests"])
    assert knowledge_observation.consistent_sources(row)


@pytest.mark.parametrize("status", ["disabled", "not_attempted", "partial", "unavailable", "stale"])
def test_successful_tool_call_cannot_use_non_normal_retrieval_status(status):
    obs, _ = tool_observation()
    row = deepcopy(logged_sources(obs))
    row["retrieval"][0]["status"] = status
    for request in row["requests"][1:]:
        request["sources"] = []
    assert not knowledge_observation.consistent_sources(row)


@pytest.mark.parametrize("status", ["disabled", "not_attempted"])
def test_ground_retrieval_cannot_use_non_executed_status(status):
    obs = Observation("ground-status")
    obs.search(
        "memory",
        "q",
        4,
        "ok_empty",
        0,
        [],
        perf_counter(),
        scope_sha256="scope",
    )
    obs.request("chat", [])["state"] = "returned"
    row = logged_sources(obs)
    row["retrieval"][0]["status"] = status
    assert not knowledge_observation.consistent_sources(row)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("orphan", False),
        ("wrong-scope", False),
        ("valid-without-injection", True),
    ],
)
def test_memory_reads_require_prior_same_scope_ground_hit(case, expected):
    if case == "orphan":
        row = {
            "run_id": "orphan",
            "retrieval": [],
            "requests": [
                {
                    "run_id": "orphan",
                    "seq": 2,
                    "ordinal": 1,
                    "protocol": "chat",
                    "sources": [],
                    "state": "returned",
                }
            ],
            "memory_reads": [
                {
                    "run_id": "orphan",
                    "seq": 1,
                    "id": "mem_" + "1" * 32,
                    "scope_sha256": "scope",
                    "body_sha256": "1" * 64,
                    "rendered_sha256": "2" * 64,
                }
            ],
            "tool_events": [],
        }
    else:
        obs = Observation("read-scope")
        fact = ("one", "violet", "[one; v1; project] color: violet")
        obs.search(
            "memory",
            "q",
            4,
            "ok_hit",
            1,
            [fact],
            perf_counter(),
            scope_sha256="scope",
        )
        obs.memory_read("one", "other" if case == "wrong-scope" else "scope", fact)
        obs.request("chat", [])["state"] = "returned"
        row = logged_sources(obs)
    assert knowledge_observation.consistent_sources(row) is expected
