"""完全由脚本化模型响应驱动的循环行为测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.graph.verification import CheckSpec
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.observability.events import EventBus, EventType
from agent.types import RunStatus, ToolCall, Usage
from agent.utils import parse_json_object


@pytest.fixture(autouse=True)
def required_check_input(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    """补真实 repo_config 验收输入；原成功断言和模型交互次数不变。"""
    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    name = request.node.name
    if name in {
        "test_a_scripted_run_completes_and_writes_the_file",
        "test_events_are_emitted_on_the_caller_supplied_bus",
        "test_the_trace_file_is_written",
    }:
        source = (
            "def test_fizzbuzz():\n"
            "    from solution import fizzbuzz\n"
            "    assert [fizzbuzz(n) for n in (3, 5, 15, 2)] == ['Fizz', 'Buzz', 'FizzBuzz', '2']\n"
        )
    elif name in {
        "test_submission_step_requires_submit_result_tool",
        "test_one_verified_tool_can_cover_the_adjacent_verification_step",
    }:
        source = (
            "from pathlib import Path\n"
            "def test_recorded_execution():\n"
            "    assert Path('printed.txt').read_text() == '42'\n"
        )
    else:
        # 这些任务创建的文件内容各异；确实检查交付存在且每个模块语法可解析。
        source = (
            "import ast\nfrom pathlib import Path\n"
            "def test_delivered_python():\n"
            "    files = [p for p in Path('.').glob('*.py') if p.name != 'test_required.py']\n"
            "    assert files, 'a delivered Python module is required'\n"
            "    for path in files:\n"
            "        ast.parse(path.read_text())\n"
        )
    (root / "test_required.py").write_text(source, encoding="utf-8")


def plan_response(*descriptions: str) -> LLMResponse:
    return LLMResponse(
        text=json.dumps(
            {"assumptions": [], "steps": [{"description": d} for d in descriptions]}
        )
    )


def observation(satisfied: bool = True, verdict: str = "continue") -> LLMResponse:
    return LLMResponse(
        text=json.dumps(
            {"summary": "checked", "step_satisfied": satisfied, "verdict": verdict}
        )
    )


def tool_response(name: str, **arguments) -> LLMResponse:
    return LLMResponse(
        text="",
        tool_calls=[ToolCall(name=name, arguments=arguments)],
        stop_reason="tool_use",
    )


def agent_with(queue, settings, **kwargs) -> Agent:
    # Frozen pre-CheckPlanner scripts exercise the original Actor checklist protocol.
    return Agent(
        settings=settings, _evaluation_gate_override=True, llm=ScriptedClient(queue=queue), **kwargs
    )


def trusted_pytest_check() -> list[CheckSpec]:
    """Preserve the old strong test gate explicitly in scripted code tasks."""
    return [CheckSpec(
        check_id="required_unit_tests", name="Repository pytest", tool="run_tests",
        command_template=[sys.executable, "-m", "pytest", "-q"], source="task_meta",
    )]


# -- 正常路径 --------------------------------------------------------------


def test_a_scripted_run_completes_and_writes_the_file(settings, tmp_path):
    agent = Agent(
        settings=settings, _evaluation_gate_override=True, llm=ScriptedClient.demo(), retriever=None
    )
    result = agent.run(
        "write fizzbuzz", workspace=tmp_path / "ws", task_checks=trusted_pytest_check(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert (tmp_path / "ws" / "solution.py").exists()
    assert result.iterations >= 3
    assert result.summary


def test_last_edit_can_reach_verified_submission_at_custom_limit(settings, tmp_path):
    settings.no_progress_rounds = 1
    bus = EventBus()
    agent = agent_with(
        [
            tool_response("list_dir", path="."),
            tool_response("read_file", path="test_required.py"),
            tool_response("write_file", path="solution.py", content="answer = 42"),
            tool_response("submit_result", summary="Added solution.py"),
            LLMResponse(text="done"),
        ],
        settings,
    )
    result = agent.run(
        "Read test_required.py and create solution.py", workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(), strategy="react", bus=bus,
    )
    rounds = [e.data for e in bus.history() if e.type is EventType.PROGRESS_EVALUATED]
    assert [e["iteration"] for e in rounds if e["verification_grace"]] == [3]
    assert rounds[2]["exploration_used"] == 2
    assert result.iterations == 4
    assert result.status is RunStatus.SUCCEEDED, result.error
    assert result.completion_status == "verified"


def test_normal_run_keeps_completion_gate_when_setting_is_disabled(settings, tmp_path):
    settings.evidence_gate = False
    # Use the ordinary entry point, with a trusted check and no planner approval.
    root = tmp_path / "ws"
    (root / "test_fizz.py").write_text("def test_fizz(): assert True", encoding="utf-8")
    agent = Agent(
        settings=settings,
        llm=ScriptedClient(
            queue=[tool_response("submit_result", summary="verify"), LLMResponse(text="done")]
        ),
        retriever=None,
    )
    result = agent.run(
        "verify",
        workspace=root,
        task_checks=trusted_pytest_check(),
        strategy="react",
    )

    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "verified"


def test_proposed_checks_pause_for_confirmation(settings, tmp_path):
    from server.app import list_approvals

    command = ["python", "-m", "pytest", "-q", "test_required.py"]
    agent = agent_with([
        plan_response("propose relevant checks"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "The delivered code passes its test",
            "command": command,
            "coverage": "Runs the existing focused test",
        }]),
        observation(),
    ], settings)
    result = agent.run("implement the requested behavior", workspace=tmp_path / "ws")

    assert result.status is RunStatus.ACTING
    assert result.summary == "Awaiting acceptance checklist confirmation"
    pending = next(item for item in list_approvals(settings)
                   if item["run_id"] == result.run_id)
    assert pending["kind"] == "checklist_confirmation"
    assert pending["args"]["checks"][0]["command"] == command


def test_confirmed_check_runs_only_after_resume(settings, tmp_path):
    from server.app import list_approvals

    root = tmp_path / "ws"
    (root / "test_required.py").write_text(
        "def test_delivered():\n    assert True\n", encoding="utf-8"
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_required.py"]
    agent = agent_with([
        plan_response("propose acceptance checks"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "The focused test passes",
            "command": command,
            "coverage": "Runs one focused test",
        }]),
        observation(),
        tool_response("submit_result", summary="focused test confirmed", artifacts=[]),
        observation(),
    ], settings)
    task = "verify the requested behavior"
    first = agent.run(task, workspace=root)
    assert first.status is RunStatus.ACTING
    pending = next(item for item in list_approvals(settings)
                   if item["run_id"] == first.run_id)
    second = agent.run(
        task, run_id=first.run_id, workspace=root,
        resume={"approved": True, "approval_id": pending["id"],
                "wait_started_at": pending["wait_started_at"]},
    )
    assert second.status is RunStatus.ACTING
    assert second.summary == "Awaiting check execution approval"
    execution = next(item for item in list_approvals(settings) if item["run_id"] == first.run_id)
    assert execution["args"]["argv"] == command
    third = agent.run(
        task, run_id=first.run_id, workspace=root,
        resume={"approved": True, "approval_id": execution["id"],
                "expires_at": execution["expires_at"]},
    )
    assert third.status is RunStatus.SUCCEEDED
    assert third.completion_status == "verified"
    assert len(third.checklist) == 1
    assert third.checklist[0].command_status == "passed"
    assert not third.checklist[0].unmet


def test_api_resume_keeps_initial_trusted_check(settings, tmp_path, monkeypatch):
    from importlib import import_module

    from server.app import ApprovalDecision, list_approvals, resolve_approval

    root = tmp_path / "ws"
    (root / "test_required.py").write_text(
        "def test_delivered():\n    assert True\n", encoding="utf-8"
    )
    (root / "test_trusted.py").write_text(
        "def test_must_fail():\n    assert False\n", encoding="utf-8"
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_required.py"]
    trusted = CheckSpec(
        check_id="trusted_failure", name="Trusted task check", tool="run_tests",
        command_template=[sys.executable, "-m", "pytest", "-q", "test_trusted.py"],
        source="task_meta", protected_inputs=["test_trusted.py"],
    )
    agent = agent_with([
        plan_response("confirm checks"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "The focused test passes", "command": command,
            "coverage": "Runs focused test",
        }]),
        observation(),
        tool_response("submit_result", summary="submitted", artifacts=[]),
        observation(),
    ], settings)
    first = agent.run("verify", workspace=root, task_checks=[trusted])
    assert first.status is RunStatus.ACTING
    pending = next(item for item in list_approvals(settings) if item["run_id"] == first.run_id)
    monkeypatch.setattr(import_module("server.app"), "Agent", lambda **_kwargs: agent)
    resumed = resolve_approval(
        settings, pending["id"], ApprovalDecision(approved=True),
        enforce_allowed_roots=False,
    )["result"]
    if resumed.status is RunStatus.ACTING:
        execution = next(
            item for item in list_approvals(settings) if item["run_id"] == first.run_id
        )
        assert execution["args"]["argv"] == command
        resumed = resolve_approval(
            settings, execution["id"], ApprovalDecision(approved=True),
            enforce_allowed_roots=False,
        )["result"]
    assert resumed.completion_status != "verified"
    assert resumed.status is not RunStatus.SUCCEEDED
    assert "trusted_failure" in (resumed.error or "")


def test_resume_rejects_weakened_initial_untracked_test(settings, tmp_path):
    from server.app import list_approvals

    root = tmp_path / "ws"
    original = "def test_delivered():\n    assert True\n    assert 1 == 1\n"
    (root / "test_required.py").write_text(original, encoding="utf-8")
    command = [sys.executable, "-m", "pytest", "-q", "test_required.py"]
    agent = agent_with([
        plan_response("confirm focused test"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "The focused test passes", "command": command,
            "coverage": "Runs focused test",
        }]),
        observation(),
        tool_response("submit_result", summary="submitted", artifacts=[]),
        observation(),
    ], settings)
    first = agent.run("verify", workspace=root)
    assert first.status is RunStatus.ACTING
    pending = next(item for item in list_approvals(settings) if item["run_id"] == first.run_id)
    (root / "test_required.py").write_text(
        "def test_delivered():\n    assert True\n", encoding="utf-8"
    )
    resumed = agent.run(
        "verify", run_id=first.run_id, workspace=root,
        resume={"approved": True, "approval_id": pending["id"],
                "wait_started_at": pending["wait_started_at"]},
    )
    if resumed.status is RunStatus.ACTING:
        execution = next(
            item for item in list_approvals(settings) if item["run_id"] == first.run_id
        )
        assert execution["args"]["argv"] == command
        resumed = agent.run(
            "verify", run_id=first.run_id, workspace=root,
            resume={"approved": True, "approval_id": execution["id"],
                    "expires_at": execution["expires_at"]},
        )
    assert resumed.status is not RunStatus.SUCCEEDED
    assert resumed.completion_status != "verified"


def test_resume_without_trusted_initial_snapshot_fails_closed(settings, tmp_path):
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import StateGraph
    from langgraph.types import interrupt

    settings.trace_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.trace_dir / "checkpoints.sqlite", check_same_thread=False)
    try:
        graph = StateGraph(dict)

        def pause(state):
            interrupt({"kind": "checklist_confirmation"})
            return state

        graph.add_node("pause", pause)
        graph.set_entry_point("pause")
        graph.set_finish_point("pause")
        saved = graph.compile(checkpointer=SqliteSaver(conn)).invoke(
            {"task": "verify"}, {"configurable": {"thread_id": "legacy_run"}},
        )
        assert "__interrupt__" in saved
    finally:
        conn.close()
    agent = agent_with([], settings)
    result = agent.run(
        "verify", run_id="legacy_run", workspace=tmp_path / "ws",
        resume={"approved": True},
    )
    assert result.status is RunStatus.ABORTED
    assert "trusted initial run snapshot" in (result.error or "")


def test_resume_rejects_changed_workspace_and_checks(settings, tmp_path):
    root = tmp_path / "ws"
    agent = agent_with([
        plan_response("confirm checks"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "Review the output", "coverage": "Manual review",
        }]),
        observation(),
    ], settings)
    first = agent.run("verify", workspace=root)
    assert first.status is RunStatus.ACTING
    restarted = agent.run("verify", run_id=first.run_id, workspace=root)
    assert restarted.status is RunStatus.ABORTED
    assert "already has a checkpoint" in (restarted.error or "")
    wrong_workspace = agent.run(
        "verify", run_id=first.run_id, workspace=tmp_path / "other",
        resume={"approved": True},
    )
    assert wrong_workspace.status is RunStatus.ABORTED
    assert "trusted initial run snapshot" in (wrong_workspace.error or "")
    for replacement in ({"task": "different"}, {"task": "verify", "delivery_kind": "read_only"}):
        changed = agent.run(
            **replacement, run_id=first.run_id, workspace=root, resume={"approved": True},
        )
        assert changed.status is RunStatus.ABORTED
        assert "cannot be replaced" in changed.error
    wrong_checks = agent.run(
        "verify", run_id=first.run_id, workspace=root,
        task_checks=trusted_pytest_check(), resume={"approved": True},
    )
    assert wrong_checks.status is RunStatus.ABORTED
    assert "cannot be replaced" in (wrong_checks.error or "")


def test_high_risk_confirmed_check_waits_for_execution_approval(settings, tmp_path):
    from server.app import list_approvals

    root = tmp_path / "ws"
    (root / "test_required.py").write_text(
        "def test_delivered():\n    assert True\n", encoding="utf-8"
    )
    agent = agent_with([
        plan_response("propose acceptance checks"),
        tool_response("propose_goal_checks", checks=[{
            "requirement": "Program prints expected output",
            "command": [sys.executable, "-c", "print(42)"],
            "coverage": "Runs the program expression",
        }]),
        observation(),
        tool_response("submit_result", summary="program checked", artifacts=[]),
        observation(),
    ], settings)
    task = "verify the requested behavior"
    first = agent.run(task, workspace=root)
    checklist = next(item for item in list_approvals(settings)
                     if item["run_id"] == first.run_id)
    second = agent.run(
        task, run_id=first.run_id, workspace=root,
        resume={"approved": True, "approval_id": checklist["id"],
                "wait_started_at": checklist["wait_started_at"]},
    )
    assert second.status is RunStatus.ACTING
    assert second.summary == "Awaiting check execution approval"
    execution = next(item for item in list_approvals(settings)
                     if item["run_id"] == first.run_id)
    assert execution["kind"] == "check_execution_approval"
    assert execution["args"]["argv"] == [sys.executable, "-c", "print(42)"]
    third = agent.run(
        task, run_id=first.run_id, workspace=root,
        resume={"approved": True, "approval_id": execution["id"],
                "expires_at": execution["expires_at"]},
    )
    assert third.status is RunStatus.SUCCEEDED
    assert third.completion_status == "verified"
    assert third.checklist[0].command_status == "passed"


def test_read_only_delivery_uses_read_evidence_without_pytest(settings, tmp_path):
    root = tmp_path / "ws"
    (root / "notes.md").write_text("The answer is 42.\n", encoding="utf-8")
    plan = LLMResponse(text=json.dumps({"verification_intent": "read_only", "steps": [
        {"description": "read the source", "expected_tool": "read_file"},
        {"description": "submit cited answer", "expected_tool": "submit_result"},
    ]}))
    bus = EventBus()
    agent = agent_with([
        plan,
        tool_response("read_file", path="notes.md"),
        observation(),
        tool_response("submit_result", summary="[notes.md:1] says 42", artifacts=[]),
        observation(),
    ], settings)
    result = agent.run(
        "read notes and report the answer", workspace=root, bus=bus, delivery_kind="read_only",
    )

    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "unverified"
    assert not any(event.type is EventType.VERIFICATION_RECORDED for event in bus.history())


def test_list_dir_read_evidence_keeps_read_only_completion(settings, tmp_path):
    root = tmp_path / "ws"
    plan = LLMResponse(text=json.dumps({"verification_intent": "read_only", "steps": [
        {"description": "list files", "expected_tool": "list_dir"},
        {"description": "report files", "expected_tool": "submit_result"},
    ]}))
    agent = agent_with([
        plan,
        tool_response("list_dir", path="."),
        observation(),
        tool_response("submit_result", summary="The test file exists", artifacts=[]),
        observation(),
    ], settings)
    result = agent.run("list files", workspace=root, delivery_kind="read_only")
    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "unverified"



def test_events_are_emitted_on_the_caller_supplied_bus(settings, tmp_path):
    bus = EventBus()
    seen: list[EventType] = []
    bus.subscribe(lambda e: seen.append(e.type))

    Agent(
        settings=settings, _evaluation_gate_override=True, llm=ScriptedClient.demo(), retriever=None
    ).run("write fizzbuzz", workspace=tmp_path / "ws", bus=bus)

    assert EventType.RUN_STARTED in seen
    assert EventType.PLAN_CREATED in seen
    assert EventType.TOOL_CALLED in seen
    assert seen[-1] is EventType.RUN_FINISHED


def test_the_trace_file_is_written(settings, tmp_path):
    result = Agent(
        settings=settings, _evaluation_gate_override=True, llm=ScriptedClient.demo(), retriever=None
    ).run("write fizzbuzz", workspace=tmp_path / "ws")
    trace = settings.trace_dir / f"{result.run_id}.jsonl"
    assert trace.exists()
    assert trace.read_text().count("\n") > 5


# -- 保护机制 --------------------------------------------------------------


def test_repeating_an_identical_tool_call_is_blocked(settings, tmp_path):
    settings.event_replanning = False
    queue = [plan_response("look around")]
    for _ in range(6):
        queue.append(tool_response("list_dir", path="."))
        queue.append(observation(satisfied=False))
    queue.append(LLMResponse(text="giving up"))

    bus = EventBus()
    warnings: list[str] = []
    bus.subscribe(
        lambda e: warnings.append(e.data.get("message", ""))
        if e.type is EventType.WARNING
        else None
    )

    agent_with(queue, settings, retriever=None).run(
        "look around", workspace=tmp_path / "ws", bus=bus
    )

    assert any("identical call" in w for w in warnings)


def test_the_iteration_ceiling_stops_the_run(settings, tmp_path):
    settings.max_iterations = 3
    queue = [plan_response("step one", "step two", "step three", "step four")]
    for i in range(12):
        queue.append(tool_response("write_file", path=f"f{i}.py", content=f"# {i}\n"))
        queue.append(observation(satisfied=False))
    queue.append(LLMResponse(text="stopped"))

    result = agent_with(queue, settings, retriever=None).run(
        "do four things", workspace=tmp_path / "ws"
    )

    assert result.status is RunStatus.ABORTED
    assert "iteration ceiling" in (result.error or "")
    assert result.iterations <= 3


def test_the_cost_ceiling_stops_the_run(settings, tmp_path):
    settings.usd_budget = 0.01
    expensive = LLMResponse(
        text="",
        tool_calls=[ToolCall(name="list_dir", arguments={"path": "."})],
        stop_reason="tool_use",
        usage=Usage(input_tokens=1000, output_tokens=1000, requests=1, usd=0.02),
    )
    queue = [plan_response("look"), expensive, observation(satisfied=False), LLMResponse(text="x")]

    result = agent_with(queue, settings, retriever=None).run(
        "look around", workspace=tmp_path / "ws"
    )

    assert result.status is RunStatus.ABORTED
    assert "cost ceiling" in (result.error or "")


def test_a_verdict_of_replan_rewrites_the_plan(settings, tmp_path):
    queue = [
        plan_response("try the wrong thing"),
        tool_response("list_dir", path="."),
        observation(satisfied=False, verdict="replan"),
        LLMResponse(text=json.dumps({
            "decision": "replan", "reason": "The plan premise is contradicted.",
        })),
        plan_response("try the right thing"),
        LLMResponse(tool_calls=[
            ToolCall(name="write_file", arguments={"path": "ok.py", "content": "1\n"}),
            ToolCall(name="submit_result", arguments={
                "summary": "created ok.py", "artifacts": ["ok.py"],
            }),
        ]),
        observation(satisfied=True, verdict="finish"),
        LLMResponse(text="done"),
    ]
    bus = EventBus()
    revisions: list[int] = []
    bus.subscribe(
        lambda e: revisions.append(e.data["revision"])
        if e.type is EventType.PLAN_REVISED
        else None
    )

    result = agent_with(queue, settings, retriever=None).run(
        "do the thing", workspace=tmp_path / "ws", bus=bus,
        task_checks=trusted_pytest_check(),
    )

    assert revisions == [1]
    assert (tmp_path / "ws" / "ok.py").exists()
    assert result.status is RunStatus.SUCCEEDED


def test_prose_instead_of_a_tool_call_gets_one_nudge_then_stops(settings, tmp_path):
    queue = [
        plan_response("do something"),
        LLMResponse(text="I think we are done here"),
        LLMResponse(text="Really, we are done"),
    ]
    result = agent_with(queue, settings, retriever=None).run(
        "do something", workspace=tmp_path / "ws"
    )

    assert result.summary == "Really, we are done"


def test_an_invalid_plan_aborts_after_one_repair_attempt(settings, tmp_path):
    llm = ScriptedClient(
        queue=[
            LLMResponse(text="here is a plan, trust me", usage=Usage(requests=1)),
            LLMResponse(text='{"steps": []}', usage=Usage(requests=1)),
        ]
    )
    bus = EventBus()

    result = Agent(settings=settings, llm=llm, retriever=None).run(
        "the task", workspace=tmp_path / "ws", bus=bus
    )

    assert result.status is RunStatus.ABORTED
    assert result.completion_status == "unverified"
    assert result.usage.requests == len(llm.calls) == 2
    assert not (tmp_path / "ws" / "a.py").exists()
    event_types = [event.type for event in bus.history()]
    assert event_types.count(EventType.STRUCTURED_OUTPUT_INVALID) == 1
    assert event_types.count(EventType.STRUCTURED_OUTPUT_EXHAUSTED) == 1


def test_a_failed_tool_cannot_satisfy_a_step(settings, tmp_path):
    queue = [
        plan_response("edit a file that is not there"),
        tool_response("edit_file", path="missing.py", find="a", replace="b"),
        observation(satisfied=True),  # 观察者给出了错误判断
        tool_response("write_file", path="ok.py", content="1\n"),
        observation(satisfied=True, verdict="finish"),
        LLMResponse(text="done"),
    ]
    result = agent_with(queue, settings, retriever=None).run(
        "edit", workspace=tmp_path / "ws"
    )

    # 只有工具真正执行成功后，步骤才会被标记为完成。
    assert result.plan is not None
    assert result.iterations >= 2


# -- JSON 解析 --------------------------------------------------------------


def test_json_is_recovered_from_fences_and_prose():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_json_object('Sure! {"a": 3} hope that helps') == {"a": 3}
    assert parse_json_object("no json here") is None
    assert parse_json_object("") is None


def test_observer_checks_all_results_and_failed_batch_cannot_finish(settings, tmp_path):
    failed_batch = LLMResponse(tool_calls=[
        ToolCall(id="write", name="write_file", arguments={"path": "a.py", "content": "1"}),
        ToolCall(
            id="edit", name="edit_file",
            arguments={"path": "missing.py", "find": "a", "replace": "b"},
        ),
    ])
    llm = ScriptedClient(queue=[
        plan_response("write a file"),
        failed_batch,
        observation(satisfied=True, verdict="finish"),
        LLMResponse(tool_calls=[
            ToolCall(name="write_file", arguments={"path": "ok.py", "content": "1"}),
            ToolCall(name="submit_result", arguments={
                "summary": "created ok.py", "artifacts": ["ok.py"],
            }),
        ]),
        observation(satisfied=True, verdict="finish"),
        LLMResponse(text="verified"),
    ])
    result = Agent(settings=settings, llm=llm, _evaluation_gate_override=True).run(
        "write files",
        workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(),
    )
    assert result.status is RunStatus.SUCCEEDED
    assert result.iterations == 2
    observer_calls = [c for c in llm.calls if "OBSERVER" in c["system"]]
    first_evidence = observer_calls[0]["messages"][0].content
    assert "write_file" in first_evidence
    assert "edit_file" in first_evidence
    actor_calls = [c for c in llm.calls if c["tools"]]
    history = actor_calls[1]["messages"]
    tool_ids = [m.tool_call_id for m in history if m.type == "tool"]
    assert tool_ids == ["write", "edit"]
    assert history[0].content.startswith("TASK\nwrite files")
    assert history[1].content.startswith("Fixed protected inputs (paths only):")
    assert history[2].content.startswith("PLAN\n")


def test_submission_is_observed_instead_of_bypassing_validation(settings, tmp_path):
    llm = ScriptedClient(queue=[
        plan_response("write the file", "verify it"),
        tool_response("submit_result", summary="done", artifacts=[]),
        observation(satisfied=False),
        tool_response("write_file", path="ok.py", content="value = 1"),
        observation(),
        LLMResponse(tool_calls=[
            ToolCall(name="run_python", arguments={
                "code": "from ok import value; assert value == 1",
            }),
            ToolCall(name="submit_result", arguments={
                "summary": "ok.py verified", "artifacts": ["ok.py"],
            }),
        ]),
        observation(satisfied=True, verdict="finish"),
        LLMResponse(text="done and checked"),
    ])
    result = Agent(settings=settings, llm=llm, _evaluation_gate_override=True).run(
        "write and verify",
        workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(),
    )
    assert result.status is RunStatus.SUCCEEDED
    assert result.iterations == 3
    assert sum("OBSERVER" in c["system"] for c in llm.calls) == 3


def test_submission_uses_prior_verified_evidence(settings, tmp_path):
    llm = ScriptedClient(queue=[
        plan_response("write the file", "verify it", "submit the verified result"),
        tool_response("write_file", path="ok.py", content="value = 42\n"),
        observation(),
        tool_response("run_python", code="from ok import value; print(value)"),
        observation(satisfied=True),
        tool_response(
            "submit_result",
            summary="ok.py printed 42 with exit code 0",
            artifacts=["ok.py"],
        ),
        # Observer 对当前 submit_result 过度谨慎时，代码级证据门仍应正确完成任务。
        observation(satisfied=False),
        LLMResponse(text="created ok.py and verified that it printed 42"),
    ])
    result = Agent(settings=settings, llm=llm, _evaluation_gate_override=True).run(
        "write and verify",
        workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert result.iterations == 3
    assert result.artifacts == ["ok.py"]


def test_submission_step_requires_submit_result_tool(settings, tmp_path):
    llm = ScriptedClient(queue=[
        plan_response("verify it", "record it with submit_result"),
        tool_response("run_python", code="from pathlib import Path; "
                      "Path('printed.txt').write_text('42'); print(42)"),
        observation(satisfied=True),
        # 即使观察模型误判为满足，也不能用额外执行冒充 submit_result。
        tool_response("run_python", code="print('still 42')"),
        observation(satisfied=True, verdict="finish"),
        tool_response(
            "submit_result",
            summary="printed 42 with exit code 0",
            artifacts=[],
        ),
        observation(satisfied=False),
        LLMResponse(text="verified and submitted"),
    ])
    result = Agent(settings=settings, llm=llm, _evaluation_gate_override=True).run(
        "verify and submit",
        workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert result.iterations == 3


def test_one_verified_tool_can_cover_the_adjacent_verification_step(settings, tmp_path):
    plan = LLMResponse(text=json.dumps({
        "assumptions": [],
        "steps": [
            {"description": "create and run it", "expected_tool": "run_python"},
            {"description": "verify its output", "expected_tool": "run_python"},
            {"description": "record it with submit_result", "expected_tool": "submit_result"},
        ],
    }))
    llm = ScriptedClient(queue=[
        plan,
        tool_response("run_python", code="from pathlib import Path; "
                      "Path('printed.txt').write_text('42'); print(42)"),
        observation(satisfied=True),
        tool_response(
            "submit_result",
            summary="printed 42 with exit code 0",
            artifacts=[],
        ),
        observation(satisfied=False),
        LLMResponse(text="verified and submitted"),
    ])
    result = Agent(settings=settings, llm=llm, _evaluation_gate_override=True).run(
        "run, verify, and submit",
        workspace=tmp_path / "ws",
        task_checks=trusted_pytest_check(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert result.iterations == 2


def test_invalid_observer_aborts_after_one_repair_attempt(settings, tmp_path):
    llm = ScriptedClient(
        queue=[
            plan_response("write a file"),
            tool_response("list_dir", path="."),
            LLMResponse(text="it probably worked"),
            LLMResponse(text='{"summary": "missing fields"}'),
        ]
    )
    result = Agent(settings=settings, llm=llm).run("write a file", workspace=tmp_path / "ws")
    assert result.status is RunStatus.ABORTED
    assert result.completion_status == "unverified"
    assert "StructuredOutputError" in (result.error or "")
    assert not (tmp_path / "ws" / "ok.py").exists()


def test_planning_cost_is_checked_before_starting_actor(settings, tmp_path):
    settings.usd_budget = 0.01
    plan = plan_response("write a file")
    plan.usage = Usage(requests=1, usd=0.02)
    llm = ScriptedClient(queue=[plan])
    result = Agent(settings=settings, llm=llm).run(
        "write a file", workspace=tmp_path / "ws"
    )
    assert result.status is RunStatus.ABORTED
    assert result.iterations == 0
    assert len(llm.calls) == 1
