"""P1-5 候选重交、内容绑定、接受前复核及真实跨进程锁验收。"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.config import Settings
from agent.graph import check_runner, verification
from agent.graph.nodes import Deps, Nodes
from agent.graph.nodes.approval import approval, submission_batch_error
from agent.graph.nodes.completion import CompletionNodes
from agent.graph.nodes.summarise import SummariseNode
from agent.graph.routing import GraphRoutes
from agent.graph.state import AgentState, initial_state
from agent.graph.verification import (
    CheckSpec,
    CompletionGate,
    collect_submission_candidate,
    exclusive_workspace,
)
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.memory.runtime import MemoryRuntimeResult
from agent.observability.events import EventBus, EventType
from agent.tools import registry, shell
from agent.tools.registry import ToolContext
from agent.types import ExecutionResult, Plan, RunStatus, Step, StepStatus, ToolCall, Usage
from agent.workspace.watcher import WorkspaceWatcher


def prepare(ctx: ToolContext) -> tuple[CompletionGate, AgentState]:
    ctx.workspace.write("answer.py", "VALUE = 42\n")
    ctx.scratch["workspace_watcher"] = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "submission.workspace.jsonl",
    )
    check = CheckSpec(
        check_id="required_value",
        name="Value check",
        source="task_meta",
        tool="run_command",
        command_template=[sys.executable, "-c", "from answer import VALUE; assert VALUE == 42"],
    )
    state = initial_state("submission", "deliver")
    state["plan"] = Plan(
        goal="deliver",
        steps=[
            Step(
                description="submit_result", expected_tool="submit_result", status=StepStatus.DONE
            ),
        ],
    )
    return CompletionGate(ctx, [check]), state


def submit(ctx: ToolContext, state: AgentState) -> AgentState:
    step = state["plan"].steps[-1]
    step.status = StepStatus.ACTIVE
    result = registry.invoke(
        ToolCall(
            name="submit_result",
            arguments={
                "summary": "verified answer",
                "artifacts": ["answer.py"],
            },
        ),
        ctx,
    )
    assert result.ok, result.error
    state.update(collect_submission_candidate(ctx, state))
    step.status = StepStatus.DONE  # 模拟既有 Observer 的暂定步骤推进，最终由 Gate 决定。
    state["last_results"] = [result]
    return state


def test_tool_records_candidate_without_accepting_or_finishing(ctx: ToolContext) -> None:
    _, state = prepare(ctx)
    result = registry.invoke(
        ToolCall(
            name="submit_result",
            arguments={
                "summary": "candidate",
                "artifacts": ["answer.py"],
            },
        ),
        ctx,
    )
    assert result.ok
    candidate = ctx.scratch["submitted"]
    assert len(candidate["snapshot_digest"]) == 64
    assert candidate["snapshot_version"] == 0
    assert not ctx.scratch.get("submission_accepted")
    assert state["submission"] is None
    state.update(collect_submission_candidate(ctx, state))
    assert state["submission"]["artifacts"] == ["answer.py"]
    assert "submitted" not in ctx.scratch
    assert not state["finished"]


def test_summarise_uses_checkpointed_accepted_submission_after_scratch_is_lost(
    ctx: ToolContext,
) -> None:
    state = initial_state("run_test", "deliver")
    state["status"] = RunStatus.SUCCEEDED
    state["iterations"] = ctx.settings.max_iterations
    state["submission_accepted"] = True
    state["submission"] = {"summary": "accepted from checkpoint", "artifacts": []}
    ctx.scratch.clear()
    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient([]), registry=registry,
        ctx=ctx, bus=EventBus(ctx.run_id),
    )

    result = SummariseNode(deps)(state)
    assert result["summary"] == "accepted from checkpoint"


def test_completion_node_captures_memory_after_decision_under_workspace_lock(
    ctx: ToolContext,
) -> None:
    gate, state = prepare(ctx)
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    state["memory_event_ids"] = ["old"]
    state["usage"] = Usage(input_tokens=2)
    seen: list[list[str]] = []

    class Runtime:
        def process(self, watermark: list[str]) -> MemoryRuntimeResult:
            assert ctx.scratch.get("workspace_lease") is not None
            assert bus.history()[-1].type is EventType.COMPLETION_DECIDED
            seen.append(watermark)
            return MemoryRuntimeResult(
                processed_event_ids=("old", "new"), status="ok",
                usage=Usage(input_tokens=3),
            )

    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient([]), registry=registry,
        ctx=ctx, bus=bus,
    )
    node = CompletionNodes(
        deps, gate, memory_runtime=Runtime(), gate_enabled=True, replan_enabled=True,
    )

    updates = node.finalize(state)

    assert seen == [["old"]]
    assert updates["memory_event_ids"] == ["old", "new"]
    assert updates["usage"].input_tokens == 5
    assert [event.type for event in bus.history()[-2:]] == [
        EventType.COMPLETION_DECIDED, EventType.MEMORY_CAPTURE_RECORDED,
    ]


def test_memory_capture_failure_preserves_completion_and_watermark(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    state["memory_event_ids"] = ["old"]

    class Runtime:
        def process(self, watermark: list[str]) -> MemoryRuntimeResult:
            raise RuntimeError("capture failed")

    deps = Deps(
        settings=ctx.settings, llm=ScriptedClient([]), registry=registry,
        ctx=ctx, bus=bus,
    )
    node = CompletionNodes(
        deps, gate, memory_runtime=Runtime(), gate_enabled=True, replan_enabled=True,
    )

    updates = node.finalize(state)

    assert updates["status"] is RunStatus.FAILED
    assert not updates["completion"].allowed
    assert "memory_event_ids" not in updates
    assert state["memory_event_ids"] == ["old"]
    assert bus.history()[-1].type is EventType.WARNING


def test_rejected_candidate_is_cleared_and_second_submission_is_accepted(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    ctx.workspace.write("answer.py", "VALUE = 0\n")
    state = submit(ctx, state)
    deps = Deps(settings=ctx.settings, llm=ScriptedClient([]), registry=registry,
                ctx=ctx, bus=EventBus(ctx.run_id))
    node = CompletionNodes(deps, gate, memory_runtime=None, gate_enabled=True, replan_enabled=True)
    first = node.completion(state)
    assert not first["completion"].allowed
    assert first["submission"] is None
    assert first["plan"].steps[-1].status is StepStatus.PENDING
    assert not ctx.scratch.get("submission_accepted")
    assert "submitted" not in ctx.scratch
    current = AgentState(**{**state, **first})
    ctx.workspace.write("answer.py", "VALUE = 42\n")
    second = gate.evaluate(submit(ctx, current), execute=True)
    assert second["status"] is RunStatus.SUCCEEDED
    assert second["submission_accepted"]
    assert second["submission"]["snapshot_digest"] == second["workspace_digest"]
    assert ctx.scratch["submission_accepted"] is True


def test_accepted_result_rejects_further_submission_without_overwriting(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    accepted = gate.evaluate(submit(ctx, state), execute=True)
    assert accepted["submission_accepted"]
    before = dict(ctx.scratch["submitted"])
    duplicate = registry.invoke(
        ToolCall(name="submit_result", arguments={"summary": "changed"}), ctx
    )
    assert not duplicate.ok
    assert "already been accepted" in duplicate.error
    assert ctx.scratch["submitted"] == before


def test_modification_after_submission_is_rejected_even_with_restored_mtime(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, state = prepare(ctx)
    state = submit(ctx, state)
    path = ctx.workspace.resolve("answer.py")
    before = path.stat()
    path.write_text("VALUE = 41\n", encoding="utf-8")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    def unexpected_check(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a different workspace must not replace the submitted snapshot")

    monkeypatch.setattr(verification, "run_check", unexpected_check)
    result = gate.evaluate(state, execute=True, final=True)
    assert result["status"] is RunStatus.FAILED
    assert "snapshot differs" in result["error"]
    assert result["submission"] is None
    assert not ctx.scratch.get("submission_accepted")


def test_acceptance_rechecks_digest_after_successful_checks(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, state = prepare(ctx)
    original = gate._evaluate_checks

    def change_before_accept(current: AgentState, *, execute: bool = False) -> AgentState:
        output = original(current, execute=execute)
        ctx.workspace.write("answer.py", "VALUE = 99\n")
        return output

    monkeypatch.setattr(gate, "_evaluate_checks", change_before_accept)
    result = gate.evaluate(submit(ctx, state), execute=True, final=True)
    assert result["evidence"][-1].status == "passed"
    assert not result["completion"].allowed
    assert "snapshot differs" in result["error"]
    assert not result["submission_accepted"]


def test_changed_workspace_is_revalidated_before_acceptance(ctx: ToolContext) -> None:
    _, state = prepare(ctx)
    check = CheckSpec(
        check_id="required_value",
        name="Value check",
        source="task_meta",
        tool="run_command",
        command_template=[
            sys.executable,
            "-c",
            "from pathlib import Path\n"
            "from answer import VALUE\n"
            "if VALUE == 42:\n"
            "    Path('answer.py').write_text('VALUE = 43\\n')\n"
            "assert VALUE in (42, 43)\n",
        ],
    )
    gate = CompletionGate(ctx, [check])
    state = submit(ctx, state)

    first = gate.evaluate(state, execute=True)
    assert first["submission_revalidation_pending"]
    assert first["completion"] is None
    assert first["submission"]["requested_snapshot_version"] == 0
    assert first["submission"]["snapshot_version"] == 1
    assert first["submission"]["snapshot_digest"] == first["workspace_digest"]
    assert not ctx.scratch.get("submission_accepted")

    current = AgentState(**{**state, **first})
    assert GraphRoutes(ctx.settings, gate).after_completion(current) == "completion"
    restarted = WorkspaceWatcher(
        ctx.workspace.root,
        record_path=ctx.settings.trace_dir / "resumed.workspace.jsonl",
    )
    assert not restarted.restore_checkpoint(first["workspace_version"], first["workspace_digest"])
    ctx.scratch.clear()
    ctx.scratch["workspace_watcher"] = restarted
    gate = CompletionGate(ctx, [check])
    second = gate.evaluate(current, execute=True)
    assert second["submission_revalidation_pending"] is False
    assert second["submission_accepted"]
    assert second["status"] is RunStatus.SUCCEEDED
    assert second["submission"]["snapshot_version"] == 1
    assert second["completion"].evidence_ids == [second["evidence"][-1].id]
    assert len(second["evidence"]) == 2


def test_completion_revalidation_uses_checkpoint_without_an_act_turn(
    ctx: ToolContext,
    tmp_path: Path,
) -> None:
    _, state = prepare(ctx)
    bus = EventBus(ctx.run_id)
    ctx.events = bus
    check = CheckSpec(
        check_id="required_value",
        name="Value check",
        source="task_meta",
        tool="run_command",
        command_template=[
            sys.executable,
            "-c",
            "from pathlib import Path\n"
            "from answer import VALUE\n"
            "if VALUE == 42:\n"
            "    Path('answer.py').write_text('VALUE = 43\\n')\n"
            "assert VALUE in (42, 43)\n",
        ],
    )
    gate = CompletionGate(ctx, [check])
    state = submit(ctx, state)
    captures = 0

    class Runtime:
        def process(self, watermark: list[str]) -> MemoryRuntimeResult:
            nonlocal captures
            captures += 1
            return MemoryRuntimeResult(processed_event_ids=tuple(watermark), status="skipped")

    deps = Deps(
        settings=ctx.settings,
        llm=ScriptedClient([]),
        registry=registry,
        ctx=ctx,
        bus=bus,
    )
    completion = CompletionNodes(
        deps, gate, memory_runtime=Runtime(), gate_enabled=True, replan_enabled=True,
    )
    routes = GraphRoutes(ctx.settings, gate)
    graph = StateGraph(AgentState)
    graph.add_node("completion", completion.completion)
    graph.set_entry_point("completion")
    graph.add_conditional_edges(
        "completion",
        routes.after_completion,
        {
            "completion": "completion",
            "summarise": END,
            "act": END,
            "halt": END,
            "recovery_judge": END,
        },
    )
    connection = sqlite3.connect(tmp_path / "revalidation.sqlite", check_same_thread=False)
    try:
        compiled = graph.compile(checkpointer=SqliteSaver(connection))
        config = {"configurable": {"thread_id": "revalidation"}}
        result = compiled.invoke(state, config)
        history = list(compiled.get_state_history(config))
    finally:
        connection.close()
    assert result["submission_accepted"]
    assert result["finished"]
    assert len(result["evidence"]) == 2
    assert captures == 1
    assert any(snapshot.values.get("submission_revalidation_pending") for snapshot in history)
    completion_events = [
        event for event in bus.history() if event.type is EventType.COMPLETION_DECIDED
    ]
    assert len(completion_events) == 1


def test_repeated_workspace_change_stops_without_returning_to_act(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, state = prepare(ctx)
    original = gate._evaluate_checks
    rounds = 0

    def change_after_checks(current: AgentState, *, execute: bool = False) -> AgentState:
        nonlocal rounds
        output = original(current, execute=execute)
        rounds += 1
        ctx.workspace.write("answer.py", f"VALUE = {42 + rounds}\n")
        return output

    monkeypatch.setattr(gate, "_evaluate_checks", change_after_checks)
    state = submit(ctx, state)
    first = gate.evaluate(state, execute=True)
    assert first["submission_revalidation_pending"]
    current = AgentState(**{**state, **first})
    second = gate.evaluate(current, execute=True)
    assert rounds == 2
    assert not second["completion"].allowed
    assert not second["submission_accepted"]
    assert second["program_stop_reason"]
    assert GraphRoutes(ctx.settings, gate).after_completion(
        AgentState(**{**current, **second})
    ) == "halt"


def test_change_before_checks_stops_without_revalidation(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    state = submit(ctx, state)
    ctx.workspace.write("answer.py", "VALUE = 43\n")
    result = gate.evaluate(state, execute=True)
    assert not result["completion"].allowed
    assert not result["submission_revalidation_pending"]
    assert result["program_stop_reason"]
    assert GraphRoutes(ctx.settings, gate).after_completion(
        AgentState(**{**state, **result})
    ) == "halt"


def test_evidence_must_match_candidate_digest(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, state = prepare(ctx)
    original = verification.run_check

    def wrong_digest(*args: object, **kwargs: object) -> verification.VerificationResult:
        result = original(*args, **kwargs)
        result.files_digest = "0" * 64
        return result

    monkeypatch.setattr(verification, "run_check", wrong_digest)
    result = gate.evaluate(submit(ctx, state), execute=True, final=True)
    assert result["evidence"][-1].status == "passed"
    assert not result["completion"].allowed
    assert result["completion"].missing_checks == ["required_value"]


def test_unchanged_candidate_reuses_matching_trusted_evidence(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate, state = prepare(ctx)
    first = gate.evaluate(state, execute=True)
    assert first["evidence"][-1].status == "passed"
    assert not first["completion"].allowed  # 计划要求真实 submit_result。
    current = AgentState(**{**state, **first})

    def unexpected_check(*_args: object, **_kwargs: object) -> None:
        pytest.fail("fresh evidence for the identical candidate should be reused")

    monkeypatch.setattr(verification, "run_check", unexpected_check)
    result = gate.evaluate(submit(ctx, current), execute=True)
    assert result["submission_accepted"]
    assert result["completion"].status == "verified"


def test_failed_tool_batch_cannot_accept_a_candidate(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    state = submit(ctx, state)
    state["last_results"].append(registry.invoke(ToolCall(name="missing_tool"), ctx))
    result = gate.evaluate(state, execute=True)
    assert not result["completion"].allowed
    assert not result["submission_accepted"]
    assert result["submission"] is None


def test_submission_retry_is_not_blocked_by_old_cumulative_call_guard(ctx: ToolContext) -> None:
    gate, state = prepare(ctx)
    state["plan"].steps.append(Step(description="unfinished", status=StepStatus.PENDING))
    nodes = Nodes(
        Deps(
            settings=ctx.settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=EventBus(ctx.run_id),
            tool_names=["submit_result"],
        )
    )
    for index in range(3):
        state["messages"] = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"candidate-{index}",
                        "name": "submit_result",
                        "args": {"summary": "candidate", "artifacts": ["answer.py"]},
                    }
                ],
            )
        ]
        output = nodes.tools(state)
        assert output["last_results"][0].ok
        state.update(output)
        state.update(nodes.collect_results(state))
        state.update(gate.evaluate(state))
        assert state["submission"] is None
    assert not ctx.scratch.get("submission_accepted")


@pytest.mark.parametrize(
    ("later_tool", "later_args"),
    [
        ("write_file", {"path": "answer.py", "content": "VALUE = 41\n"}),
        ("read_file", {"path": "answer.py"}),
        ("run_command", {"command": 'python -c "print(1)"'}),
    ],
)
def test_submit_then_tool_in_same_batch_is_rejected_before_execution(
    ctx: ToolContext,
    later_tool: str,
    later_args: dict[str, str],
) -> None:
    _, state = prepare(ctx)
    deps = Deps(
        settings=ctx.settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["submit_result", later_tool],
    )
    nodes = Nodes(deps)
    state["messages"] = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "submit",
                    "name": "submit_result",
                    "args": {"summary": "done", "artifacts": ["answer.py"]},
                },
                {
                    "id": "after",
                    "name": later_tool,
                    "args": later_args,
                },
            ],
        )
    ]
    before = ctx.workspace.resolve("answer.py").read_text(encoding="utf-8")
    approval_result = approval(state, deps)
    assert set(approval_result["approval_refusals"]) == {"submit", "after"}
    output = nodes.tools(state)

    assert [result.call_id for result in output["last_results"]] == [
        "submit",
        "after",
    ]
    assert all(not result.ok for result in output["last_results"])
    assert all(
        result.failure is not None
        and result.failure.error_type == "invalid_tool_batch"
        and not result.failure.execution_attempted
        for result in output["last_results"]
    )
    assert [message.tool_call_id for message in output["messages"]] == [
        "submit",
        "after",
    ]
    assert ctx.workspace.resolve("answer.py").read_text(encoding="utf-8") == before
    assert "submitted" not in ctx.scratch


def test_submission_batch_rejects_duplicate_and_preserves_prior_file(
    ctx: ToolContext,
) -> None:
    _, state = prepare(ctx)
    deps = Deps(
        settings=ctx.settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["write_file", "submit_result", "read_file"],
    )
    nodes = Nodes(deps)
    state["messages"] = [AIMessage(content="", tool_calls=[
        {"id": "write", "name": "write_file",
         "args": {"path": "answer.py", "content": "VALUE = 41\n"}},
        {"id": "submit", "name": "submit_result",
         "args": {"summary": "done", "artifacts": ["answer.py"]}},
        {"id": "read", "name": "read_file", "args": {"path": "answer.py"}},
    ])]
    output = nodes.tools(state)
    assert [result.call_id for result in output["last_results"]] == [
        "write", "submit", "read",
    ]
    assert all(not result.ok for result in output["last_results"])
    assert ctx.workspace.read("answer.py") == "VALUE = 42\n"
    assert "submitted" not in ctx.scratch
    assert submission_batch_error(state["messages"][0].tool_calls[:-1]) is None

    duplicate = AIMessage(content="", tool_calls=[
        {"id": "first", "name": "submit_result", "args": {}},
        {"id": "second", "name": "submit_result", "args": {}},
    ])
    assert "only once" in submission_batch_error(duplicate.tool_calls)


@pytest.mark.parametrize("pending_source", ["state", "scratch"])
@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("read_file", {"path": "answer.py"}),
        ("write_file", {"path": "answer.py", "content": "VALUE = 41\n"}),
        ("run_command", {"command": 'python -c "print(1)"'}),
    ],
)
def test_submitted_result_blocks_later_tool_calls(
    ctx: ToolContext,
    pending_source: str,
    tool_name: str,
    tool_args: dict[str, str],
) -> None:
    _, state = prepare(ctx)
    state = submit(ctx, state)
    candidate = state["submission"]
    if pending_source == "scratch":
        state["submission"] = None
        ctx.scratch["submitted"] = candidate
    deps = Deps(
        settings=ctx.settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=[tool_name],
    )
    nodes = Nodes(deps)
    state["messages"] = [AIMessage(content="", tool_calls=[
        {"id": "late", "name": tool_name, "args": tool_args},
    ])]
    before = ctx.workspace.read("answer.py")
    assert "late" in approval(state, deps)["approval_refusals"]
    output = nodes.tools(state)
    assert [result.call_id for result in output["last_results"]] == ["late"]
    assert output["last_results"][0].failure.error_type == "submission_closed"
    assert not output["last_results"][0].failure.execution_attempted
    assert ctx.workspace.read("answer.py") == before
    assert (state["submission"] or ctx.scratch.get("submitted")) == candidate


def test_pending_submission_rejects_new_submit_call(ctx: ToolContext) -> None:
    _, state = prepare(ctx)
    state = submit(ctx, state)
    deps = Deps(
        settings=ctx.settings,
        llm=ScriptedClient.demo(),
        registry=registry,
        ctx=ctx,
        bus=EventBus(ctx.run_id),
        tool_names=["submit_result"],
    )
    nodes = Nodes(deps)
    state["messages"] = [AIMessage(content="", tool_calls=[
        {"id": "new-submit", "name": "submit_result",
         "args": {"summary": "different", "artifacts": ["answer.py"]}},
    ])]
    output = nodes.tools(state)
    assert not output["last_results"][0].ok
    assert output["last_results"][0].failure.error_type == "submission_closed"
    assert state["submission"]["summary"] == "verified answer"


def test_lock_is_reentrant_and_does_not_change_workspace(ctx: ToolContext) -> None:
    _, _state = prepare(ctx)
    watcher = ctx.scratch["workspace_watcher"]
    with exclusive_workspace(ctx), exclusive_workspace(ctx):
        assert ctx.scratch["workspace_lease"]
        assert watcher.scan(full=True).workspace_version == 0
    assert "workspace_lease" not in ctx.scratch


def test_real_cross_process_lock_blocks_writes_until_release(ctx: ToolContext) -> None:
    worker = """
import sys
from pathlib import Path
from agent.config import Settings
from agent.errors import ToolError
from agent.graph.verification import exclusive_workspace
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
ctx = ToolContext(Workspace(sys.argv[1]), Settings(_env_file=None, step_timeout=0))
try:
    with exclusive_workspace(ctx):
        (ctx.workspace.root / 'worker.txt').write_text('written')
except ToolError:
    print('blocked')
else:
    print('acquired')
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))

    def run_worker() -> str:
        return subprocess.run(
            [sys.executable, "-c", worker, str(ctx.workspace.root)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()

    with exclusive_workspace(ctx):
        assert run_worker() == "blocked"
        assert not ctx.workspace.resolve("worker.txt").exists()
    assert run_worker() == "acquired"
    assert ctx.workspace.read("worker.txt") == "written"


@pytest.mark.parametrize("premature", [False, True], ids=["control", "early-retry"])
def test_tool001_four_turn_reproduction_succeeds_with_trusted_input(
    settings: Settings,
    tmp_path: Path,
    premature: bool,
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "test_required.py").write_text(
        "def test_delivery():\n    from ok import value\n    assert value == 42\n",
        encoding="utf-8",
    )

    def call(name: str, **arguments: object) -> LLMResponse:
        return LLMResponse(tool_calls=[ToolCall(name=name, arguments=arguments)])

    def observation(satisfied: bool) -> LLMResponse:
            return LLMResponse(
                text=json.dumps(
                    {
                        "summary": "checked",
                        "step_satisfied": satisfied,
                        "verdict": "continue",
                    }
                )
            )

    script = [
        LLMResponse(
            text=json.dumps(
                {
                    "steps": [
                        {"description": "write ok.py", "expected_tool": "write_file"},
                        {"description": "verify ok.py", "expected_tool": "run_python"},
                        {
                            "description": "submit the verified result",
                            "expected_tool": "submit_result",
                        },
                    ]
                }
            )
        )
    ]
    if premature:
        script += [call("submit_result", summary="premature", artifacts=[]), observation(False)]
    script += [
        call("write_file", path="ok.py", content="value = 42\n"),
        observation(True),
        call("run_python", code="from ok import value; assert value == 42"),
        observation(True),
        call("submit_result", summary="verified ok.py", artifacts=["ok.py"]),
        observation(True),
        LLMResponse(text="verified ok.py"),
    ]
    bus = EventBus()
    result = Agent(
        settings=settings.model_copy(update={"max_iterations": 4, "max_replans": 0}),
        llm=ScriptedClient(queue=script), _evaluation_gate_override=True,
    ).run(
        "deliver ok.py", workspace=root, bus=bus,
        task_checks=[CheckSpec(
            check_id="required_unit_tests", name="Repository pytest", tool="run_tests",
            command_template=[sys.executable, "-m", "pytest", "-q"],
            source="task_meta",
        )],
    )
    assert result.status is RunStatus.SUCCEEDED
    assert result.completion_status == "verified"
    assert result.iterations == (4 if premature else 3)
    assert result.artifacts == ["ok.py"]
    phases = [
        event.data["phase"] for event in bus.history() if event.data.get("source") == "submission"
    ]
    assert phases == (["rejected", "accepted"] if premature else ["accepted"])


def test_candidate_uses_worktree_contents_instead_of_git_index(ctx: ToolContext) -> None:
    prepare(ctx)
    for command in (["init", "-q"], ["add", "answer.py"]):
        subprocess.run(
            ["git", "-C", str(ctx.workspace.root), *command], check=True, capture_output=True
        )
    ctx.workspace.write("answer.py", "VALUE = 99\n")
    result = registry.invoke(
        ToolCall(
            name="submit_result",
            arguments={
                "summary": "worktree",
                "artifacts": ["answer.py"],
            },
        ),
        ctx,
    )
    assert result.ok
    staged = subprocess.run(
        ["git", "-C", str(ctx.workspace.root), "show", ":answer.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert staged == "VALUE = 42\n"
    assert (
        ctx.scratch["submitted"]["snapshot_digest"]
        == ctx.scratch["workspace_watcher"].workspace_digest
    )


@pytest.mark.parametrize("exit_code", [0, 1])
def test_harness_retains_unicode_streams_without_changing_verdict(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int,
) -> None:
    # 故意让父环境采用 GBK，结构化执行器仍须固定父子进程 UTF-8。
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    captured: list[ExecutionResult] = []

    def capture(argv: list[str], current: ToolContext, timeout: float) -> ExecutionResult:
        result = shell._execute_result(argv, current, timeout)
        captured.append(result)
        return result

    monkeypatch.setattr(check_runner, "_execute_result", capture)
    check = CheckSpec(
        check_id="unicode_output",
        name="Unicode output",
        source="repo_config",
        tool="run_command",
        command_template=[
            sys.executable,
            "-c",
            "import sys; print('检查通过 🧪'); print('诊断信息 🚀', file=sys.stderr); "
            f"sys.exit({exit_code})",
        ],
    )
    result = verification.run_check(check, ctx, workspace_version=0, files_digest="a" * 64)
    assert captured[0].stdout == "检查通过 🧪\n"
    assert captured[0].stderr == "诊断信息 🚀\n"
    assert captured[0].exit_code == result.exit_code == exit_code
    assert result.status == ("passed" if exit_code == 0 else "failed")
    assert result.agent_initiated is False


def test_structured_executor_replaces_invalid_utf8_without_losing_output(ctx: ToolContext) -> None:
    result = shell._execute_result(
        [sys.executable, "-c", "import os; os.write(1, b'prefix\\xffsuffix')"], ctx, 20
    )
    assert result.stdout == "prefix\ufffdsuffix"
    assert result.stderr == ""
    assert result.exit_code == 0


@pytest.mark.parametrize("timed_out", [False, True])
def test_fake_missing_streams_are_empty_including_timeout(
    ctx: ToolContext,
    monkeypatch: pytest.MonkeyPatch,
    timed_out: bool,
) -> None:
    class FakeProcess:
        returncode = 0
        killed = False

        def __enter__(self) -> FakeProcess:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def communicate(self, timeout: float | None = None) -> tuple[None, None]:
            if timed_out and not self.killed:
                raise subprocess.TimeoutExpired("fake", timeout)
            return None, None

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

    process = FakeProcess()
    monkeypatch.setattr(shell.subprocess, "Popen", lambda *_args, **_kwargs: process)
    result = shell._execute_result(["fake"], ctx, 1)
    assert result.stdout == result.stderr == ""
    assert result.timed_out is timed_out
    assert result.exit_code == (-9 if timed_out else 0)
    assert process.killed is timed_out
