"""Paired offline traces. Success comes from the fixture, never from the progress score."""

import pytest

from agent.context.act import build_act_segments
from agent.graph.nodes.recovery import record_terminal_round, terminal_reason
from agent.graph.replan_policy import evaluate
from agent.graph.state import initial_state
from agent.graph.verification_progress import progress_from_tools
from agent.graph.verification_types import ProgressSignal
from agent.types import ToolResult


def runtime(kind="execute"):
    return initial_state(
        "trace",
        "repair target.py",
        trusted_run={"progress_version": 2, "contract": {"delivery_kind": kind}},
    )


def read(path, body, tool="read_file"):
    return ToolResult(
        call_id="read",
        tool=tool,
        ok=True,
        content=body,
        metadata={"source_path": path, "execution_attempted": True},
    )


def test_cross_tool_and_overlapping_reads():
    state = runtime()

    def consume(result):
        state.update(progress_from_tools(state, [result]))
        return state["progress"].exploration

    assert consume(read("target.py", "1| x = 0\n2| return x")) == "new"
    assert consume(read("target.py", "target.py:2: return x", "grep")) == "repeat"
    assert consume(read("target.py", "2| return x\n3| assert x")) == "new"
    assert consume(read("unrelated.py", "1| x = 1")) == "unrelated"
    assert consume(read("target.py", "2| return x")) == "repeat"
    assert len(state["exploration_facts"]) == 2


def edit_round(state, before, after, *, ok=True):
    state["iterations"] += 1
    edit = ToolResult(
        call_id="edit", tool="edit_file", ok=ok,
        metadata={"execution_attempted": True, "mutating": True,
                  "workspace_before": before, "workspace_digest": after},
    )
    state["last_results"] = [edit]
    state.update(progress_from_tools(state, [edit]))
    state["workspace_digest"] = after
    state["digest_history"].append(after)


def test_one_verification_opportunity_without_resetting_stagnation(settings):
    state = runtime()
    state["trusted_run"]["progress_version"] = 3
    state.update(no_progress_streak=3, exploration_used=2, digest_history=["A"])
    edit_round(state, "A", "B")
    state.update(record_terminal_round(state, no_progress_rounds=settings.no_progress_rounds))
    assert not terminal_reason(state, settings)
    assert state["no_progress_streak"] == 3 and state["exploration_used"] == 2
    assert not evaluate(state) and not record_terminal_round(state)
    assert any("run_tests" in m.content and "submit_result" in m.content
               for m in build_act_segments(state, None, settings)["task"])
    assert terminal_reason(state, settings.model_copy(update={"max_iterations": 1}))
    edit_round(state, "B", "C")
    state.update(record_terminal_round(state, no_progress_rounds=settings.no_progress_rounds))
    assert terminal_reason(state, settings).startswith("condition A")


@pytest.mark.parametrize("version,after,ok", [(2, "C", True), (3, "A", True),
                                              (3, "B", True), (3, "C", False)])
def test_no_grace_for_legacy_noop_rollback_or_failed_write(settings, version, after, ok):
    state = runtime()
    state["trusted_run"]["progress_version"] = version
    state.update(no_progress_streak=3, exploration_used=2, digest_history=["A", "B"])
    edit_round(state, "B", after, ok=ok)
    state.update(record_terminal_round(state, no_progress_rounds=settings.no_progress_rounds))
    assert terminal_reason(state, settings).startswith("condition A")


def test_only_effective_progress_renews_verification_grace():
    state = runtime()
    state["trusted_run"]["progress_version"] = 3
    state.update(iterations=5, verification_grace_round=4, no_progress_streak=3,
                 exploration_used=2, progress=ProgressSignal(first_self_test_pass=True))
    state.update(record_terminal_round(state, no_progress_rounds=4))
    assert state["no_progress_streak"] == state["verification_grace_round"] == 0
    assert state["exploration_used"] == 0
    state.update(iterations=6, no_progress_streak=3, exploration_used=2,
                 verification_grace_round=5, progress=ProgressSignal(first_self_test_pass=True))
    state.update(record_terminal_round(state, no_progress_rounds=4))
    assert state["no_progress_streak"] == 4 and state["verification_grace_round"] == 5


def test_held_r4_and_cycle_are_independent():
    state = runtime()
    state.update(iterations=3, no_progress_streak=2, progress=ProgressSignal(exploration="new"))
    state.update(record_terminal_round(state))
    assert state["no_progress_streak"] == 2 and not evaluate(state)
    assert not record_terminal_round(state)
    state.update(
        iterations=4,
        progress=ProgressSignal(
            read_only_progress=True, exploration="new", oscillating_changes=True
        ),
        digest_history=["A", "B", "A"],
    )
    state.update(record_terminal_round(state))
    assert state["oscillation_streak"] == 1 and evaluate(state).rule == "R6"
    state.update(iterations=5, progress=ProgressSignal(newly_passing_tests=1))
    state.update(record_terminal_round(state))
    assert state["no_progress_streak"] == state["exploration_used"] == 0


def test_read_only_credits_unique_source_without_coding_buffer():
    state = runtime("read_only")
    for i in range(1, 9):
        state["iterations"] = i
        state.update(progress_from_tools(state, [read("target.py", f"{i}| return x")]))
        state.update(record_terminal_round(state))
        assert not state["no_progress_streak"]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("original", (0, 1)), ("bc", (0, 1)), (0, (2, 3)), (1, (1, 3)), (2, (0, 3))],
)
def test_paired_progress_modes(settings, mode, expected):
    # N=related new read, W=net edit, S=fresh self test, X=no improvement.
    # The three productive scripts have an independent passing test on the next turn.
    normal = ["NNW", "NNWW", "NNWWW"]
    loops = ["X" * 8, "W" * 8, "WS" * 5]

    def stopped(trace):
        state = runtime()
        if isinstance(mode, str):
            state["trusted_run"].pop("progress_version")
        for i, event in enumerate(trace, 1):
            state.update(
                iterations=i,
                progress=ProgressSignal(
                    read_only_progress=event == "N",
                    workspace_progress=event == "W",
                    first_self_test_pass=event == "S",
                    exploration="new" if event in "NW" else "none",
                ),
            )
            state.update(
                record_terminal_round(state, exploration_limit=mode if isinstance(mode, int) else 0)
            )
            if terminal_reason(state, settings, check_iterations=False):
                return True
        return False

    assert (sum(map(stopped, normal)), sum(map(stopped, loops))) == expected
