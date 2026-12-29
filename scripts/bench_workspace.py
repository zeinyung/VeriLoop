"""Offline PERF-001. Run python -m scripts.bench_workspace from the repository root.

Each case uses a fresh temporary tree. Output is JSON Lines on stdout only.
Use --graph S M to also measure fixed local tool and gate workloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from agent.workspace.watcher import WorkspaceWatcher

# Protected files, bytes per file, excluded files.
CASES = {
    "S": (5, 1638, 0),
    "M": (1000, 10486, 0),
    "B": (100, 1048576, 0),
    "X": (1000, 10486, 10000),
    "L": (10000, 10486, 0),
}


def seed(root, case):
    count, size, excluded = CASES[case]
    for folder, number, data in [(root, count, b"a" * size), (root / "build", excluded, b"x")]:
        for index in range(number):
            path = folder / f"pkg{index // 100}" / f"f{index:05}.bin"
            if index % 100 == 0:
                path.parent.mkdir(parents=True)
            path.write_bytes(data)


def distribution(values):
    return {
        "p50": statistics.median(values),
        "p90": sorted(values)[math.ceil(len(values) * 0.9) - 1],
        "sum": sum(values),
    }


class Meter(WorkspaceWatcher):
    """Time the complete scan including audit output, without changing its protocol."""

    def __init__(self, root, record_path):
        self.phase = "init"
        self.samples = []
        super().__init__(root, record_path=record_path)

    def scan(self, *, full=False):
        start = time.perf_counter()
        change = super().scan(full=full)
        elapsed = (time.perf_counter() - start) * 1000
        identity = (
            change.workspace_version,
            change.snapshot.workspace_digest,
            change.changed_paths,
            change.excluded_changes,
        )
        self.samples.append((self.phase, full, elapsed, change.cost, identity))
        return change


def report(samples, elapsed):
    times = Counter()
    identity = hashlib.sha256()
    totals = Counter()
    for phase, full, ms, cost, state in samples:
        times[phase] += ms
        totals["full" if full else "prefilter"] += 1
        totals.update(scanned=cost.files_scanned, files=cost.files_hashed, bytes=cost.bytes_hashed)
        identity.update(json.dumps([phase, full, state]).encode())
    wall = distribution([s[2] for s in samples])
    return dict(
        counts=totals,
        identity=identity.hexdigest(),
        wall_ms=wall,
        body_ms=distribution([s[3].elapsed_ms for s in samples]),
        total_ms=elapsed,
        share=wall["sum"] / elapsed,
        phase_ms=times,
        phase_counts=Counter(s[0] for s in samples),
    )


def scan_case(root, log):
    watcher = Meter(root, log)
    first = watcher.samples[0][2]
    for _ in range(3):
        watcher.scan(full=True)
    a, b = (root / "pkg0" / f"f{i:05}.bin" for i in range(2))
    original = a.read_bytes()
    extra = root / "extra"
    moved = root / "moved"
    start = time.perf_counter()
    for iteration in range(30):
        op = iteration % 15
        if op == 5:
            a.write_bytes(b"b" * len(original))
        elif op == 6:
            a.write_bytes(original)
            b.write_bytes(b"b" * len(original))
        elif op == 7:
            b.write_bytes(original)
        elif op == 8:
            extra.write_bytes(b"x")
        elif op == 9:
            extra.rename(moved)
        elif op == 10:
            moved.unlink()
        elif op == 11:
            a.touch()
        elif op == 12:
            a.write_bytes(original)
        elif op == 13:
            (root / "test.log").write_bytes(b"x" * (iteration + 1))
        elif op == 14:
            info = a.stat()
            a.write_bytes(b"c" * len(original))
            os.utime(a, ns=(info.st_atime_ns, info.st_mtime_ns))
        watcher.phase = "read" if op < 5 else "mutation"
        change = watcher.scan(full=True)
        assert bool(change.changed_paths) == (5 <= op <= 10 or op == 14)
    elapsed = (time.perf_counter() - start) * 1000
    samples = watcher.samples[4:]
    return dict(
        first_ms=first,
        read_ms=distribution([s[2] for s in samples if s[0] == "read"]),
        **report(samples, elapsed),
    )


def graph_case(root, log, scans):
    """Exercise actual nodes with deterministic tool batches, without model or network I/O."""
    from agent.config import Settings
    from agent.graph.nodes import Deps, Nodes
    from agent.graph.nodes.approval import approval
    from agent.graph.nodes.context_prepare import ContextPrepareNode
    from agent.graph.state import initial_state
    from agent.graph.verification import CheckSpec, CompletionGate
    from agent.llm.base import LLMResponse
    from agent.llm.scripted import ScriptedClient
    from agent.observability.events import EventBus
    from agent.tools import registry
    from agent.tools.registry import ToolContext
    from agent.tools.sandbox import Workspace
    from agent.types import ToolCall

    settings = Settings(
        _env_file=None,
        sandbox="local",
        trace_dir=log.parent,
        max_iterations=20,
        context_compaction=False,
        embedding_provider="hashing",
    )
    ctx = ToolContext(Workspace(root), settings, run_id="bench")
    check = CheckSpec(
        check_id="value",
        name="value",
        source="task_meta",
        tool="run_command",
        command_template=[
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; assert Path('answer').read_text() == '42'",
        ],
    )
    client = ScriptedClient()
    deps = Deps(
        settings,
        client,
        registry,
        ctx,
        EventBus(),
        tool_names=["read_file", "write_file", "submit_result"],
    )
    nodes = Nodes(deps)
    prepare = ContextPrepareNode(deps)
    state = initial_state(
        "bench",
        "Create answer",
        trusted_run={
            "requested_strategy": "react",
            "contract": {"delivery_kind": "execute"},
            "checks": [check.model_dump(mode="json")],
        },
    )
    rounds, multi = (8, 3) if scans == 54 else (14, 7)
    start = time.perf_counter()
    watcher = Meter(root, log)
    ctx.scratch["workspace_watcher"] = watcher
    gate = CompletionGate(ctx, [check])
    for i in range(rounds):
        last = i == rounds - 1
        calls = [
            ToolCall(
                id=f"r{i}",
                name="read_file",
                arguments={
                    "path": "missing" if i == 0 else f"pkg0/f{i % 5:05}.bin",
                    "end_line": i + 1,
                },
            )
        ]
        if 1 <= i <= multi:
            calls.append(
                ToolCall(
                    id=f"w{i}",
                    name="write_file",
                    arguments={
                        "path": "answer",
                        "content": "42" if i == multi else str(i),
                    },
                )
            )
        if last:
            calls = [
                ToolCall(
                    id="submit",
                    name="submit_result",
                    arguments={"summary": "answer", "artifacts": ["answer"]},
                )
            ]
        client.queue.append(LLMResponse(tool_calls=calls))
        watcher.phase = "context"
        state.update(prepare(state))
        state.update(nodes.act(state))
        state.update(approval(state, deps))
        watcher.phase = "submission" if last else "tool"
        state.update(nodes.tools(state))
        assert [r.ok for r in state["last_results"]] == [i != 0] * len(calls)
        watcher.phase = "gate"
        state.update(gate.evaluate(state, execute=last))
    elapsed = (time.perf_counter() - start) * 1000
    assert state["completion"].allowed and state["completion"].status == "verified"
    assert len(watcher.samples) == scans
    result = report(watcher.samples, elapsed)
    resumed = Meter(root, log)
    resumed.phase = "restore"
    start = time.perf_counter()
    changed = resumed.restore_checkpoint(watcher.workspace_version, watcher.workspace_digest)
    assert not changed and resumed.workspace_version == watcher.workspace_version
    result["restore"] = report(resumed.samples[1:], (time.perf_counter() - start) * 1000)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=CASES, nargs="*", default=list(CASES))
    parser.add_argument("--graph", choices=CASES, nargs="*", default=[])
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    for index in range(1, args.rounds + 1):
        for scans, cases in [(30, args.cases), (54, args.graph), (94, args.graph)]:
            for case in cases:
                with tempfile.TemporaryDirectory(prefix="perf001-") as tmp:
                    root = Path(tmp) / "ws"
                    seed(root, case)
                    log = Path(tmp) / "audit.jsonl"
                    result = scan_case(root, log) if scans == 30 else graph_case(root, log, scans)
                    print(
                        json.dumps(dict(case=case, round=index, scans=scans, **result)), flush=True
                    )


if __name__ == "__main__":
    main()
