"""Budgeted real-model coding comparisons and explicit long-view component probes."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from filelock import FileLock
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.config import Settings
from agent.context.archive import OutputArchive
from agent.graph.nodes.actor import ActorNode
from agent.graph.nodes.common import Deps
from agent.graph.nodes.context_prepare import ContextPrepareNode
from agent.graph.state import AgentState, initial_state
from agent.graph.verification_types import CheckSpec
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.pricing import PRICES
from agent.loop import Agent
from agent.observability.events import EventBus
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from agent.types import Plan, Step, ToolResult


class BudgetedClient(DeepSeekClient):
    """Reserve full configured window at peak rates before every billed attempt."""

    def __init__(self, settings: Settings, directory: Path, batch: str) -> None:
        super().__init__(settings)
        self.directory, self.batch = directory, batch

    def _guard(self, function, kwargs):
        self.directory.mkdir(parents=True, exist_ok=True)
        ledger = self.directory / "live-ledger.json"
        with FileLock(str(self.directory / "live-ledger.lock"), timeout=0):
            records = json.loads(ledger.read_text("utf-8")) if ledger.exists() else []
            model = kwargs.get("model") or self.settings.model
            inp, out, _ = PRICES[model]
            inp = max(inp, self.settings.input_price or 0)
            out = max(out, self.settings.output_price or 0)
            reserve = (
                self.settings.context_window * inp
                + (kwargs.get("max_tokens") or self.settings.max_tokens) * out
            ) / 1_000_000
            if (
                sum(r["charge"] for r in records) + reserve > 5
                or sum(r["charge"] for r in records if r["batch"] == self.batch) + reserve
                > {"B": 1, "C": 3, "D": 1}[self.batch]
            ):
                raise RuntimeError("real evaluation budget exhausted")
            record = {
                "batch": self.batch,
                "status": "pending",
                "charge": reserve,
                "reserved": reserve,
                "protocol": "responses" if "schema" in kwargs else "chat",
            }
            records.append(record)

            def save():
                temporary = ledger.with_suffix(".tmp")
                temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf-8")
                temporary.replace(ledger)

            save()
            try:
                response = function(**kwargs)
            except Exception as exc:
                record.update(status="failed_reserved", error_type=type(exc).__name__)
                save()
                raise
            record.update(
                status="completed",
                charge=response.usage.usd,
                usage=response.usage.model_dump(),
                stop_reason=response.stop_reason,
            )
            save()
            return response

    def complete(self, **kwargs):
        return self._guard(super().complete, kwargs)

    def complete_structured(self, **kwargs):
        return self._guard(super().complete_structured, kwargs)


def run_cases(root: Path) -> dict:
    root = root.resolve()
    results = {}
    task = (
        "Fix chunks() so it returns every input element including the trailing partial chunk. "
        "Do not modify test_chunks.py or change the public function signature. "
        "Run tests and submit. "
        "When calling run_tests, set timeout to 30 seconds."
    )
    for enabled in (False, True):
        case = root / ("enabled" if enabled else "baseline")
        workspace = case / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "chunks.py").write_text(
            (
                "# Historical module documentation: preserve public chunk boundaries "
                "and trailing elements.\n"
            )
            * 65
            + (
                "def chunks(items, size):\n"
                "    return [items[i:i+size] for i in range(0, len(items)-size+1, size)]\n"
            ),
            "utf-8",
        )
        (workspace / "test_chunks.py").write_text(
            "from chunks import chunks\ndef test_remainder():\n"
            "    assert chunks([1,2,3],2)==[[1,2],[3]]\n"
            "def test_short():\n    assert chunks([1],2)==[[1]]\n",
            "utf-8",
        )
        settings = Settings(
            sandbox="local",
            llm_max_retries=0,
            max_tokens=1024,
            thinking=False,
            context_window=16000,
            task_timeout=180,
            max_iterations=12,
            usd_budget=0.5,
            context_compaction=enabled,
            context_trigger_ratio=0.05,
            context_target_ratio=0.03,
            context_tokenizer_dir=Path(".aca/tokenizers/v41").resolve(),
            trace_dir=case / "runtime",
        )
        client = BudgetedClient(settings, Path(".aca/context-evaluation"), "C")
        result = Agent(
            settings=settings,
            llm=client,
            tools=["read_file", "edit_file", "run_tests", "submit_result"],
        ).run(
            task,
            workspace=workspace,
            task_checks=[
                CheckSpec(
                    check_id="focused_tests",
                    name="focused tests",
                    tool="run_tests",
                    source="task_meta",
                    command_template=[sys.executable, "-m", "pytest", "-q", "test_chunks.py"],
                )
            ],
        )
        results["enabled" if enabled else "baseline"] = result.model_dump(mode="json")
    # Real summarization + real SQLite, with deliberately expanded, recorded tool data.
    # This component probe is reported separately from end-to-end coding quality.
    workspace = root / "component" / "workspace"
    settings.trace_dir = root / "component" / "runtime"
    settings.context_window = 16000
    settings.context_summary_max_tokens = 1500
    settings.context_compaction = True
    settings.context_trigger_ratio = 0.75
    settings.context_target_ratio = 0.55
    client = BudgetedClient(settings, Path(".aca/context-evaluation"), "C")
    ctx = ToolContext(workspace=Workspace(workspace), settings=settings, run_id="component_context")
    deps = Deps(settings=settings, llm=client, registry=registry, ctx=ctx, bus=EventBus(ctx.run_id))
    state = initial_state(ctx.run_id, task)
    state["plan"] = Plan(
        goal=task, steps=[Step(description="inspect chunks.py and preserve its signature")]
    )

    def add_batches(start, stop):
        for index in range(start, stop):
            body = (
                "Synthetic history fixture, not real tool execution: chunks(items, size); "
                "preserve test_chunks.py.\n" * 100
            )
            state["messages"].extend(
                [
                    AIMessage(
                        id=f"callmsg_{index}",
                        content="",
                        tool_calls=[
                            {
                                "id": f"read_{index}",
                                "name": "read_file",
                                "args": {"path": "chunks.py"},
                            }
                        ],
                    ),
                    ToolMessage(id=f"result_{index}", content=body, tool_call_id=f"read_{index}"),
                ]
            )

    add_batches(0, 8)
    first = ContextPrepareNode(deps)(state)
    state.update(first)
    graph = StateGraph(AgentState)
    graph.add_node("save", lambda _: {})
    graph.set_entry_point("save")
    graph.add_edge("save", END)
    settings.trace_dir.mkdir(parents=True, exist_ok=True)
    database = settings.trace_dir / "checkpoints.sqlite"
    config = {"configurable": {"thread_id": ctx.run_id}}
    with sqlite3.connect(database, check_same_thread=False) as conn:
        graph.compile(checkpointer=SqliteSaver(conn)).invoke(state, config, durability="sync")
    with sqlite3.connect(database, check_same_thread=False) as conn:
        state = graph.compile(checkpointer=SqliteSaver(conn)).get_state(config).values
    add_batches(8, 16)
    state.update(ContextPrepareNode(deps)(state))
    archive = OutputArchive(settings, ctx.run_id)
    saved = archive.store(
        ToolResult(
            call_id="large", tool="read_file", ok=True, content="large recorded output row\n" * 5000
        )
    )
    archive_ok = archive.hydrate(saved).content.count("large recorded output row") == 5000
    view = ActorNode._context_segments(state, state["plan"])
    results["component"] = {
        "revision": state.get("context_state", {}).get("revision", 0),
        "task_retained": task in view["task"][0].content,
        "archive_roundtrip": archive_ok,
        "summary": state.get("context_state", {}).get("summary", ""),
        "events": [
            e.model_dump(mode="json")
            for e in deps.bus.history()
            if e.type.value == "context.compaction"
        ],
    }
    path = root / "results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    return {
        "results": str(path),
        "coding_status": [results[k]["status"] for k in ("baseline", "enabled")],
        "component_revision": results["component"]["revision"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".aca/context-evaluation/cases"))
    print(json.dumps(run_cases(parser.parse_args().root), ensure_ascii=False))
