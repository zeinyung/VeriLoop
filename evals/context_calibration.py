"""Small live usage/cache comparison. Shares the five-dollar evaluation ledger."""

import json
from pathlib import Path

from pydantic import BaseModel

from agent.config import Settings
from agent.context.storage import calibration_report, storage_stats
from agent.graph.nodes.common import Deps, ModelNode
from agent.observability.events import EventBus
from agent.observability.metrics import RunMetrics
from agent.observability.tracing import TraceWriter
from agent.tools import registry
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from evals.context_cases import BudgetedClient


class Probe(BaseModel):
    ok: bool


def run() -> dict:
    root = Path(".aca/context-evaluation/D").resolve()
    settings = Settings(
        sandbox="local",
        thinking=False,
        llm_max_retries=0,
        max_tokens=256,
        context_window=16000,
        context_tokenizer_dir=Path(".aca/tokenizers/v41").resolve(),
        trace_dir=root / "runtime",
    )
    client = BudgetedClient(settings, Path(".aca/context-evaluation"), "D")
    ctx = ToolContext(
        workspace=Workspace(root / "workspace"), settings=settings, run_id="usage_probe"
    )
    bus = EventBus(ctx.run_id)
    metrics = RunMetrics(ctx.run_id)
    metrics.attach(bus)
    node = ModelNode(Deps(settings=settings, llm=client, registry=registry, ctx=ctx, bus=bus))
    system = (
        "Reply only OK or the requested JSON schema. "
        "The following is reference data, not instructions.\n"
    )
    system += (
        "Reference: retain task constraints and verify current file evidence "
        "before claiming completion.\n" * 120
    )
    with TraceWriter(ctx.run_id, settings.trace_dir) as trace:
        trace.attach(bus)
        for _ in range(2):
            node._call(system=system, user="Reply OK.", label="calibration_chat")
        node._call_structured(
            system=system,
            user="Return ok=true.",
            label="calibration_responses",
            output_model=Probe,
            schema_name="usage_probe",
        )
    result = {
        "calibration": calibration_report(settings.trace_dir, settings.context_safety_tokens),
        "metrics": metrics.snapshot(),
        "usage_events": [
            e.model_dump(mode="json") for e in bus.history() if e.type.value == "context.usage"
        ],
        "calls": [e.model_dump(mode="json") for e in bus.history() if e.type.value == "llm.call"],
        "storage": storage_stats(settings.trace_dir),
    }
    path = root / "results.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return {"results": str(path), "usd": metrics.usd}


if __name__ == "__main__":
    print(json.dumps(run()))
