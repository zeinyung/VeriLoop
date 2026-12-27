"""指标。

`RunMetrics` 订阅单次运行的事件总线，并计算真正能反映 Agent 行为的数字：工具失败
频率、检索返回空结果的频率、计划重写次数，以及整个过程的成本。

`MetricsRegistry` 在进程中保留最近 N 次运行摘要，使仪表盘无需在每次轮询时查询
Postgres 也能绘制数据。
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from typing import Any

from agent.observability.events import Event, EventBus, EventType


class RunMetrics:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.started_at = time.time()
        self.finished_at: float | None = None

        self.iterations = 0
        self.replans = 0
        self.tool_calls: Counter[str] = Counter()
        self.tool_failures: Counter[str] = Counter()
        self.tool_latency_ms: dict[str, list[int]] = {}

        self.llm_requests = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.usd = 0.0
        self.context_overflow_count = 0
        self.context_budget_rejections = 0
        self.context_provider_overflows = 0
        self.context_compactions: Counter[str] = Counter()
        self.context_usage_samples = 0
        self.context_underestimate_max = 0
        self.phase_usd: dict[str, float] = {}
        self.phase_latency_ms: dict[str, list[int]] = {}
        self.context_tokens_total = 0
        self.context_dropped_total = 0
        self.context_segments: Counter[str] = Counter()

        self.retrievals = 0
        self.empty_retrievals = 0
        self.memories_written = 0
        self.warnings: list[str] = []

    def attach(self, bus: EventBus) -> Callable[[], None]:
        return bus.subscribe(self.handle)

    def handle(self, event: Event) -> None:
        data = event.data
        if event.type is EventType.STEP_STARTED:
            self.iterations += 1
        elif event.type is EventType.PLAN_REVISED:
            self.replans += 1
        elif event.type is EventType.TOOL_CALLED:
            self.tool_calls[data.get("tool", "?")] += 1
        elif event.type is EventType.TOOL_RESULT:
            tool = data.get("tool", "?")
            if not data.get("ok", True):
                self.tool_failures[tool] += 1
            self.tool_latency_ms.setdefault(tool, []).append(int(data.get("duration_ms", 0)))
        elif event.type is EventType.LLM_CALL:
            phase = str(data.get("phase", "unknown"))
            self.phase_usd[phase] = self.phase_usd.get(phase, 0) + float(data.get("usd", 0))
            self.phase_latency_ms.setdefault(phase, []).append(int(data.get("duration_ms", 0)))
            self.llm_requests += 1
            self.input_tokens += int(data.get("input_tokens", 0))
            self.output_tokens += int(data.get("output_tokens", 0))
            self.cache_read_tokens += int(data.get("cache_read_tokens", 0))
            self.usd = round(self.usd + float(data.get("usd", 0.0)), 6)
            self._record_context_budget(data.get("context_budget"))
        elif event.type is EventType.RETRIEVAL:
            self.retrievals += 1
            if not data.get("hits"):
                self.empty_retrievals += 1
        elif event.type is EventType.CONTEXT_BUDGET_REJECTED:
            self.context_budget_rejections += 1
        elif event.type is EventType.CONTEXT_PROVIDER_OVERFLOW:
            self.context_provider_overflows += 1
        elif event.type is EventType.CONTEXT_COMPACTION:
            self.context_compactions[str(data.get("outcome", "unknown"))] += 1
        elif event.type is EventType.CONTEXT_USAGE:
            self.context_usage_samples += 1
            self.context_underestimate_max = max(
                self.context_underestimate_max, int(data.get("delta", 0))
            )
        elif event.type is EventType.MEMORY_WRITE:
            self.memories_written += 1
        elif event.type is EventType.WARNING:
            self.warnings.append(str(data.get("message", "")))
        elif event.type is EventType.RUN_FINISHED:
            self.finished_at = time.time()

    def _record_context_budget(self, budget: Any) -> None:
        """预算事实来自 LLM_CALL 事件；溢出按 used > available 计一次。"""
        if not isinstance(budget, dict):
            return
        used = int(budget.get("used", 0))
        available = int(budget.get("available", 0))
        self.context_tokens_total += used
        self.context_dropped_total += int(budget.get("dropped", 0))
        if used > available:
            self.context_overflow_count += 1
        fixed_keys = {
            "window",
            "output_reserve",
            "safety",
            "system_tokens",
            "available",
            "used",
            "dropped",
        }
        for name, tokens in budget.items():
            if name in fixed_keys:
                continue
            self.context_segments[str(name)] += int(tokens or 0)

    # -- 派生指标 -----------------------------------------------------------

    @property
    def total_tool_calls(self) -> int:
        return sum(self.tool_calls.values())

    @property
    def tool_failure_rate(self) -> float:
        total = self.total_tool_calls
        return round(sum(self.tool_failures.values()) / total, 4) if total else 0.0

    @property
    def retrieval_hit_rate(self) -> float:
        if not self.retrievals:
            return 0.0
        return round(1 - (self.empty_retrievals / self.retrievals), 4)

    @property
    def cache_hit_rate(self) -> float:
        total = self.input_tokens + self.cache_read_tokens
        return round(self.cache_read_tokens / total, 4) if total else 0.0

    @property
    def context_overflow_rate(self) -> float:
        if not self.llm_requests:
            return 0.0
        return round(self.context_overflow_count / self.llm_requests, 4)

    @property
    def duration_s(self) -> float:
        return round((self.finished_at or time.time()) - self.started_at, 3)

    def p50_latency(self, tool: str) -> int:
        samples = self.tool_latency_ms.get(tool, [])
        return int(statistics.median(samples)) if samples else 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "iterations": self.iterations,
            "replans": self.replans,
            "duration_s": self.duration_s,
            "tool_calls": dict(self.tool_calls),
            "tool_failures": dict(self.tool_failures),
            "tool_failure_rate": self.tool_failure_rate,
            "tool_p50_ms": {t: self.p50_latency(t) for t in self.tool_calls},
            "llm_requests": self.llm_requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "usd": round(self.usd, 4),
            "context_overflow_count": self.context_overflow_count,
            "context_budget_rejections": self.context_budget_rejections,
            "context_provider_overflows": self.context_provider_overflows,
            "context_compactions": dict(self.context_compactions),
            "context_usage_samples": self.context_usage_samples,
            "context_underestimate_max": self.context_underestimate_max,
            "phase_usd": dict(self.phase_usd),
            "phase_latency_ms": self.phase_latency_ms,
            "context_overflow_rate": self.context_overflow_rate,
            "context_tokens_total": self.context_tokens_total,
            "context_dropped_total": self.context_dropped_total,
            "context_segments": dict(self.context_segments),
            "retrievals": self.retrievals,
            "retrieval_hit_rate": self.retrieval_hit_rate,
            "memories_written": self.memories_written,
            "warnings": self.warnings,
        }


class MetricsRegistry:
    """已完成运行的滚动窗口，用于仪表盘页头。"""

    def __init__(self, capacity: int = 200) -> None:
        self._runs: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def record(self, summary: dict[str, Any]) -> None:
        with self._lock:
            self._runs.append(summary)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._runs)[-limit:][::-1]

    def rollup(self) -> dict[str, Any]:
        with self._lock:
            runs = list(self._runs)
        if not runs:
            return {
                "runs": 0,
                "success_rate": 0.0,
                "avg_iterations": 0.0,
                "avg_duration_s": 0.0,
                "total_usd": 0.0,
                "tool_failure_rate": 0.0,
            }
        succeeded = sum(1 for r in runs if r.get("status") == "succeeded")
        return {
            "runs": len(runs),
            "success_rate": round(succeeded / len(runs), 4),
            "avg_iterations": round(statistics.fmean(r.get("iterations", 0) for r in runs), 2),
            "avg_duration_s": round(statistics.fmean(r.get("duration_s", 0.0) for r in runs), 2),
            "total_usd": round(sum(r.get("usd", 0.0) for r in runs), 4),
            "tool_failure_rate": round(
                statistics.fmean(r.get("tool_failure_rate", 0.0) for r in runs), 4
            ),
        }


registry = MetricsRegistry()
