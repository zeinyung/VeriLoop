"""OpenViking 容量与检索基准（批次 C 验收用，可复跑）。

只操作**隔离的测试 scope**（项目名带 `bench-` 前缀），不碰真实记忆。三个模式：

    python scripts/bench_openviking.py seed  --count 1000
    python scripts/bench_openviking.py bench --k 4
    python scripts/bench_openviking.py cleanup

报告写到 `evidence/openviking/bench-latest.json`，包含写入耗时、Recall@k、
误注入率、p50/p95 与样本边界。这些数字只描述本机单容器、固定 embedding 模型下的
表现，不能当成真实任务成功率。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.config import Settings  # noqa: E402
from agent.memory.facts import FactStatus, fact_uri  # noqa: E402
from agent.memory.openviking_backend import (  # noqa: E402
    FactProposal,
    OpenVikingMemoryBackend,
)
from agent.memory.openviking_client import OpenVikingClient  # noqa: E402

BENCH_PROJECT = "bench-capacity"
EVIDENCE = REPO_ROOT / "evidence" / "openviking" / "bench-latest.json"

#: 主题词表：用于合成事实与构造"应命中/不应命中"的查询。
TOPICS = [
    ("pytest", "本项目测试统一使用 pytest -q 运行。"),
    ("unittest", "旧测试脚本仍使用 unittest 框架。"),
    ("ruff", "提交前必须执行 ruff check。"),
    ("mypy", "类型检查使用 mypy 严格模式。"),
    ("docker", "本地依赖通过 docker compose 启动。"),
    ("postgres", "主库使用 postgresql 5433 端口。"),
    ("sqlite", "本地状态库使用 sqlite。"),
    ("openviking", "长期记忆存放在 OpenViking。"),
    ("langgraph", "任务编排使用 langgraph 状态图。"),
    ("pydantic", "配置模型使用 pydantic-settings。"),
]

#: 与事实无关的查询：用来测误注入。
UNRELATED_QUERIES = [
    "如何配置 Kubernetes ingress",
    "React 组件的生命周期",
    "烘焙面包的发酵时间",
    "股票期权的定价模型",
    "马拉松训练的配速安排",
    "油画颜料的调色技巧",
    "婚礼摄影的布光方案",
    "钢琴考级的练习计划",
]


@dataclass
class BenchReport:
    mode: str
    started_at: str
    service_url: str
    scope_id: str
    count: int = 0
    write_seconds_p50: float = 0.0
    write_seconds_p95: float = 0.0
    write_total_seconds: float = 0.0
    index_ready: int = 0
    index_pending: int = 0
    recall_at_k: float = 0.0
    misinjection_rate: float = 0.0
    recall_p50_ms: float = 0.0
    recall_p95_ms: float = 0.0
    k: int = 4
    token_budget: int = 800
    samples: dict[str, Any] = field(default_factory=dict)
    boundaries: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items()}


def _settings(project: str) -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="",
        workspace_root=Path("./workspaces"),
        trace_dir=Path("./traces"),
        embedding_provider="hashing",
        embedding_dim=256,
        memory_backend="openviking",
        memory_project=project,
        openviking_url=_env("ACA_OPENVIKING_URL", "http://127.0.0.1:1933"),
        openviking_api_key=_env("ACA_OPENVIKING_API_KEY", ""),
        memory_request_timeout_s=60.0,
        memory_state_path=Path("./traces/bench-memory-openviking.sqlite3"),
    )


def _env(name: str, default: str) -> str:
    import os

    return os.environ.get(name, default)


def _store(project: str = BENCH_PROJECT) -> OpenVikingMemoryBackend:
    settings = _settings(project)
    return OpenVikingMemoryBackend(
        settings,
        client=OpenVikingClient(
            settings.openviking_url,
            api_key=settings.openviking_api_key,
            timeout=60.0,
        ),
    )


def _quote(index: int) -> FactProposal:
    topic, sentence = TOPICS[index % len(TOPICS)]
    return FactProposal(
        description=f"基准事实 #{index}：{topic} 约定",
        content=(f"基准事实 #{index}：{sentence} 该条记录的唯一标记是 bench-marker-{index}。"),
        fact_type="project",
        source_kind="tool_observation",
        source_ref=f"bench/{index}",
    )


def seed(count: int) -> BenchReport:
    store = _store()
    scope = store.scope_for({"project": BENCH_PROJECT})
    report = BenchReport(
        mode="seed",
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        service_url=store.settings.openviking_url,
        scope_id=scope.scope_id,
    )
    durations: list[float] = []
    started = time.perf_counter()
    for index in range(count):
        begin = time.perf_counter()
        result = store.remember_fact(_quote(index), scope=scope, operation_id=f"bench-seed-{index}")
        durations.append(time.perf_counter() - begin)
        if result.status != "done":
            report.samples.setdefault("failed", []).append(
                {"index": index, "status": result.status, "detail": result.detail[:120]}
            )
        if result.index_ready is False:
            report.index_pending += 1
        else:
            report.index_ready += 1
        if (index + 1) % 100 == 0:
            print(f"  written {index + 1}/{count}", flush=True)
    report.count = count
    report.write_total_seconds = round(time.perf_counter() - started, 2)
    report.write_seconds_p50 = round(statistics.median(durations), 4) if durations else 0.0
    report.write_seconds_p95 = round(_percentile(durations, 95), 4) if durations else 0.0
    report.boundaries = [
        "单机单容器、本地 512 维 GGUF embedding、hashing 未参与；不代表生产集群",
        "wait=false 写入：正文提交即返回，向量索引入队异步处理",
        f"index_pending={report.index_pending} 表示写入返回时索引尚未完成，"
        "对应样本需要 reindex 或等待队列",
    ]
    return report


def bench(k: int, token_budget: int) -> BenchReport:
    store = _store()
    scope = store.scope_for({"project": BENCH_PROJECT})
    facts = store.list_facts(scope=scope, statuses=["active"], limit=2_000)
    report = BenchReport(
        mode="bench",
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        service_url=store.settings.openviking_url,
        scope_id=scope.scope_id,
        count=len(facts),
        k=k,
        token_budget=token_budget,
    )
    if not facts:
        report.boundaries = ["no facts in the bench scope; run seed first"]
        return report

    # 相关查询：用每条事实的唯一标记，期望命中该条。
    relevant_queries = [
        (f"bench-marker-{index}", index) for index in range(0, len(facts), max(1, len(facts) // 25))
    ][:25]
    hits = 0
    latencies: list[float] = []
    retrieved_total = 0
    for query, _index in relevant_queries:
        begin = time.perf_counter()
        outcome = store.recall_facts(query, scope=scope, k=k, token_budget=token_budget)
        latencies.append((time.perf_counter() - begin) * 1000)
        retrieved_total += len(outcome.facts)
        marker = query
        if any(marker in fact.content for fact in outcome.facts):
            hits += 1

    misses = 0
    unrelated_retrieved = 0
    for query in UNRELATED_QUERIES:
        begin = time.perf_counter()
        outcome = store.recall_facts(query, scope=scope, k=k, token_budget=token_budget)
        latencies.append((time.perf_counter() - begin) * 1000)
        if outcome.facts:
            misses += 1
            unrelated_retrieved += len(outcome.facts)

    report.recall_at_k = round(hits / len(relevant_queries), 4) if relevant_queries else 0.0
    report.misinjection_rate = (
        round(misses / len(UNRELATED_QUERIES), 4) if UNRELATED_QUERIES else 0.0
    )
    report.recall_p50_ms = round(statistics.median(latencies), 2) if latencies else 0.0
    report.recall_p95_ms = round(_percentile(latencies, 95), 2) if latencies else 0.0
    report.samples = {
        "facts_in_scope": len(facts),
        "relevant_queries": len(relevant_queries),
        "relevant_hits": hits,
        "unrelated_queries": len(UNRELATED_QUERIES),
        "unrelated_queries_with_injection": misses,
        "unrelated_facts_injected": unrelated_retrieved,
        "avg_facts_per_relevant_query": round(retrieved_total / len(relevant_queries), 2)
        if relevant_queries
        else 0,
    }
    report.boundaries = [
        "查询集为合成样本（唯一标记 + 8 条无关查询），不是人工标注的真实任务集",
        "Recall@k 用唯一标记判定，未做语义等价性判定",
        "embedding 为本机 bge-small-zh 512 维本地模型；换模型后必须重测",
    ]
    return report


def cleanup() -> dict[str, Any]:
    store = _store()
    scope = store.scope_for({"project": BENCH_PROJECT})
    facts = store.list_facts(scope=scope, statuses=None, limit=5_000)
    removed = 0
    for fact in facts:
        result = store.forget_fact(fact.id, scope=scope)
        if result.status == "done":
            removed += 1
    return {"scanned": len(facts), "removed": removed, "scope_id": scope.scope_id}


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((percentile / 100) * (len(ordered) - 1))))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seed", "bench", "cleanup"])
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=800)
    parser.add_argument("--evidence", default=str(EVIDENCE))
    args = parser.parse_args()

    if args.mode == "seed":
        report = seed(args.count)
        payload = report.as_dict()
    elif args.mode == "bench":
        report = bench(args.k, args.tokens)
        payload = report.as_dict()
    else:
        payload = {"mode": "cleanup", **cleanup()}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    path = Path(args.evidence)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.stem
    payload["_evidence"] = str(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nevidence written to {path} ({suffix})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
_ = (FactStatus, fact_uri)
