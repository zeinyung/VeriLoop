"""P4-4 检索绝对下限验收。

fake store / fake embedder 只用于构造分数，不读数据库、不做真实检索；
真实阈值校准记录见 `docs/retrieval-calibration.md`。
"""

from __future__ import annotations

from typing import Any

from agent.rag.retriever import Retriever
from agent.types import RetrievedChunk


class FakeStore:
    """fake：返回预设分数，不连接数据库。"""

    backend = "fake"

    def __init__(self, dense: list[float], sparse: list[float]) -> None:
        self._dense = dense
        self._sparse = sparse

    def vector_search(self, vector: list[float], k: int) -> list[RetrievedChunk]:
        return [self._chunk(f"d{i}", score) for i, score in enumerate(self._dense[:k])]

    def text_search(self, query: str, k: int) -> list[RetrievedChunk]:
        return [self._chunk(f"s{i}", score) for i, score in enumerate(self._sparse[:k])]

    @staticmethod
    def _chunk(identifier: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            id=identifier,
            source=f"{identifier}.py",
            text="chunk text",
            score=score,
            metadata={"source_digest": "digest", "source_kind": "text"},
        )

    def documents(self) -> list[dict[str, Any]]:
        return []

    def mark_stale(self, source: str) -> bool:
        return False


class FakeEmbedder:
    """fake：固定向量，只满足 Retriever 的调用契约。"""

    name = "fake"
    dim = 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


def build(
    dense: list[float],
    sparse: list[float],
    *,
    min_dense: float = 0.35,
    min_sparse: float = 0.01,
) -> Retriever:
    return Retriever(
        FakeStore(dense, sparse),
        FakeEmbedder(),
        min_dense=min_dense,
        min_sparse=min_sparse,
    )


def test_unique_weak_candidate_returns_empty() -> None:
    retriever = build([0.12], [])
    assert retriever.search("anything") == []


def test_strong_hit_is_still_returned() -> None:
    retriever = build([0.9], [])
    found = retriever.search("anything")
    assert len(found) == 1
    assert found[0].score > 0.25


def test_unrelated_query_returns_empty() -> None:
    retriever = build([0.05, 0.04], [0.0])
    assert retriever.search("unrelated") == []


def test_exact_identifier_recall_survives_weak_dense() -> None:
    retriever = build([0.2], [0.9])
    found = retriever.search("load_balancer_retry_policy")
    assert len(found) == 1
    assert found[0].score > 0.25


def test_floor_filters_before_normalisation() -> None:
    # 两条弱候选：最小—最大归一化会把 top1 抬成 1.0，绝对下限必须先拦截。
    retriever = build([0.2, 0.1], [])
    assert retriever.search("anything") == []


def test_calibrated_default_rejects_overlapping_dense_noise() -> None:
    retriever = Retriever(FakeStore([0.4601], []), FakeEmbedder())
    assert retriever.search("unrelated") == []


def test_calibrated_default_keeps_exact_sparse_hit() -> None:
    retriever = Retriever(FakeStore([0.3813], [0.0991]), FakeEmbedder())
    found = retriever.search("identifier")
    assert [chunk.id for chunk in found] == ["s0"]
