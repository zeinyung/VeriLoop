"""向量嵌入供应商。

提供三种显式选择的实现：

* `TeiEmbedder`——默认的本地 OpenAI 兼容嵌入服务，不可用时明确失败。
* `VoyageEmbedder`——配置了密钥时可选择的 Voyage AI 服务。
* `HashingEmbedder`——无需网络和外部依赖的确定性 n-gram 哈希词袋。它基于词法而非
  语义，因此可能遗漏改写后的表达。它保证 CI、测试套件和全新克隆在没有 API Key 时
  也能运行；使用时须显式选择 pg 记忆后端。

所有实现都会返回经过 L2 归一化的向量，因此调用方可以把点积视为余弦相似度。
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from typing import Any, Protocol, runtime_checkable

import httpx

from agent.errors import ConfigError, StoreError

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9_]+")


@runtime_checkable
class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """两侧向量都应当已经完成归一化。"""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b, strict=True))


class HashingEmbedder:
    """使用次线性词频权重的哈希 unigram 与 bigram 特征。"""

    name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        if dim < 32:
            raise ValueError("dim must be at least 32")
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            return [0.0] * self.dim
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        counts = Counter(grams)
        vec = [0.0] * self.dim
        for gram, count in counts.items():
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign * (1.0 + math.log(count))
        return _normalise(vec)


class TeiEmbedder:
    """调用 TEI 的 OpenAI 兼容接口，并校验响应顺序、数量与维度。"""

    name = "tei"
    # TEI 默认每个客户端请求最多接受 32 条输入。
    BATCH = 32

    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int,
        timeout: float,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model
        self.dim = dim
        self.timeout = timeout
        self._client = client

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._client is not None:
            return self._embed(texts, self._client)
        with httpx.Client(timeout=self.timeout) as client:
            return self._embed(texts, client)

    def _embed(self, texts: list[str], client: httpx.Client) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start : start + self.BATCH]
            try:
                response = client.post(
                    self.url,
                    json={"model": self.model, "input": batch, "encoding_format": "float"},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()["data"]
                if not isinstance(data, list) or len(data) != len(batch):
                    raise ValueError("embedding count does not match input count")
                data = sorted(data, key=lambda row: row["index"])
                if any(type(row["index"]) is not int for row in data) or [
                    row["index"] for row in data
                ] != list(range(len(batch))):
                    raise ValueError("embedding indices do not match input positions")
                vectors: list[list[float]] = []
                for row in data:
                    if not isinstance(row["embedding"], list):
                        raise ValueError("embedding must be a list")
                    vectors.append([float(value) for value in row["embedding"]])
            except (httpx.HTTPError, KeyError, TypeError, ValueError, OverflowError) as exc:
                raise StoreError(
                    "TEI embeddings request failed or returned an invalid response. "
                    "Start the configured TEI service, or explicitly set "
                    "ACA_MEMORY_BACKEND=pg and ACA_EMBEDDING_PROVIDER=hashing."
                ) from exc
            for vector in vectors:
                if len(vector) != self.dim:
                    raise StoreError(
                        f"TEI dimension mismatch: service={len(vector)}, configured={self.dim}. "
                        "Select the matching embedding model and ACA_EMBEDDING_DIM."
                    )
                if not all(math.isfinite(value) for value in vector):
                    raise StoreError("TEI returned a non-finite embedding value")
                out.append(_normalise(vector))
        return out


class VoyageEmbedder:
    """Voyage AI 向量嵌入。采用批处理，避免逐文本调用的高延迟和高成本。"""

    name = "voyage"
    BATCH = 96

    def __init__(self, api_key: str, model: str = "voyage-3", dim: int = 1024,
                 client: Any | None = None) -> None:
        self.model = model
        self.dim = dim
        if client is not None:
            self._client = client
        else:
            import voyageai

            self._client = voyageai.Client(api_key=api_key)

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start : start + self.BATCH]
            result = self._client.embed(batch, model=self.model, input_type="document")
            out.extend(_normalise(list(v)) for v in result.embeddings)
        return out


def build_embedder(settings: Any | None = None) -> Embedder:
    from agent.config import get_settings

    settings = settings or get_settings()
    if settings.memory_backend == "mem0" and settings.embedding_provider != "tei":
        raise ConfigError(
            "The mem0 backend requires ACA_EMBEDDING_PROVIDER=tei. "
            "For hashing, explicitly set ACA_MEMORY_BACKEND=pg and "
            "ACA_EMBEDDING_PROVIDER=hashing."
        )
    if settings.embedding_provider == "tei":
        embedder = TeiEmbedder(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
            timeout=settings.llm_timeout,
        )
        # 构造时执行真实探针：服务不可用或维度不符时，在迁移/运行前失败。
        embedder.embed(["embedding dimension check"])
        return embedder
    if settings.embedding_provider == "voyage":
        if not settings.voyage_api_key:
            raise ConfigError("ACA_EMBEDDING_PROVIDER=voyage requires VOYAGE_API_KEY")
        return VoyageEmbedder(
            api_key=settings.voyage_api_key,
            model=settings.embedding_model,
            dim=settings.embedding_dim,
        )
    if settings.embedding_provider == "hashing":
        return HashingEmbedder(dim=settings.embedding_dim)
    raise ConfigError(f"Unknown embedding provider: {settings.embedding_provider}")
