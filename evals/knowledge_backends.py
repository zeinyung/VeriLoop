"""Isolated dependency assembly and retrieval diagnostics for EVAL-004."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from time import perf_counter

import httpx

from agent.errors import StaleIndexError, StoreError
from agent.memory.embeddings import HashingEmbedder
from agent.memory.facts import FACT_ID_PATTERN, FactSchemaError, parse_fact
from agent.memory.openviking_backend import FactScope, OpenVikingMemoryBackend
from agent.memory.openviking_client import OpenVikingClient, OpenVikingError
from agent.rag.indexer import Indexer
from agent.rag.retriever import Retriever
from agent.rag.store import InMemoryChunkStore, PgChunkStore
from evals.knowledge_constants import GROUPS as GROUPS
from evals.knowledge_observation import digest, retrieval_status


class CandidateStore:
    def __init__(self, store):
        self.store = store
        self.candidates = {}

    def __getattr__(self, name):
        return getattr(self.store, name)

    def vector_search(self, vector, k):
        results = self.store.vector_search(vector, k)
        self.candidates["dense"] = [(c.id, c.score) for c in results]
        return results

    def text_search(self, query, k):
        results = self.store.text_search(query, k)
        self.candidates["sparse"] = [(c.id, c.score) for c in results]
        return results


class ObservedRetriever(Retriever):
    def __init__(self, store, embedder, *, observation, **kwargs):
        super().__init__(CandidateStore(store), embedder, **kwargs)
        self.observation = observation
        self.stale_ids = set()

    def for_workspace(self, root, watcher):
        return ObservedRetriever(
            self.store.store,
            self.embedder,
            observation=self.observation,
            top_k=self.top_k,
            min_score=self.min_score,
            min_dense=self.min_dense,
            min_sparse=self.min_sparse,
            hybrid=self.hybrid,
            workspace=root,
            watcher=watcher,
        )

    def _source_is_fresh(self, chunk):
        fresh = super()._source_is_fresh(chunk)
        if not fresh:
            self.stale_ids.add(chunk.id)
        return fresh

    def search(self, query, k=None):
        self.stale_ids.clear()
        self.store.candidates.clear()
        started = perf_counter()
        hits, error = [], None
        try:
            hits = super().search(query, k=k)
            return hits
        except Exception as exc:
            error = exc
            raise
        finally:
            candidates = self.store.candidates
            count = len({key for channel in candidates.values() for key, _ in channel})
            expected = {"dense", "sparse"} if self.hybrid else {"dense"}
            status = retrieval_status(
                candidates=count if candidates.keys() == expected else None,
                hits=hits,
                stale=bool(self.stale_ids) or isinstance(error, StaleIndexError),
                unavailable=error is not None and not isinstance(error, StaleIndexError),
            )
            self.observation.search(
                "rag",
                query,
                k or self.top_k,
                status,
                count,
                [(c.id, c.text, f"[{c.id}]\n{c.citation()}\n{c.text}") for c in hits],
                started,
                stale_ids=sorted(self.stale_ids),
                ranking=candidates.copy(),
                backend=type(self.store.store).__name__,
                workspace_sha256=digest(str(self.workspace)),
                error_type=type(error).__name__ if error else None,
            )


class ObservedVikingClient(OpenVikingClient):
    """Observe one query and its body reads without altering accepted fact contents."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidates = None
        self.failed_reads = []
        self.candidate_fault = None

    def _candidate_fault(self, hit, roots):
        uri = hit["uri"]
        if uri.startswith("viking://user/"):
            user, sep, path = uri.removeprefix("viking://user/").partition("/")
            if not sep or not user or not self.user:
                return "unknown"
            if user != self.user:
                return "scope_violation"
            uri = f"viking://~/{path}"
        parent, _, name = uri.rpartition("/")
        if not name.endswith(".md") or not FACT_ID_PATTERN.fullmatch(name[:-3]):
            return "unknown"
        if parent not in roots:
            return "scope_violation"
        if hit.get("level", 2) != 2:
            return "unknown"
        return None

    def _request(self, method, path, **kwargs):
        body = super()._request(method, path, **kwargs)
        if path in {"/api/v1/search/find", "/api/v1/search/search"}:
            result = body.get("result")
            lists = "memories", "resources", "skills"
            if not isinstance(result, dict) or "memories" not in result:
                raise OpenVikingError("invalid ranked result structure")
            candidates = []
            roots = kwargs["json_body"]["target_uri"]
            if isinstance(roots, str):
                roots = [roots]
            for key in lists:
                hits = result.get(key, [])
                if not isinstance(hits, list):
                    raise OpenVikingError("invalid ranked result list")
                for hit in hits:
                    if (
                        not isinstance(hit, dict)
                        or not isinstance(hit.get("uri"), str)
                        or not hit["uri"]
                        or type(hit.get("score")) not in (int, float)
                        or not math.isfinite(hit["score"])
                    ):
                        raise OpenVikingError("invalid ranked result entry")
                    candidates.append([digest(hit["uri"]), hit["score"]])
                    fault = self._candidate_fault(hit, roots)
                    if fault and self.candidate_fault != "scope_violation":
                        self.candidate_fault = fault
            self.candidates = candidates
            if self.candidate_fault:
                raise OpenVikingError("EVAL-004 rejected anomalous ranked candidates")
        return body

    def read(self, uri, *, raw=False):
        try:
            body = super().read(uri, raw=raw)
            if not raw and uri.endswith(".md"):
                try:
                    parse_fact(body, expected_uri=uri)
                except FactSchemaError as exc:
                    self.failed_reads.append([digest(uri), type(exc).__name__])
            return body
        except OpenVikingError as exc:
            self.failed_reads.append([digest(uri), type(exc).__name__])
            raise


def memory_source(fact):
    rendered = (
        f"[{fact.id}; v{fact.metadata.version}; {fact.metadata.type}] "
        f"{fact.description}: {fact.content}"
    )
    return fact.id, fact.content, rendered


class ObservedMemory(OpenVikingMemoryBackend):
    def __init__(self, settings, *, client, observation):
        super().__init__(settings, client=client)
        self.observation = observation
        self.observed_client = client

    def get_fact(self, memory_id, *, scope):
        source = None
        try:
            fact = super().get_fact(memory_id, scope=scope)
            if fact and fact.injectable and fact.metadata.scope_id == scope.scope_id:
                source = memory_source(fact)
            return fact
        finally:
            self.observation.memory_read(memory_id, digest(scope.scope_id), source)

    def recall_facts(self, query, *, scope, k=4, **kwargs):
        client = self.observed_client
        client.candidates = None
        client.candidate_fault = None
        client.failed_reads.clear()
        started = perf_counter()
        outcome = None
        try:
            outcome = super().recall_facts(query, scope=scope, k=k, **kwargs)
            return outcome
        finally:
            candidates = client.candidates
            count = None if candidates is None else len(candidates)
            hits = [memory_source(fact) for fact in outcome.facts] if outcome else []
            status = client.candidate_fault or retrieval_status(
                candidates=count,
                hits=hits,
                failed=len(client.failed_reads),
                unavailable=outcome is None or outcome.status == "unavailable",
            )
            # The backend exposes a combined dropped count. Only score exclusions
            # can be established from this trace without guessing a drop reason.
            threshold = kwargs.get("min_score")
            if threshold is None:
                threshold = self.settings.memory_recall_min_score
            below = sum(score < threshold for _, score in candidates or [] if threshold)
            if status in {"filtered_empty", "ok_hit"} and outcome.dropped > below:
                status = "unknown"
            if status == "filtered_empty" and below != count:
                status = "unknown"
            self.observation.search(
                "memory",
                query,
                k,
                status,
                count,
                hits,
                started,
                ranking=candidates,
                scope_sha256=digest(scope.scope_id),
                backend="openviking",
                failed_reads=client.failed_reads.copy(),
                below_threshold=below,
                dropped=outcome.dropped if outcome else None,
            )


def index_sources(settings, root, sources, store, embedder, observation, *, offline):
    expected = InMemoryChunkStore if offline else PgChunkStore
    if type(store) is not expected:
        raise StoreError("EVAL-004 backend fallback or unexpected storage")
    if offline != isinstance(embedder, HashingEmbedder):
        raise StoreError("EVAL-004 embedding mode mismatch")
    if store.documents():
        raise StoreError("EVAL-004 requires a fresh index")
    indexer = Indexer(store, embedder)
    reports = [indexer.index_file(root / source, root=root) for source in sources]
    if any(r.errors or r.indexed != 1 or not r.chunks for r in reports):
        raise StoreError("EVAL-004 corpus indexing incomplete")
    return ObservedRetriever(
        store,
        embedder,
        observation=observation,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
        min_dense=settings.retrieval_min_dense,
        min_sparse=settings.retrieval_min_sparse,
    ), [r.as_dict() for r in reports]


def seed_history(memory, settings, history):
    from agent.memory.manual import remember_project_fact

    scope = FactScope.project(settings.memory_project)
    if memory.list_facts(scope=scope):
        raise StoreError("EVAL-004 requires a fresh history scope")
    receipts = []
    for fact in history:
        op = remember_project_fact(
            memory,
            settings,
            description=fact["description"],
            content=fact["content"],
            source_ref=f"eval-004/{fact['id']}",
            operation_id=f"eval-004-{fact['id']}",
        )
        current = memory.get_fact(op.memory_id, scope=scope) if op.memory_id else None
        if (
            not op.done
            or op.index_ready is not True
            or current is None
            or not current.injectable
            or current.metadata.scope_id != scope.scope_id
            or current.content.strip() != fact["content"].strip()
        ):
            raise StoreError("EVAL-004 history commit did not verify")
        receipts.append(dict(asdict(op), body_sha256=digest(current.content)))
    return receipts


class FixtureViking:
    """In-process transport for the public fixture's active project facts."""

    def __init__(self):
        self.files = {}
        self.search_fault = None
        self.failed_reads = set()

    def handle(self, request):
        path = request.url.path
        data = json.loads(request.content) if request.content else {}
        uri = request.url.params.get("uri", "")
        if path in {"/ready", "/health"}:
            result = {"status": "ok"}
        elif path == "/api/v1/fs/ls":
            result = [
                {"uri": key, "name": key.rsplit("/", 1)[-1], "is_dir": False, "size": len(text)}
                for key, text in self.files.items()
                if key.startswith(uri.rstrip("/") + "/")
            ]
            if not result:
                return self.error(404, "NOT_FOUND")
            offset = int(request.url.params.get("offset", "0"))
            limit = int(request.url.params.get("node_limit", "256"))
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "result": result[offset : offset + limit],
                    "has_more": offset + limit < len(result),
                },
            )
        elif path == "/api/v1/content/read":
            if uri in self.failed_reads:
                return self.error(503, "UNAVAILABLE")
            if uri not in self.files:
                return self.error(404, "NOT_FOUND")
            result = {"content": self.files[uri], "uri": uri}
        elif path == "/api/v1/content/write":
            self.files[data["uri"]] = data["content"]
            result = {"uri": data["uri"], "vector_status": "complete", "semantic_status": "skipped"}
        elif path == "/api/v1/search/find":
            if self.search_fault == "outage":
                return self.error(503, "UNAVAILABLE")
            if self.search_fault == "malformed":
                return httpx.Response(200, json={"status": "ok", "result": []})
            query = data["query"].casefold().split()
            hits = [
                {"uri": key, "score": 1.0, "context_type": "memory", "level": 2}
                for key, text in self.files.items()
                if any(key.startswith(root.rstrip("/") + "/") for root in data["target_uri"])
                and any(word in text.casefold() for word in query)
            ]
            result = {"memories": hits[: data["limit"]], "resources": [], "skills": []}
        else:
            return self.error(404, "NOT_FOUND")
        return httpx.Response(200, json={"status": "ok", "result": result})

    @staticmethod
    def error(http_status, code):
        return httpx.Response(http_status, json={"status": "error", "error": {"code": code}})

    def client(self):
        return ObservedVikingClient(
            "http://offline.invalid", transport=httpx.MockTransport(self.handle)
        )
