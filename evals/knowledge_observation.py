"""Sanitized EVAL-004 observation of inputs after context selection."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from time import perf_counter

from langchain_core.messages import ToolMessage

from agent.context.budget import message_tokens
from agent.llm.deepseek_client import DeepSeekClient
from agent.observability.events import EventType

TOOLS = {"rag": "search_knowledge", "memory": "recall"}
DEGRADED = frozenset({"partial", "stale", "unavailable", "fallback", "unknown", "scope_violation"})
NORMAL_STATUSES = frozenset({"ok_hit", "ok_empty", "filtered_empty"})
KNOWN_RETRIEVAL_STATUSES = NORMAL_STATUSES | DEGRADED | frozenset({"disabled", "not_attempted"})
SHA256 = re.compile(r"[0-9a-f]{64}")


def digest(data):
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode("utf8")).hexdigest()


def retrieval_status(*, candidates, hits, failed=0, unavailable=False, stale=False):
    if unavailable or (failed and not hits):
        return "unavailable"
    if failed or (stale and hits):
        return "partial"
    if stale:
        return "stale"
    if candidates is None:
        return "unknown"
    if hits:
        return "ok_hit"
    return "filtered_empty" if candidates else "ok_empty"


@dataclass
class Observation:
    run_id: str
    retrieval: list = field(default_factory=list)
    requests: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    memory_reads: list = field(default_factory=list)
    tool_events: list = field(default_factory=list)
    _seq: int = 0
    _active_tool: tuple[str, str] | None = None
    _ground_sources: dict = field(default_factory=dict)
    _current_memory: dict = field(default_factory=dict)
    _tool_sources: dict = field(default_factory=dict)

    def _next_seq(self):
        self._seq += 1
        return self._seq

    def observe_event(self, event):
        if event.run_id != self.run_id or event.type not in (
            EventType.TOOL_CALLED,
            EventType.TOOL_RESULT,
        ):
            return
        tool, call = event.data["tool"], event.data["call_id"]
        called = event.type == EventType.TOOL_CALLED
        if called:
            self._active_tool = tool, call
        else:
            self._active_tool = None
        if tool in TOOLS.values():
            row = dict(
                run_id=self.run_id,
                seq=self._next_seq(),
                tool=tool,
                call_id=call,
                event="called" if called else "result",
            )
            if not called:
                row["ok"] = event.data["ok"] is True
            self.tool_events.append(row)

    def search(self, kind, query, k, status, candidates, hits, started, **details):
        seq = self._next_seq()
        tool, call_id = self._active_tool or (None, None)
        if tool == TOOLS[kind]:
            channel = "tool"
        elif (
            tool is None
            and not self.requests
            and not any(r["kind"] == kind for r in self.retrieval)
        ):
            channel = "ground"
        else:
            channel = "unknown"
        sources = [(kind, key, body.strip(), rendered, seq) for key, body, rendered in hits]
        if channel == "tool":
            self._tool_sources[call_id] = sources
        elif channel == "ground":
            self._ground_sources.update({(s[0], s[1]): s for s in sources})
        self.retrieval.append(
            {
                "run_id": self.run_id,
                "seq": seq,
                "kind": kind,
                "channel": channel,
                "call_id": call_id if channel == "tool" else None,
                "query_sha256": digest(query),
                "k": k,
                "status": status,
                "candidates": candidates,
                "sources": [self._source_fields(s) for s in sources],
                "latency_ms": (perf_counter() - started) * 1000,
                **details,
            }
        )

    @staticmethod
    def _source_fields(source):
        kind, key, body, rendered, _ = source
        fields = {"id": key, "body_sha256": digest(body)}
        if kind == "memory":
            fields["rendered_sha256"] = digest(rendered)
        return fields

    def memory_read(self, key, scope_sha256, fact_source):
        ground = self._ground_sources.get(("memory", key))
        if ground is None:
            return  # Seeding and unrelated reads cannot supply Ground provenance.
        row = dict(
            run_id=self.run_id,
            seq=self._next_seq(),
            id=key,
            scope_sha256=scope_sha256,
            body_sha256=None,
            rendered_sha256=None,
        )
        current = None
        if fact_source is not None and fact_source[0] == key:
            _, body, rendered = fact_source
            current = ("memory", key, body.strip(), rendered, ground[4])
            row.update(self._source_fields(current))
        self._current_memory[key] = current
        self.memory_reads.append(row)

    def request(self, protocol, messages):
        entry = {
            "run_id": self.run_id,
            "seq": self._next_seq(),
            "ordinal": len(self.requests) + 1,
            "protocol": protocol,
            "sources": [],
            "state": "prepared",
        }
        self.requests.append(entry)
        for message in messages:
            text = str(message.text)
            meta = message.additional_kwargs
            kind = meta.get("context_source")
            query_tool = isinstance(message, ToolMessage)
            if query_tool:
                candidates = self._tool_sources.get(message.tool_call_id, [])
            elif kind == "retrieval":
                candidates = [self._ground_sources.get(("rag", meta.get("source_id")))]
            elif kind == "memory":
                candidates = []
                for key in meta.get("source_ids", []):
                    current = self._current_memory.get(key)
                    original = self._ground_sources.get(("memory", key))
                    # If stale text is actually present, record it for the audit.
                    candidates.append(current if current and current[3] in text else original)
            else:
                continue
            for source in candidates:
                if source is None:
                    continue
                source_kind, _, body, rendered, retrieval_seq = source
                marker = body if query_tool else rendered
                if marker and marker in text:
                    entry["sources"].append(
                        {
                            "kind": source_kind,
                            **self._source_fields(source),
                            "retrieval_seq": retrieval_seq,
                            "message_sha256": digest(text),
                            "message_tokens_estimate": message_tokens(message),
                            "tool_call_id": message.tool_call_id if query_tool else None,
                        }
                    )
        return entry

    def complete(self, method, protocol, kwargs):
        row = self.request(protocol, kwargs["messages"])
        try:
            result = method(**kwargs)
        except Exception as exc:
            row.update(state="error", error_type=type(exc).__name__)
            raise
        row.update(
            state="returned", usage=result.usage.model_dump(), measure=result.context_measure
        )
        for call in result.tool_calls:
            self.actions.append(
                {
                    "request_ordinal": row["ordinal"],
                    "call_id": call.id,
                    "tool": call.name,
                    "args_sha256": digest(call.arguments),
                }
            )
        return result


def _valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def _valid_hash(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _source_key(source, kind):
    key, body = source.get("id"), source.get("body_sha256")
    if not _valid_id(key) or not _valid_hash(body):
        return None
    if kind == "memory":
        rendered = source.get("rendered_sha256")
        if not _valid_hash(rendered):
            return None
        return key, body, rendered
    return key, body


def consistent_sources(row):
    """Replay the observed order and verify every claimed injected source."""
    events = {}
    for name in ("retrieval", "memory_reads", "tool_events", "requests"):
        records = row.get(name)
        if not isinstance(records, list):
            return False
        previous = 0
        for record in records:
            if not isinstance(record, dict) or record.get("run_id") != row["run_id"]:
                return False
            seq = record.get("seq")
            if type(seq) is not int or seq <= previous or seq in events:
                return False
            events[seq] = name, record
            previous = seq

    hits, reads, called, completed, tool_retrievals = {}, {}, {}, {}, {}
    seen_tool_retrievals = set()
    ground_memory_scopes = {}
    for seq in sorted(events):
        name, record = events[seq]
        if name == "tool_events":
            call, tool = record.get("call_id"), record.get("tool")
            if not _valid_id(call) or tool not in TOOLS.values():
                return False
            if record.get("event") == "called" and call not in called:
                called[call] = tool
            elif (
                record.get("event") == "result"
                and call in called
                and call not in completed
                and called[call] == tool
                and type(record.get("ok")) is bool
            ):
                if record["ok"] and not tool_retrievals.get(call):
                    return False
                completed[call] = record["ok"]
            else:
                return False
        elif name == "retrieval":
            kind, call = record.get("kind"), record.get("call_id")
            if kind not in TOOLS:
                return False
            status = record.get("status")
            if status not in KNOWN_RETRIEVAL_STATUSES or status in ("disabled", "not_attempted"):
                return False
            if record.get("channel") == "tool":
                if not _valid_id(call) or call not in called or call in completed:
                    return False
                if called[call] != TOOLS[kind]:
                    return False
                if call in seen_tool_retrievals:
                    return False
                seen_tool_retrievals.add(call)
            elif record.get("channel") != "ground" or call is not None:
                return False
            if status in DEGRADED:
                sources = record.get("sources")
                if sources is not None and (
                    not isinstance(sources, list)
                    or any(not isinstance(source, dict) for source in sources)
                ):
                    return False
                continue
            sources = record.get("sources")
            candidates = record.get("candidates")
            if (
                not isinstance(sources, list)
                or type(candidates) is not int
                or candidates < 0
                or len(sources) > candidates
            ):
                return False
            keys = [_source_key(s, kind) if isinstance(s, dict) else None for s in sources]
            if None in keys:
                return False
            expected = "ok_hit" if sources else "filtered_empty" if candidates else "ok_empty"
            if status != expected:
                return False
            if (
                kind == "memory"
                and status == "filtered_empty"
                and record.get("below_threshold") != candidates
            ):
                return False
            if record.get("channel") == "tool":
                tool_retrievals[call] = seq
            if status == "ok_hit":
                scope = record.get("scope_sha256")
                if record.get("channel") == "ground" and kind == "memory":
                    if not _valid_id(scope):
                        return False
                    for key in keys:
                        ground_memory_scopes.setdefault(key[0], set()).add(scope)
                hits[seq] = kind, call, scope, set(keys)
        elif name == "memory_reads":
            key = record.get("id")
            read_scope = record.get("scope_sha256")
            if (
                not _valid_id(key)
                or not _valid_id(read_scope)
                or key not in ground_memory_scopes
                or read_scope not in ground_memory_scopes[key]
            ):
                return False
            body, rendered = record.get("body_sha256"), record.get("rendered_sha256")
            if not (
                (body is None and rendered is None) or (_valid_hash(body) and _valid_hash(rendered))
            ):
                return False
            reads[key] = record
        else:
            sources = record.get("sources")
            if not isinstance(sources, list) or record.get("state") not in {"returned", "error"}:
                return False
            for source in sources:
                if not isinstance(source, dict):
                    return False
                ref = source.get("retrieval_seq")
                if type(ref) is not int or ref not in hits or "tool_call_id" not in source:
                    return False
                kind, call, scope, keys = hits[ref]
                key = _source_key(source, kind)
                if source.get("kind") != kind or source["tool_call_id"] != call or key not in keys:
                    return False
                if call is not None and completed.get(call) is not True:
                    return False
                if kind == "memory" and call is None:
                    read = reads.get(key[0])
                    if (
                        read is None
                        or read["seq"] <= ref
                        or read["scope_sha256"] != scope
                        or _source_key(read, kind) != key
                    ):
                        return False
    return not set(called) - set(completed)


class ObservedScript:
    def __init__(self, client, observation):
        self.client = client
        self.observation = observation

    def complete(self, **kwargs):
        return self.observation.complete(self.client.complete, "chat", kwargs)

    def complete_structured(self, **kwargs):
        return self.observation.complete(
            self.client.complete_structured, kwargs["schema_name"], kwargs
        )


class ObservedDeepSeek(DeepSeekClient):
    """Keep the real client's type, tokenizer and budget enforcement."""

    def __init__(self, settings, *, observation, budget):
        if budget is None:
            raise ValueError("EVAL-004 requires a request budget")
        super().__init__(settings, budget=budget)
        self.observation = observation

    def complete(self, **kwargs):
        return self.observation.complete(super().complete, "chat", kwargs)

    def complete_structured(self, **kwargs):
        return self.observation.complete(super().complete_structured, kwargs["schema_name"], kwargs)
