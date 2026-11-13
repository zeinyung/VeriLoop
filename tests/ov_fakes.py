"""OpenViking 的进程内行为模型（测试共享）。

按 0.5.2.1 的真实路由与响应形状建模，包括会踩坑的两处：

* 单文件写 `mode="create"` 被服务端规范化成 `replace`（不是排他创建）；
* `ls` 对不存在的目录返回 `NOT_FOUND`，不是空列表。

生产代码的真实可用性由 `tests/test_memory_openviking_integration.py` 单独验证。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import httpx

from agent.config import Settings
from agent.memory.openviking_backend import OpenVikingMemoryBackend
from agent.memory.openviking_client import OpenVikingClient


class FakeOpenViking:
    """最小 OpenViking HTTP 行为模型：只实现被调用方用到的端点。"""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.write_calls: list[dict[str, Any]] = []
        self.retrieval_calls: list[dict[str, Any]] = []
        self.commit_then_timeout = False
        #: 接下来 N 次写入直接返回 503 且**不落盘**，用于制造可恢复的 retryable。
        self.fail_writes = 0
        #: 断言"写入已经到达"的事件；测试用它把并发交错钉在写入窗口上。
        self.write_started = threading.Event()
        #: 非 None 时写入会阻塞到该事件被 set，用于制造"写到一半被并发操作插入"。
        self.write_gate: threading.Event | None = None
        self.find_status = 200
        self.ls_status = 200
        #: 删除后该 URI 的 read 返回 503（模拟"删完无法确认是否真的消失"）。
        self.fail_read_after_rm = False
        self.removed_by_rm: set[str] = set()
        #: 这些 URI 的 read 直接返回 503（模拟部分读取失败）。
        self.fail_read_uris: set[str] = set()
        #: 非 None 时 commit 会"像原生提取一样"写入该 URI（用于探针的负向用例）。
        self.native_extraction_writes: tuple[str, str] | None = None
        self.native_extraction_tokens = 0
        self.sessions: dict[str, int] = {}
        self.tasks: dict[str, dict[str, Any]] = {}
        #: 为 True 时删除 session 返回 503（模拟清理失败）。
        self.fail_session_delete = False
        #: 为 False 时 commit 不返回 task_id（模拟无法跟踪后台任务）。
        self.commit_returns_task_id = True
        self.reindex_calls: list[str] = []
        self.reindex_status = 200
        self.reindex_result_status = "completed"
        self.write_vector_status: str | None = "complete"
        self.task_seq = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/ready":
            return _ok({"status": "ok", "checks": {"filesystem": "ok"}})
        if path == "/health":
            return _ok({"status": "ok"})
        if path == "/api/v1/fs/ls":
            return self._ls(request)
        if path == "/api/v1/fs" and request.method == "DELETE":
            return self._rm(request)
        if path == "/api/v1/content/read":
            return self._read(request)
        if path == "/api/v1/content/write":
            return self._write(request)
        if path == "/api/v1/content/reindex":
            body = json.loads(request.content or b"{}")
            self.reindex_calls.append(str(body.get("uri")))
            if self.reindex_status != 200:
                return httpx.Response(
                    self.reindex_status, json=_error("UNAVAILABLE", "reindex down")
                )
            return _ok({"uri": body.get("uri"), "status": self.reindex_result_status})
        if path == "/api/v1/search/find":
            return self._find(request)
        if path == "/api/v1/search/search":
            return self._find(request)
        if path == "/api/v1/sessions" and request.method == "POST":
            return self._create_session(request)
        if path.startswith("/api/v1/sessions/"):
            return self._session_action(request, path)
        if path.startswith("/api/v1/tasks/"):
            return self._get_task(path)
        return httpx.Response(404, json=_error("NOT_FOUND", f"no route {path}"))

    # --- session / task（原生提取探针用）----------------------------
    def _create_session(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        session_id = str(body.get("session_id") or f"sess-{len(self.sessions) + 1}")
        self.sessions[session_id] = 0
        return _ok({"session_id": session_id})

    def _session_action(self, request: httpx.Request, path: str) -> httpx.Response:
        rest = path[len("/api/v1/sessions/") :]
        session_id = rest.split("/")[0]
        if session_id not in self.sessions:
            return httpx.Response(404, json=_error("NOT_FOUND", "no session"))
        if rest.endswith("/messages"):
            self.sessions[session_id] += 1
            return _ok({"session_id": session_id, "messages": self.sessions[session_id]})
        if rest.endswith("/commit"):
            self.task_seq += 1
            task_id = f"task-{self.task_seq}"
            result: dict[str, Any] = {
                "memories_extracted": {},
                "session_skills_extracted": 0,
                "memory_extraction": {"skipped": 0, "skipped_operations": []},
                "token_usage": {"llm": {"total_tokens": self.native_extraction_tokens}},
            }
            if self.native_extraction_writes is not None:
                uri, text = self.native_extraction_writes
                self.files[uri] = text
                result["memories_extracted"] = {"identity": 1}
                result["token_usage"] = {"llm": {"total_tokens": 42}}
            self.tasks[task_id] = {"status": "completed", "result": result}
            payload: dict[str, Any] = {"session_id": session_id, "status": "accepted"}
            if self.commit_returns_task_id:
                payload["task_id"] = task_id
            return _ok(payload)
        if request.method == "DELETE":
            if self.fail_session_delete:
                return httpx.Response(
                    503, json=_error("UNAVAILABLE", "session store unavailable")
                )
            self.sessions.pop(session_id, None)
            return _ok({"session_id": session_id, "deleted": True})
        return httpx.Response(404, json=_error("NOT_FOUND", "no session action"))

    def _get_task(self, path: str) -> httpx.Response:
        task_id = path[len("/api/v1/tasks/") :]
        task = self.tasks.get(task_id)
        if task is None:
            return httpx.Response(404, json=_error("NOT_FOUND", "no task"))
        return _ok(dict(task))

    # --- 端点实现 ---------------------------------------------------
    def _ls(self, request: httpx.Request) -> httpx.Response:
        if self.ls_status != 200:
            return httpx.Response(self.ls_status, json=_error("UNAVAILABLE", "ls down"))
        query = _query(request)
        uri = query["uri"]
        recursive = str(query.get("recursive", "false")).lower() == "true"
        prefix = uri.rstrip("/") + "/"
        entries = []
        for stored in sorted(self.files):
            if not stored.startswith(prefix):
                continue
            tail = stored[len(prefix) :]
            if not recursive and "/" in tail:
                continue
            entries.append({"uri": stored, "name": tail, "is_dir": False, "size": 1})
        if not entries:
            return httpx.Response(
                404, json=_error("NOT_FOUND", f"directory not found: {uri}")
            )
        limit = int(query.get("node_limit", "256"))
        offset = int(query.get("offset", "0"))
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": entries[offset : offset + limit],
                "has_more": offset + limit < len(entries),
            },
        )

    def _rm(self, request: httpx.Request) -> httpx.Response:
        uri = _query(request)["uri"]
        existed = self.files.pop(uri, None) is not None
        self.removed_by_rm.add(uri)
        return _ok({"uri": uri, "estimated_deleted_count": 1 if existed else 0})

    def _read(self, request: httpx.Request) -> httpx.Response:
        uri = _query(request)["uri"]
        if uri in self.fail_read_uris:
            return httpx.Response(
                503, json=_error("UNAVAILABLE", "storage temporarily unavailable")
            )
        if self.fail_read_after_rm and uri in self.removed_by_rm:
            # 删除成功但"是否真的消失"无法确认：服务端暂时不可用。
            return httpx.Response(
                503, json=_error("UNAVAILABLE", "storage temporarily unavailable")
            )
        text = self.files.get(uri)
        if text is None:
            return httpx.Response(404, json=_error("NOT_FOUND", f"missing {uri}"))
        return _ok({"content": text, "uri": uri})

    def _write(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.write_calls.append(body)
        uri = str(body["uri"])
        content = str(body["content"])
        self.write_started.set()
        if self.write_gate is not None:
            # 测试用：把写入暂停在落盘前，制造"审批写到一半、并发拒绝插入"的窗口。
            self.write_gate.wait(timeout=10)
        if self.fail_writes > 0:
            # 服务端暂时不可用：正文没有落盘，客户端应判为 retryable。
            self.fail_writes -= 1
            return httpx.Response(
                503, json=_error("UNAVAILABLE", "storage temporarily unavailable")
            )
        # 0.5.2.1 的单文件写把 mode=create 规范化为 replace，这里如实模仿。
        self.files[uri] = content
        self.task_seq += 1
        if self.commit_then_timeout:
            return httpx.Response(
                504, json=_error("DEADLINE_EXCEEDED", "queue processing timed out")
            )
        result: dict[str, Any] = {
            "uri": uri,
            "task_id": f"task-{self.task_seq}",
            "semantic_status": "skipped",
        }
        if self.write_vector_status is not None:
            result["vector_status"] = self.write_vector_status
        return _ok(result)

    def _find(self, request: httpx.Request) -> httpx.Response:
        if self.find_status != 200:
            return httpx.Response(
                self.find_status, json=_error("UNAVAILABLE", "find down")
            )
        body = json.loads(request.content or b"{}")
        self.retrieval_calls.append(body)
        targets = body.get("target_uri") or []
        if isinstance(targets, str):
            targets = [targets]
        query = str(body.get("query") or "").lower()
        hits = []
        for uri, text in self.files.items():
            if not uri.endswith(".md"):
                continue
            if not any(uri.startswith(str(target).rstrip("/") + "/") for target in targets):
                continue
            haystack = text.lower()
            score = sum(1.0 for token in query.split() if token in haystack)
            if score:
                hits.append(
                    {"uri": uri, "score": score, "context_type": "memory", "level": 2}
                )
        hits.sort(key=lambda item: item["score"], reverse=True)
        limit = int(body.get("limit") or 10)
        return _ok(
            {
                "memories": hits[:limit],
                "resources": [],
                "skills": [],
                "total": min(len(hits), limit),
            }
        )


def _query(request: httpx.Request) -> dict[str, str]:
    parsed = parse_qs(urlsplit(str(request.url)).query)
    return {key: unquote(values[0]) for key, values in parsed.items()}


def _ok(result: Any) -> httpx.Response:
    return httpx.Response(200, json={"status": "ok", "result": result})


def _error(code: str, message: str) -> dict[str, Any]:
    return {"status": "error", "error": {"code": code, "message": message}}


def make_settings(tmp_path: Path, *, project: str = "aca-test-project") -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="",
        workspace_root=tmp_path / "ws",
        trace_dir=tmp_path / "traces",
        embedding_provider="hashing",
        embedding_dim=256,
        memory_project=project,
        openviking_url="http://ov.test",
        openviking_api_key="test-key",
        memory_state_path=tmp_path / "memory-openviking.sqlite3",
    )


def make_store(settings: Settings, fake: FakeOpenViking) -> OpenVikingMemoryBackend:
    client = OpenVikingClient(
        settings.openviking_url,
        api_key=settings.openviking_api_key,
        timeout=5.0,
        transport=httpx.MockTransport(fake.handler),
    )
    return OpenVikingMemoryBackend(settings, client=client)


def run_concurrently(workers: list[Any], *, timeout: float = 30.0) -> list[Any]:
    """用屏障让所有调用真正重叠，再按输入顺序收集返回值。"""
    import threading

    barrier = threading.Barrier(len(workers))
    results: list[Any] = [None] * len(workers)

    def wrap(index: int, work: Any) -> None:
        barrier.wait()
        results[index] = work()

    threads = [
        threading.Thread(target=wrap, args=(index, work), daemon=True)
        for index, work in enumerate(workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=timeout)
    return results
