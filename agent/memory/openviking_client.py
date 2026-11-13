"""OpenViking HTTP 客户端。

本模块是项目里唯一允许直接触达 OpenViking 网络端点的位置：Agent、CLI、API 只能经由
`agent.memory.openviking_backend` 使用它。端点、请求体与响应字段按 **OpenViking 0.5.2.1**
（镜像 `ghcr.io/volcengine/openviking:v0.5.2.1`）的服务端路由逐个核对：

| 用途 | 方法与路径 | 依据 |
|---|---|---|
| 就绪 | `GET /ready` | `openviking/server/routers/system.py` |
| 列举 | `GET /api/v1/fs/ls` | `openviking/server/routers/filesystem.py` |
| 删除 | `DELETE /api/v1/fs` | 同上（`rm` 为幂等删除） |
| 读正文 | `GET /api/v1/content/read` | `openviking/server/routers/content.py` |
| 写正文 | `POST /api/v1/content/write` | 同上 |
| 重建索引 | `POST /api/v1/content/reindex` | 同上 |
| 简单检索 | `POST /api/v1/search/find` | `openviking/server/routers/search.py` |
| 可重排检索 | `POST /api/v1/search/search` (`mode=list`) | 同上 |

`write(mode="create")` 在 0.5.2.1 的服务端会被规范化成 `replace`（`content_write.py`
中 `response_mode = mode; if mode == "create": mode = "replace"`），因此 **不能用它表达
排他创建**；本客户端只把 `mode` 原样传给服务端，绝不据它假设原子性。

失败一律抛 `OpenVikingError` 的子类，调用方据此产生 `retryable` 或 `rejected` 结果，
不会把后端故障伪装成“没有记忆”。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

log = logging.getLogger(__name__)

#: 探针与集成测试使用的固定服务端版本；升级前必须重跑 scripts/probe_openviking.py。
OPENVIKING_PINNED_VERSION = "0.5.2.1"
OPENVIKING_PINNED_IMAGE = f"ghcr.io/volcengine/openviking:v{OPENVIKING_PINNED_VERSION}"

WriteMode = Literal["replace", "append", "create"]

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_CODES = frozenset(
    {
        "DEADLINE_EXCEEDED",
        "UNAVAILABLE",
        "RESOURCE_EXHAUSTED",
        "ABORTED",
        "NOT_INITIALIZED",
        "PROCESSING_ERROR",
        "INTERNAL",
    }
)


class OpenVikingError(RuntimeError):
    """OpenViking 调用失败的基类；携带服务端错误码，便于写 Trace。"""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.details = details or {}

    @property
    def retryable(self) -> bool:
        if self.code in _RETRYABLE_CODES:
            return True
        return self.http_status in _RETRYABLE_STATUS

    def error_code(self) -> str:
        """稳定的对外错误码，写进操作结果与 Trace。"""
        if self.code:
            return self.code.lower()
        if self.http_status is not None:
            return f"http_{self.http_status}"
        return "openviking_error"


class OpenVikingUnavailable(OpenVikingError):
    """连接失败、超时或服务未就绪；一律视为可重试。"""

    @property
    def retryable(self) -> bool:
        return True


class OpenVikingNotFound(OpenVikingError):
    """目标 URI 不存在（读取、stat 时）。"""


class OpenVikingConflict(OpenVikingError):
    """服务端报告 `ALREADY_EXISTS`/`CONFLICT`/`FAILED_PRECONDITION`。"""


@dataclass(frozen=True, slots=True)
class WriteResult:
    uri: str
    task_id: str | None = None
    semantic_status: str | None = None
    vector_status: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def index_ready(self) -> bool:
        """Only an explicit successful vector state proves recall readiness."""
        vector_done = {"complete", "completed", "ok"}
        semantic_done = {None, "complete", "completed", "ok", "skipped", "not_supported"}
        return self.vector_status in vector_done and self.semantic_status in semantic_done

    @property
    def index_pending(self) -> bool:
        return not self.index_ready


@dataclass(frozen=True, slots=True)
class ListedEntry:
    uri: str
    name: str
    is_dir: bool
    size: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ListingPage:
    entries: list[ListedEntry]
    has_more: bool


@dataclass(frozen=True, slots=True)
class RetrievedHit:
    uri: str
    score: float
    context_type: str | None = None
    level: int | None = None
    abstract: str | None = None
    overview: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class OpenVikingClient:
    """同步 HTTP 客户端；每个应用进程一个实例。"""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        account: str | None = None,
        user: str | None = None,
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("OpenViking base_url must not be blank")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.account = (account or "").strip() or None
        self.user = (user or "").strip() or None
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers=self._headers(),
        )

    # --- 生命周期 ---------------------------------------------------------
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenVikingClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if self.account:
            headers["X-OpenViking-Account"] = self.account
        if self.user:
            headers["X-OpenViking-User"] = self.user
        return headers

    # --- 基础请求 ---------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.request(
                method, path, json=json_body, params=params
            )
        except httpx.TimeoutException as exc:
            raise OpenVikingUnavailable(
                f"OpenViking {method} {path} timed out after {self.timeout}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenVikingUnavailable(
                f"OpenViking {method} {path} is unreachable: {type(exc).__name__}: {exc}"
            ) from exc

        payload = _decode(response)
        if response.status_code >= 400 or payload.get("status") == "error":
            raise _error_for(response, payload, method, path)
        return payload

    # --- 探针用：健康与就绪 ----------------------------------------------
    def ready(self) -> dict[str, Any]:
        return self._request("GET", "/ready").get("result") or {}

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # --- 文件系统 ---------------------------------------------------------
    def ls(
        self,
        uri: str,
        *,
        recursive: bool = False,
        node_limit: int = 256,
        show_all_hidden: bool = True,
    ) -> list[ListedEntry]:
        return self.ls_page(
            uri,
            recursive=recursive,
            node_limit=node_limit,
            show_all_hidden=show_all_hidden,
        ).entries

    def ls_page(
        self,
        uri: str,
        *,
        recursive: bool = False,
        node_limit: int = 256,
        offset: int = 0,
        show_all_hidden: bool = True,
    ) -> ListingPage:
        body = self._request(
            "GET",
            "/api/v1/fs/ls",
            params={
                "uri": uri,
                "recursive": str(recursive).lower(),
                "node_limit": node_limit,
                "offset": offset,
                "output": "original",
                "show_all_hidden": str(show_all_hidden).lower(),
            },
        )
        has_more = body.get("has_more")
        if not isinstance(has_more, bool):
            raise OpenVikingError("OpenViking ls response is missing boolean has_more")
        return ListingPage(
            entries=[_entry(item) for item in _as_list(body.get("result"))],
            has_more=has_more,
        )

    def exists(self, uri: str) -> bool:
        try:
            self.read(uri)
        except OpenVikingNotFound:
            return False
        return True

    def rm(self, uri: str, *, recursive: bool = False) -> dict[str, Any]:
        """删除指定 URI；OpenViking 的 `rm` 对已不存在的地址也返回成功。"""
        body = self._request(
            "DELETE",
            "/api/v1/fs",
            params={"uri": uri, "recursive": str(recursive).lower()},
        )
        return body.get("result") or {}

    # --- 内容 -------------------------------------------------------------
    def read(self, uri: str, *, raw: bool = False) -> str:
        params: dict[str, Any] = {"uri": uri}
        if raw:
            params["raw"] = "true"
        body = self._request("GET", "/api/v1/content/read", params=params)
        return _text_of(body.get("result"))

    def write(
        self,
        uri: str,
        content: str,
        *,
        mode: WriteMode = "replace",
        wait: bool = False,
        processing_mode: str | None = None,
    ) -> WriteResult:
        payload: dict[str, Any] = {
            "uri": uri,
            "content": content,
            "mode": mode,
            "wait": wait,
        }
        if processing_mode is not None:
            payload["processing_mode"] = processing_mode
        body = self._request("POST", "/api/v1/content/write", json_body=payload)
        result = body.get("result") or {}
        return WriteResult(
            uri=str(result.get("uri") or uri),
            task_id=_optional_str(result.get("task_id")),
            semantic_status=_optional_str(result.get("semantic_status")),
            vector_status=_optional_str(result.get("vector_status")),
            raw=dict(result),
        )

    def reindex(self, uri: str) -> dict[str, Any]:
        body = self._request(
            "POST", "/api/v1/content/reindex", json_body={"uri": uri}
        )
        return body.get("result") or {}

    # --- 检索 -------------------------------------------------------------
    def find(
        self,
        query: str,
        *,
        target_uri: str | Iterable[str],
        limit: int = 8,
        context_type: str | None = "memory",
        score_threshold: float | None = None,
        level: int | list[int] | None = None,
    ) -> list[RetrievedHit]:
        payload: dict[str, Any] = {
            "query": query,
            "target_uri": list(target_uri) if not isinstance(target_uri, str) else target_uri,
            "limit": limit,
        }
        if context_type is not None:
            payload["context_type"] = context_type
        if score_threshold is not None:
            payload["score_threshold"] = score_threshold
        if level is not None:
            payload["level"] = level
        body = self._request("POST", "/api/v1/search/find", json_body=payload)
        return _hits(body.get("result"))

    def search_list(
        self,
        query: str,
        *,
        target_uri: str | Iterable[str],
        limit: int = 8,
        context_type: str | None = "memory",
        score_threshold: float | None = None,
        level: int | list[int] | None = None,
    ) -> list[RetrievedHit]:
        """Ranked-hit search; OpenViking reranks only when its server config can do so."""
        payload: dict[str, Any] = {
            "query": query,
            "search_type": "semantic",
            "target_uri": list(target_uri) if not isinstance(target_uri, str) else target_uri,
            "limit": limit,
            "mode": "list",
        }
        if context_type is not None:
            payload["context_type"] = context_type
        if score_threshold is not None:
            payload["score_threshold"] = score_threshold
        if level is not None:
            payload["level"] = level
        body = self._request("POST", "/api/v1/search/search", json_body=payload)
        return _hits(body.get("result"))

    # --- session / task（R2-3 原生提取探针用）-----------------------------
    def create_session(
        self,
        *,
        session_id: str | None = None,
        memory_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`POST /api/v1/sessions`；固定版本的 CreateSessionRequest。"""
        payload: dict[str, Any] = {}
        if session_id is not None:
            payload["session_id"] = session_id
        if memory_policy is not None:
            payload["memory_policy"] = memory_policy
        body = self._request("POST", "/api/v1/sessions", json_body=payload)
        return body.get("result") or {}

    def add_session_message(
        self,
        session_id: str,
        *,
        role: str,
        content: str,
        peer_id: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """`POST /api/v1/sessions/{id}/messages`；简单模式（role + content）。"""
        payload: dict[str, Any] = {"role": role, "content": content}
        if peer_id is not None:
            payload["peer_id"] = peer_id
        if options is not None:
            payload["options"] = options
        body = self._request(
            "POST",
            f"/api/v1/sessions/{session_id}/messages",
            json_body=payload,
        )
        return body.get("result") or {}

    def commit_session(self, session_id: str) -> dict[str, Any]:
        """`POST /api/v1/sessions/{id}/commit`：归档同步完成，提取在后台任务里。"""
        body = self._request(
            "POST", f"/api/v1/sessions/{session_id}/commit", json_body={}
        )
        return body.get("result") or {}

    def get_task(self, task_id: str) -> dict[str, Any]:
        """`GET /api/v1/tasks/{task_id}`：轮询后台提取任务。"""
        body = self._request("GET", f"/api/v1/tasks/{task_id}")
        return body.get("result") or {}

    def delete_session(self, session_id: str) -> dict[str, Any]:
        body = self._request("DELETE", f"/api/v1/sessions/{session_id}")
        return body.get("result") or {}


# --- 响应解析 -------------------------------------------------------------
def _decode(response: httpx.Response) -> dict[str, Any]:
    if not response.content:
        return {}
    try:
        payload = response.json()
    except ValueError:
        return {"status": "error", "error": {"code": None, "message": response.text[:400]}}
    return payload if isinstance(payload, dict) else {}


def _error_for(
    response: httpx.Response, payload: dict[str, Any], method: str, path: str
) -> OpenVikingError:
    error = payload.get("error") or {}
    code = _optional_str(error.get("code"))
    message = str(error.get("message") or response.reason_phrase or "request failed")
    details = error.get("details") if isinstance(error.get("details"), dict) else {}
    text = f"OpenViking {method} {path} failed ({response.status_code}"
    text += f" {code}): {message}" if code else f"): {message}"
    if code == "NOT_FOUND" or response.status_code == 404:
        return OpenVikingNotFound(
            text, code=code, http_status=response.status_code, details=details
        )
    if code in {"ALREADY_EXISTS", "CONFLICT", "FAILED_PRECONDITION", "ABORTED"}:
        return OpenVikingConflict(
            text, code=code, http_status=response.status_code, details=details
        )
    if response.status_code in _RETRYABLE_STATUS or code in _RETRYABLE_CODES:
        return OpenVikingUnavailable(
            text, code=code, http_status=response.status_code, details=details
        )
    return OpenVikingError(text, code=code, http_status=response.status_code, details=details)


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _entry(item: Any) -> ListedEntry:
    raw = item if isinstance(item, dict) else {"uri": str(item)}
    uri = str(raw.get("uri") or raw.get("path") or "")
    name = str(raw.get("name") or uri.rstrip("/").rsplit("/", 1)[-1])
    is_dir = bool(raw.get("is_dir", raw.get("isDir", raw.get("type") == "directory")))
    size_value = raw.get("size")
    size = int(size_value) if isinstance(size_value, (int, float)) else None
    return ListedEntry(uri=uri, name=name, is_dir=is_dir, size=size, raw=dict(raw))


def _text_of(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("content", "text", "data"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
    return ""


def _hits(result: Any) -> list[RetrievedHit]:
    """`find` 的 result 形如 `{memories:[...], resources:[...], skills:[...], total}`。"""
    if not isinstance(result, dict):
        return []
    hits: list[RetrievedHit] = []
    for key in ("memories", "resources", "skills"):
        for item in _as_list(result.get(key)):
            if not isinstance(item, dict):
                continue
            uri = str(item.get("uri") or "")
            if not uri:
                continue
            score_value = item.get("score")
            hits.append(
                RetrievedHit(
                    uri=uri,
                    score=float(score_value) if isinstance(score_value, (int, float)) else 0.0,
                    context_type=_optional_str(item.get("context_type")) or key,
                    level=item.get("level") if isinstance(item.get("level"), int) else None,
                    abstract=_optional_str(item.get("abstract")),
                    overview=_optional_str(item.get("overview")),
                    raw=dict(item),
                )
            )
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits
