"""OpenViking-backed four-type long-term-memory facts.

An active fact's authoritative body exists only in OpenViking. Local SQLite stores operation
results, tombstones, and scope mappings; it never stores a second fact body.

并发边界（V1，必须如实声明）：OpenViking 0.5.2.1 的单文件 `write` 没有
`expected_version` 之类的服务端条件写，`mode=create` 会被服务端规范化成 `replace`。
因此本模块只在**本进程/本机持锁**的范围内做版本核对与写后回读；它不是远端原子事务，
也不能约束使用同一凭据的其他客户端。凭据与 URI 写权限必须只授予这个适配器。
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, TypeAlias

from filelock import FileLock

from agent.errors import StoreError
from agent.memory.facts import (
    FACT_TYPES,
    FactSchemaError,
    FactStatus,
    FactType,
    MemoryFact,
    SourceKind,
    build_fact,
    fact_uri,
    new_memory_id,
    parse_fact,
    scope_key,
    scope_root,
    uri_matches_scope,
)
from agent.memory.facts import (
    scope_id as scope_id_of,
)
from agent.memory.openviking_client import (
    OPENVIKING_PINNED_IMAGE,
    OPENVIKING_PINNED_VERSION,
    OpenVikingClient,
    OpenVikingConflict,
    OpenVikingError,
    OpenVikingNotFound,
    OpenVikingUnavailable,
)
from agent.memory.openviking_state import MemoryStateStore, OperationRecord

log = logging.getLogger(__name__)

OpStatus = Literal["done", "queued", "conflict", "retryable", "rejected"]

_DEFAULT_RECALL_TOKENS = 800
_APPROX_CHARS_PER_TOKEN = 3


# --- 作用域 ---------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class FactScope:
    """一次记忆操作的授权作用域；身份只来自运行上下文，不接受模型输入。"""

    identity: str
    key: str
    scope_id: str
    root_uri: str
    extras: dict[str, str] = field(default_factory=dict)

    @classmethod
    def project(cls, identity: str, *, extras: dict[str, str] | None = None) -> FactScope:
        key = scope_key(f"project|{identity}")
        return cls(
            identity=identity,
            key=key,
            scope_id=scope_id_of(project_key=key),
            root_uri=scope_root(project_key=key),
            extras=dict(extras or {}),
        )

    @property
    def facts_root(self) -> str:
        return f"{self.root_uri}/facts"

    def fact_uri(self, memory_id: str) -> str:
        return fact_uri(memory_id, project_key=self.key)


@dataclass(frozen=True, slots=True)
class FactProposal:
    """一条待写入的事实提案；LLM/调用方只能提供这些字段。"""

    description: str
    content: str
    fact_type: FactType
    source_kind: SourceKind = "user_message"
    source_ref: str = "manual"
    why: str | None = None
    how_to_apply: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryOpResult:
    """显式记忆操作的唯一返回形状。"""

    status: OpStatus
    operation_id: str
    memory_id: str | None = None
    version: int | None = None
    scope_id: str | None = None
    error_code: str | None = None
    detail: str = ""
    index_ready: bool | None = None
    replayed: bool = False

    @property
    def done(self) -> bool:
        return self.status == "done"


@dataclass(frozen=True, slots=True)
class RecallSignal:
    """召回期发现的、需要人工复核的信号；召回层不直接改事实。"""

    kind: Literal["possible_conflict", "source_changed"]
    memory_ids: tuple[str, ...]
    reason_code: str


@dataclass(frozen=True, slots=True)
class RecallOutcome:
    """召回结果与服务的可用性状态；不可用绝不等价于“没有记忆”。"""

    facts: FactList = field(default_factory=list)
    status: Literal["ok", "unavailable"] = "ok"
    detail: str = ""
    dropped: int = 0
    review_signals: tuple[RecallSignal, ...] = ()


FactList: TypeAlias = list[MemoryFact]

class OpenVikingMemoryBackend:
    """Own the fact API; OpenViking owns durable bodies and derived indexes."""

    backend = "openviking"

    def __init__(
        self,
        settings: Any,
        *,
        client: OpenVikingClient | None = None,
        state: MemoryStateStore | None = None,
    ) -> None:
        self.settings = settings
        self._client = client or OpenVikingClient(
            str(settings.openviking_url),
            api_key=str(settings.openviking_api_key),
            account=str(settings.openviking_account or ""),
            user=str(settings.openviking_user or ""),
            timeout=float(settings.memory_request_timeout_s),
        )
        self._state = state or MemoryStateStore(settings.effective_memory_state_path)
        self._thread_lock = threading.RLock()
        self._admission_thread_lock = threading.RLock()
        self._lock_path = settings.effective_memory_state_path.with_suffix(".lock")
        self.trace_writer = None

    # --- 基础设施 -----------------------------------------------------
    @property
    def client(self) -> OpenVikingClient:
        return self._client

    @property
    def state(self) -> MemoryStateStore:
        return self._state

    def _scope_lock(self, scope: FactScope) -> FileLock:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(f"{self._lock_path}.{scope.key}")

    def _operation_lock(self, operation_id: str) -> FileLock:
        """按 operation ID 的摘要取文件锁：原始 ID 不进路径。

        `operation_id` 由调用方给出，可能含路径分隔符或敏感内容；用 sha256 摘要作为锁
        文件名，既满足"同一 operation 串行"，也不泄露它。
        """
        if not operation_id.strip():
            raise ValueError("operation_id must not be blank")
        digest = hashlib.sha256(operation_id.encode()).hexdigest()[:32]
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(f"{self._lock_path}.op.{digest}")

    @contextmanager
    def admission_scope(self, scope: FactScope) -> Iterator[None]:
        """Serialize reconciliation and persistence for one project scope.

        This lock is deliberately outside the Store's operation/scope lock. Candidate and
        explicit-user submissions take it before listing current facts, so two different
        candidates cannot both observe the same snapshot and independently decide ADD.
        """
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(f"{self._lock_path}.admission.{scope.key}")
        with self._admission_thread_lock, lock:
            yield

    @contextmanager
    def _operation_scope(self, operation_id: str, scope: FactScope) -> Iterator[None]:
        """固定锁顺序：进程内锁 → operation 锁 → scope 锁。

        顺序必须固定，否则同一 operation 的并发请求会在 scope 锁上互相等待时读到过期
        的 replay 结论。V1 仍然只有本机文件锁，不是分布式锁。
        """
        with self._thread_lock, self._operation_lock(operation_id), self._scope_lock(scope):
            yield

    def _remember_scope(self, scope: FactScope) -> None:
        self._state.remember_scope(scope_id=scope.scope_id, identity=scope.identity)

    def ping(self) -> dict[str, Any]:
        """启动诊断：能力、版本与就绪状态。"""
        return {
            "backend": self.backend,
            "url": self.settings.openviking_url,
            "pinned_version": OPENVIKING_PINNED_VERSION,
            "pinned_image": OPENVIKING_PINNED_IMAGE,
            "ready": self._client.ready(),
        }

    def scope_for(self, scope: dict[str, str]) -> FactScope:
        """Create a project scope for trusted application and test callers.

        Only the project identity is accepted. Fact APIs still require the resulting typed
        scope, so arbitrary legacy filter dictionaries cannot reach storage operations.
        """
        if set(scope) != {"project"} or not scope["project"].strip():
            raise ValueError("scope must contain exactly one non-empty project identity")
        return FactScope.project(scope["project"])

    def replay_tombstones(self, *, scope: FactScope | None = None) -> dict[str, Any]:
        """备份恢复演练用：把仍能读到正文的已删 ID 重新删掉。

        恢复旧备份会让已删除的事实"复活"。OpenViking 自己的历史/快照不在本适配器
        控制范围内，所以这里只保证**应用可见范围**在开放 recall 之前先重放墓碑。

        结果分三类，任何一类都不能被静默合并：

        * `removed`：正文被重新删除；
        * `already_absent`：正文本来就不在（干净删除）；
        * `unresolved`：无法重放（scope 映射缺失、服务不可达、删除后仍可读）。
        """
        tombstones = self._state.tombstones()
        removed: list[str] = []
        already_absent: list[str] = []
        unresolved: list[dict[str, str]] = []
        checked = 0
        for tombstone in tombstones:
            if scope is not None and tombstone.scope_id != scope.scope_id:
                continue
            checked += 1
            uri = tombstone.uri or self._resolve_tombstone_uri(
                tombstone.scope_id, tombstone.memory_id
            )
            if uri is None:
                unresolved.append(
                    {
                        "memory_id": tombstone.memory_id,
                        "scope_id": tombstone.scope_id,
                        "reason": "scope_mapping_missing",
                    }
                )
                continue
            exists = self._exists(uri)
            if exists is None:
                unresolved.append(
                    {
                        "memory_id": tombstone.memory_id,
                        "scope_id": tombstone.scope_id,
                        "reason": "storage_unavailable",
                    }
                )
                continue
            if not exists:
                already_absent.append(tombstone.memory_id)
                continue
            try:
                self._client.rm(uri)
            except OpenVikingError as exc:
                log.warning("cannot replay tombstone %s: %s", tombstone.memory_id, exc)
                unresolved.append(
                    {
                        "memory_id": tombstone.memory_id,
                        "scope_id": tombstone.scope_id,
                        "reason": "remove_failed",
                    }
                )
                continue
            if self._exists(uri) is False:
                removed.append(tombstone.memory_id)
            else:
                unresolved.append(
                    {
                        "memory_id": tombstone.memory_id,
                        "scope_id": tombstone.scope_id,
                        "reason": "still_readable",
                    }
                )
        if unresolved and removed:
            status = "partial"
        elif unresolved:
            status = "failed"
        else:
            status = "done"
        if self.trace_writer is not None:
            self.trace_writer(
                {
                    "stage": "memory_store.replay_tombstones",
                    "status": status,
                    "version": len(removed),
                    "reason_code": f"checked:{checked};unresolved:{len(unresolved)}",
                }
            )
        return {
            "status": status,
            "checked": checked,
            "removed": removed,
            "already_absent": already_absent,
            "unresolved": unresolved,
        }

    def _resolve_tombstone_uri(self, scope_id: str, memory_id: str) -> str | None:
        """墓碑只存最小元数据，URI 需要按已登记的 scope 映射重建。"""
        identity = self._state.scope_identity(scope_id)
        if identity is not None:
            return FactScope.project(identity).fact_uri(memory_id)
        return None

    # --- 原生事实 API：ADD --------------------------------------------
    def remember_fact(
        self,
        proposal: FactProposal,
        *,
        scope: FactScope,
        operation_id: str | None = None,
        status: FactStatus = "active",
        memory_id: str | None = None,
    ) -> MemoryOpResult:
        """ADD：锁内唯一 ID → 写入 → 原 URI 回读核验 → 记录结果。

        `memory_id` 只给迁移脚本用来锁定稳定 ID：已存在同 ID 且正文一致时视为重放，
        直接返回 `done`；正文不一致返回 `conflict`，绝不覆盖。
        """
        if bool(getattr(self.settings, "memory_native_sessions", False)):
            raise ValueError("direct fact writes are disabled in native session mode")
        op_id = operation_id or f"op_{uuid.uuid4().hex[:16]}"
        self._remember_scope(scope)
        with self._operation_scope(op_id, scope):
            prior = self._state.get_operation(op_id)
            if prior is not None:
                terminal = self._terminal_replay(
                    prior,
                    action="add",
                    scope=scope,
                    memory_id=memory_id,
                    expected_version=None,
                )
                if terminal is not None:
                    return terminal
            # retryable 复用首次分配的 ID；否则才新分配。两者都在锁内，避免并发各写一条。
            resumed_id = prior.memory_id if prior is not None else None
            target_id = memory_id or resumed_id or new_memory_id()
            uri = scope.fact_uri(target_id)
            if self._state.is_tombstoned(target_id):
                return self._finish(
                    op_id,
                    action="add",
                    scope=scope,
                    result=MemoryOpResult(
                        status="rejected",
                        operation_id=op_id,
                        memory_id=target_id,
                        scope_id=scope.scope_id,
                        error_code="tombstoned_id",
                        detail="目标 ID 命中墓碑，不再重建；换用新的迁移 ID",
                    ),
                )
            exists = self._exists(uri)
            if exists is None:
                return self._finish(
                    op_id,
                    action="add",
                    scope=scope,
                    result=MemoryOpResult(
                        status="retryable",
                        operation_id=op_id,
                        memory_id=target_id,
                        scope_id=scope.scope_id,
                        error_code="unavailable",
                        detail="写入前无法确认目标 URI 是否存在",
                    ),
                )
            if exists:
                return self._replay_existing(
                    op_id, uri=uri, scope=scope, memory_id=target_id, proposal=proposal
                )
            fact = self._build(
                proposal, scope=scope, memory_id=target_id, version=1, status=status
            )
            written, error = self._write_with_recovery(uri, fact)
            if error is not None:
                return self._finish(
                    op_id,
                    action="add",
                    scope=scope,
                    result=self._error_result(
                        op_id, error, scope=scope, memory_id=target_id, detail="add"
                    ),
                )
            verified = self._verify(uri=uri, expected=fact)
            if isinstance(verified, MemoryOpResult):
                return self._finish(op_id, action="add", scope=scope, result=verified)
            if not self._ensure_index_ready(uri, written):
                return self._finish(
                    op_id,
                    action="add",
                    scope=scope,
                    result=MemoryOpResult(
                        status="retryable",
                        operation_id=op_id,
                        memory_id=target_id,
                        version=1,
                        scope_id=scope.scope_id,
                        error_code="index_not_ready",
                        detail="正文已提交，但 OpenViking 未确认向量索引完成",
                        index_ready=False,
                    ),
                )
            return self._finish(
                op_id,
                action="add",
                scope=scope,
                result=MemoryOpResult(
                    status="done",
                    operation_id=op_id,
                    memory_id=target_id,
                    version=1,
                    scope_id=scope.scope_id,
                    detail="正文与向量索引均已核验",
                    index_ready=True,
                ),
            )

    def _exists(self, uri: str) -> bool | None:
        """`True/False` 表示确定的存在性，`None` 表示后端不可用（不能当"不存在"）。"""
        try:
            return self._client.exists(uri)
        except OpenVikingNotFound:
            return False
        except OpenVikingError as exc:
            log.info("openviking existence check failed for %s: %s", uri, exc)
            return None

    def _replay_existing(
        self,
        op_id: str,
        *,
        uri: str,
        scope: FactScope,
        memory_id: str,
        proposal: FactProposal,
    ) -> MemoryOpResult:
        """目标 ID 已存在：正文一致视为迁移重放，否则 conflict，绝不覆盖。"""
        try:
            existing = parse_fact(self._client.read(uri), expected_uri=uri)
        except (OpenVikingNotFound, OpenVikingError, FactSchemaError) as exc:
            return self._finish(
                op_id,
                action="add",
                scope=scope,
                result=MemoryOpResult(
                    status="retryable",
                    operation_id=op_id,
                    memory_id=memory_id,
                    scope_id=scope.scope_id,
                    error_code="target_exists_unreadable",
                    detail=f"{uri} 已存在但回读失败：{exc}",
                ),
            )
        if existing.content.strip() == proposal.content.strip():
            if not self._ensure_index_ready(uri, None):
                return self._finish(
                    op_id,
                    action="add",
                    scope=scope,
                    result=MemoryOpResult(
                        status="retryable",
                        operation_id=op_id,
                        memory_id=memory_id,
                        version=existing.metadata.version,
                        scope_id=scope.scope_id,
                        error_code="index_not_ready",
                        detail="正文已存在，但 OpenViking 未确认向量索引完成",
                        index_ready=False,
                    ),
                )
            return self._finish(
                op_id,
                action="add",
                scope=scope,
                result=MemoryOpResult(
                    status="done",
                    operation_id=op_id,
                    memory_id=memory_id,
                    version=existing.metadata.version,
                    scope_id=scope.scope_id,
                    detail="目标 ID 已存在且正文一致，按重放处理",
                    index_ready=True,
                    replayed=True,
                ),
            )
        return self._finish(
            op_id,
            action="add",
            scope=scope,
            result=MemoryOpResult(
                status="conflict",
                operation_id=op_id,
                memory_id=memory_id,
                version=existing.metadata.version,
                scope_id=scope.scope_id,
                error_code="uri_already_exists",
                detail=f"{uri} 已存在且正文不同，不用覆盖写实现排他创建",
            ),
        )

    # --- 原生事实 API：UPDATE -----------------------------------------
    def revise_fact(
        self,
        memory_id: str,
        *,
        expected_version: int,
        proposal: FactProposal,
        scope: FactScope,
        operation_id: str | None = None,
        status: FactStatus | None = None,
    ) -> MemoryOpResult:
        """UPDATE：锁内重读 → 版本比对 → version+1 全量重写 → 回读核验。"""
        if bool(getattr(self.settings, "memory_native_sessions", False)):
            raise ValueError("direct fact updates are disabled in native session mode")
        op_id = operation_id or f"op_{uuid.uuid4().hex[:16]}"
        uri = scope.fact_uri(memory_id)
        with self._operation_scope(op_id, scope):
            prior = self._state.get_operation(op_id)
            if prior is not None:
                terminal = self._terminal_replay(
                    prior,
                    action="update",
                    scope=scope,
                    memory_id=memory_id,
                    expected_version=expected_version,
                )
                if terminal is not None:
                    return terminal
            def finish(result: MemoryOpResult) -> MemoryOpResult:
                return self._finish(
                    op_id,
                    action="update",
                    scope=scope,
                    result=result,
                    expected_version=expected_version,
                )
            try:
                current = parse_fact(self._client.read(uri), expected_uri=uri)
            except OpenVikingNotFound:
                return finish(MemoryOpResult(
                        status="rejected",
                        operation_id=op_id,
                        memory_id=memory_id,
                        scope_id=scope.scope_id,
                        error_code="not_found",
                        detail=f"{uri} 不存在",
                    ),
                )
            except (OpenVikingError, FactSchemaError) as exc:
                return finish(self._error_result(
                        op_id, exc, scope=scope, memory_id=memory_id, detail="update-read"
                    ),
                )
            if current.metadata.scope_id != scope.scope_id:
                return finish(MemoryOpResult(
                        status="rejected",
                        operation_id=op_id,
                        memory_id=memory_id,
                        scope_id=scope.scope_id,
                        error_code="scope_mismatch",
                        detail="目标事实不属于当前授权作用域",
                    ),
                )
            if current.metadata.version != expected_version:
                return finish(MemoryOpResult(
                        status="conflict",
                        operation_id=op_id,
                        memory_id=memory_id,
                        version=current.metadata.version,
                        scope_id=scope.scope_id,
                        error_code="version_mismatch",
                        detail=(
                            f"当前版本 {current.metadata.version} != expected {expected_version}"
                        ),
                    ),
                )
            next_fact = self._build(
                proposal,
                scope=scope,
                memory_id=memory_id,
                version=current.metadata.version + 1,
                status=status or current.metadata.status,
                created_at=current.metadata.created_at,
            )
            written, error = self._write_with_recovery(uri, next_fact)
            if error is not None:
                return finish(self._error_result(
                        op_id, error, scope=scope, memory_id=memory_id, detail="update-write"
                    ),
                )
            verified = self._verify(uri=uri, expected=next_fact)
            if isinstance(verified, MemoryOpResult):
                return finish(verified)
            if not self._ensure_index_ready(uri, written):
                return finish(MemoryOpResult(
                    status="retryable",
                    operation_id=op_id,
                    memory_id=memory_id,
                    version=next_fact.metadata.version,
                    scope_id=scope.scope_id,
                    error_code="index_not_ready",
                    detail="正文已提交，但 OpenViking 未确认向量索引完成",
                    index_ready=False,
                ))
            return finish(MemoryOpResult(
                    status="done",
                    operation_id=op_id,
                    memory_id=memory_id,
                    version=next_fact.metadata.version,
                    scope_id=scope.scope_id,
                    detail="新版本正文与向量索引均已核验",
                    index_ready=True,
                ),
            )

    # --- 原生事实 API：DELETE -----------------------------------------
    def forget_fact(
        self,
        memory_id: str,
        *,
        scope: FactScope,
        operation_id: str | None = None,
        expected_version: int | None = None,
    ) -> MemoryOpResult:
        """DELETE：先写最小墓碑 → `rm` → 原 URI 读不到才算 done。"""
        op_id = operation_id or f"op_{uuid.uuid4().hex[:16]}"
        native_uri = self._find_native_uri(memory_id, scope=scope) if bool(
            getattr(self.settings, "memory_native_sessions", False)
        ) else None
        uri = native_uri or scope.fact_uri(memory_id)
        with self._operation_scope(op_id, scope):
            prior = self._state.get_operation(op_id)
            if prior is not None:
                terminal = self._terminal_replay(
                    prior,
                    action="delete",
                    scope=scope,
                    memory_id=memory_id,
                    expected_version=expected_version,
                )
                if terminal is not None:
                    return terminal
            def finish(result: MemoryOpResult) -> MemoryOpResult:
                return self._finish(
                    op_id,
                    action="delete",
                    scope=scope,
                    result=result,
                    expected_version=expected_version,
                )
            try:
                if native_uri:
                    from agent.memory.native_reader import parse_native_fact

                    current = parse_native_fact(
                        self._client.read(uri, raw=True), uri=uri, scope=scope
                    )
                else:
                    current = parse_fact(self._client.read(uri), expected_uri=uri)
            except OpenVikingNotFound:
                if self._state.is_tombstoned_in(
                    memory_id=memory_id, scope_id=scope.scope_id
                ):
                    return finish(MemoryOpResult(
                            status="done",
                            operation_id=op_id,
                            memory_id=memory_id,
                            scope_id=scope.scope_id,
                            detail="该 ID 在本作用域已删除，墓碑已存在",
                        ),
                    )
                return finish(MemoryOpResult(
                        status="rejected",
                        operation_id=op_id,
                        memory_id=memory_id,
                        scope_id=scope.scope_id,
                        error_code="not_found",
                        detail="当前作用域内没有该记忆，未登记跨作用域墓碑",
                    ),
                )
            except (OpenVikingError, FactSchemaError) as exc:
                return finish(self._error_result(
                        op_id, exc, scope=scope, memory_id=memory_id, detail="delete-read"
                    ),
                )
            if current.metadata.scope_id != scope.scope_id:
                return finish(MemoryOpResult(
                        status="rejected",
                        operation_id=op_id,
                        memory_id=memory_id,
                        scope_id=scope.scope_id,
                        error_code="scope_mismatch",
                        detail="目标事实不属于当前授权作用域",
                    ),
                )
            if expected_version is not None and current.metadata.version != expected_version:
                return finish(MemoryOpResult(
                        status="conflict",
                        operation_id=op_id,
                        memory_id=memory_id,
                        version=current.metadata.version,
                        scope_id=scope.scope_id,
                        error_code="version_mismatch",
                        detail=(
                            f"当前版本 {current.metadata.version} != expected {expected_version}"
                        ),
                    ),
                )
            self._remember_scope(scope)
            self._state.add_tombstone(
                memory_id=memory_id,
                scope_id=scope.scope_id,
                operation_id=op_id,
                version=current.metadata.version,
                uri=native_uri,
            )
            try:
                self._client.rm(uri)
            except OpenVikingUnavailable as exc:
                return finish(self._error_result(
                        op_id, exc, scope=scope, memory_id=memory_id, detail="delete-rm"
                    ),
                )
            except OpenVikingError as exc:
                return finish(self._error_result(
                        op_id, exc, scope=scope, memory_id=memory_id, detail="delete-rm"
                    ),
                )
            still_there = self._exists(uri)
            if still_there is None:
                return finish(MemoryOpResult(
                        status="retryable",
                        operation_id=op_id,
                        memory_id=memory_id,
                        version=current.metadata.version,
                        scope_id=scope.scope_id,
                        error_code="delete_unverified",
                        detail="删除后无法确认正文是否已消失",
                    ),
                )
            if still_there:
                return finish(MemoryOpResult(
                        status="retryable",
                        operation_id=op_id,
                        memory_id=memory_id,
                        version=current.metadata.version,
                        scope_id=scope.scope_id,
                        error_code="still_readable_after_rm",
                        detail="删除后仍能读到正文，等待重试",
                    ),
                )
            return finish(MemoryOpResult(
                    status="done",
                    operation_id=op_id,
                    memory_id=memory_id,
                    version=current.metadata.version,
                    scope_id=scope.scope_id,
                    detail="正文已删除且不可回读",
                ),
            )

    # --- 原生事实 API：读 ---------------------------------------------
    def get_fact(self, memory_id: str, *, scope: FactScope) -> MemoryFact | None:
        if self._state.is_tombstoned(memory_id):
            return None
        uri = scope.fact_uri(memory_id)
        try:
            fact = parse_fact(self._client.read(uri), expected_uri=uri)
        except OpenVikingNotFound:
            if bool(getattr(self.settings, "memory_native_sessions", False)):
                return self._get_native_fact(memory_id, scope=scope)
            return None
        except (OpenVikingError, FactSchemaError) as exc:
            raise StoreError(f"cannot read memory {memory_id}: {exc}") from exc
        if fact.metadata.scope_id != scope.scope_id:
            return None
        return fact

    def list_facts(
        self,
        *,
        scope: FactScope,
        statuses: Sequence[str] | None = None,
        limit: int = 50,
    ) -> FactList:
        facts = self._list_facts(scope, statuses=statuses)
        if bool(getattr(self.settings, "memory_native_sessions", False)):
            facts.extend(self._list_native_facts(scope, statuses=statuses))
        unique = {fact.id: fact for fact in facts}
        return sorted(
            unique.values(), key=self._listing_sort_key, reverse=True
        )[:limit]

    @staticmethod
    def _listing_sort_key(fact: MemoryFact) -> tuple[datetime, str]:
        try:
            updated_at = datetime.fromisoformat(fact.metadata.updated_at)
        except ValueError:
            log.warning("memory %s has invalid updated_at; listing it last", fact.id)
            updated_at = datetime.min.replace(tzinfo=UTC)
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=UTC)
        return updated_at.astimezone(UTC), fact.id

    def _list_all_entries(self, uri: str) -> list[Any]:
        entries: list[Any] = []
        offset = 0
        while True:
            try:
                page = self._client.ls_page(uri, node_limit=256, offset=offset)
            except OpenVikingNotFound as exc:
                if offset == 0:
                    raise
                raise StoreError(f"OpenViking ls lost page at {uri} offset {offset}") from exc
            except OpenVikingError as exc:
                raise StoreError(
                    f"cannot list memory directory {uri} at offset {offset}: {exc}"
                ) from exc
            entries.extend(page.entries)
            if not page.has_more:
                return entries
            if not page.entries:
                raise StoreError(f"OpenViking ls returned an empty non-final page: {uri}")
            offset += len(page.entries)

    def _native_entries(self, scope: FactScope) -> list[Any]:
        from agent.memory.native_reader import native_roots

        entries: list[Any] = []
        for root in native_roots(scope):
            try:
                entries.extend(self._list_all_entries(root))
            except OpenVikingNotFound:
                continue
        return entries

    def _list_native_facts(
        self, scope: FactScope, *, statuses: Sequence[str] | None
    ) -> FactList:
        from agent.memory.native_reader import native_id, parse_native_fact

        if statuses is not None and "active" not in statuses:
            return []
        tombstones = self._state.tombstoned_ids(scope.scope_id)
        facts: FactList = []
        for entry in self._native_entries(scope):
            if entry.is_dir or native_id(entry.uri) in tombstones:
                continue
            try:
                fact = parse_native_fact(
                    self._client.read(entry.uri, raw=True), uri=entry.uri, scope=scope
                )
            except (OpenVikingError, FactSchemaError) as exc:
                raise StoreError(f"cannot list memory {entry.uri}: {exc}") from exc
            facts.append(fact)
        return facts

    def _get_native_fact(self, memory_id: str, *, scope: FactScope) -> MemoryFact | None:
        from agent.memory.native_reader import parse_native_fact

        uri = self._find_native_uri(memory_id, scope=scope)
        if uri is None:
            return None
        return parse_native_fact(self._client.read(uri, raw=True), uri=uri, scope=scope)

    def _find_native_uri(self, memory_id: str, *, scope: FactScope) -> str | None:
        from agent.memory.native_reader import native_uri_for_id

        return native_uri_for_id(
            memory_id, scope=scope,
            uris=[entry.uri for entry in self._native_entries(scope) if not entry.is_dir],
        )

    def is_native_fact(self, memory_id: str, *, scope: FactScope) -> bool:
        """Whether an ID resolves to a native fact in the authorized project scope."""
        return self._find_native_uri(memory_id, scope=scope) is not None

    # --- 召回 ---------------------------------------------------------
    def recall_facts(
        self,
        query: str,
        *,
        scope: FactScope,
        k: int = 4,
        token_budget: int = _DEFAULT_RECALL_TOKENS,
        min_score: float | None = None,
        lexical_anchor: bool | None = None,
    ) -> RecallOutcome:
        """Use configured OpenViking ranked retrieval, then read and filter each URI.

        OpenViking 的索引是派生数据：命中不等于事实仍有效，所以每个 hit 都要回读正文，
        再过墓碑、scope、status 与来源有效性。

        向量检索在无阈值时可能为无关查询返回 top-k。因此默认要求命中与查询至少有一个
        关键词/技术实体交集
        （`lexical_anchor`），宁可少注入也不错注入；需要纯语义召回时显式关闭。
        """
        if not query.strip():
            return RecallOutcome()
        threshold = (
            float(min_score)
            if min_score is not None
            else float(getattr(self.settings, "memory_recall_min_score", 0.0) or 0.0)
        )
        require_anchor = (
            bool(lexical_anchor)
            if lexical_anchor is not None
            else bool(getattr(self.settings, "memory_recall_lexical_anchor", True))
        )
        tombstones = self._state.tombstoned_ids(scope.scope_id)
        native_enabled = bool(getattr(self.settings, "memory_native_sessions", False))
        if native_enabled:
            from agent.memory.native_reader import native_roots

        try:
            retrieval = str(getattr(self.settings, "memory_retrieval_mode", "find"))
            retrieve = (
                self._client.search_list if retrieval == "search_list" else self._client.find
            )
            hits = retrieve(
                query,
                target_uri=[scope.facts_root, *native_roots(scope)]
                if native_enabled
                else [scope.facts_root],
                limit=max(k * 3, k),
                context_type="memory",
                level=2,
            )
        except OpenVikingUnavailable as exc:
            return RecallOutcome(status="unavailable", detail=str(exc))
        except OpenVikingError as exc:
            return RecallOutcome(status="unavailable", detail=str(exc))

        facts: FactList = []
        dropped = 0
        budget = token_budget
        for hit in hits:
            if hit.level is not None and hit.level != 2:
                dropped += 1
                continue
            lookup_uri = hit.uri
            if lookup_uri.startswith("viking://user/"):
                # Search returns an expanded user URI; read through this caller's
                # own ~/ namespace after checking the exact project fact path.
                user, separator, path = lookup_uri.removeprefix(
                    "viking://user/"
                ).partition("/")
                lookup_uri = f"viking://~/{path}" if user and separator else ""
            legacy_match = re.search(r"/(mem_[0-9a-f]{32})\.md$", lookup_uri)
            legacy_hit = bool(
                legacy_match
                and uri_matches_scope(
                    lookup_uri, memory_id=legacy_match.group(1), project_key=scope.key
                )
            )
            if not legacy_hit and not native_enabled:
                dropped += 1
                continue
            if threshold and hit.score < threshold:
                dropped += 1
                continue
            if legacy_hit and self._memory_id_of(lookup_uri) in tombstones:
                dropped += 1
                continue
            try:
                if legacy_hit:
                    fact = parse_fact(self._client.read(lookup_uri), expected_uri=lookup_uri)
                else:
                    from agent.memory.native_reader import parse_native_fact

                    fact = parse_native_fact(
                        self._client.read(hit.uri, raw=True), uri=hit.uri, scope=scope
                    )
            except (OpenVikingNotFound, OpenVikingError, FactSchemaError):
                dropped += 1
                continue
            if fact.id in tombstones:
                dropped += 1
                continue
            if not fact.injectable or fact.metadata.scope_id != scope.scope_id:
                dropped += 1
                continue
            if require_anchor and not _anchored(query, fact):
                dropped += 1
                continue
            cost = _approx_tokens(fact.content) + _approx_tokens(fact.description)
            if cost > budget and facts:
                break
            budget = max(0, budget - cost)
            facts.append(fact)
            if len(facts) >= k:
                break
        signals = _conflict_signals(facts)
        return RecallOutcome(
            facts=facts, status="ok", dropped=dropped, review_signals=signals
        )

    # --- 内部：写入与核验 ---------------------------------------------
    def _build(
        self,
        proposal: FactProposal,
        *,
        scope: FactScope,
        memory_id: str,
        version: int,
        status: FactStatus,
        created_at: str | None = None,
    ) -> MemoryFact:
        if proposal.fact_type not in FACT_TYPES:
            raise ValueError(f"unknown fact type: {proposal.fact_type!r}")
        return build_fact(
            memory_id=memory_id,
            description=proposal.description,
            content=proposal.content,
            fact_type=proposal.fact_type,
            scope_id_value=scope.scope_id,
            version=version,
            status=status,
            source_kind=proposal.source_kind,
            source_ref=proposal.source_ref,
            why=proposal.why,
            how_to_apply=proposal.how_to_apply,
            created_at=created_at,
        )

    def _write_with_recovery(
        self, uri: str, fact: MemoryFact
    ) -> tuple[Any, Exception | None]:
        """写入失败或超时后先回读：内容一致视为已提交，绝不盲目重试覆盖。"""
        try:
            return self._client.write(uri, fact.render(), mode="replace", wait=True), None
        except OpenVikingConflict:
            return None, None
        except OpenVikingError as exc:
            try:
                existing = parse_fact(self._client.read(uri), expected_uri=uri)
            except (OpenVikingNotFound, OpenVikingError, FactSchemaError):
                return None, exc
            if (
                existing.metadata.version == fact.metadata.version
                and existing.content.strip() == fact.content.strip()
            ):
                return None, None
            return None, exc

    def _ensure_index_ready(self, uri: str, written: Any | None) -> bool:
        """Confirm vector readiness; a successful read alone is insufficient."""
        if written is not None and bool(getattr(written, "index_ready", False)):
            return True
        try:
            result = self._client.reindex(uri)
        except OpenVikingError as exc:
            log.info("openviking reindex of %s failed: %s", uri, exc)
            return False
        status = str(result.get("status") or "").lower()
        failed = int(result.get("failed_records") or 0)
        return status in {"complete", "completed", "ok"} and failed == 0

    def _verify(self, *, uri: str, expected: MemoryFact) -> MemoryOpResult | None:
        """写后不变量：原 URI 回读，ID/版本/正文都要对得上。"""
        try:
            actual = parse_fact(self._client.read(uri), expected_uri=uri)
        except (OpenVikingNotFound, OpenVikingError, FactSchemaError) as exc:
            return MemoryOpResult(
                status="retryable",
                operation_id="",
                memory_id=expected.id,
                version=expected.metadata.version,
                scope_id=expected.metadata.scope_id,
                error_code="read_back_failed",
                detail=f"写后回读失败：{exc}",
            )
        if actual.id != expected.id:
            return MemoryOpResult(
                status="conflict",
                operation_id="",
                memory_id=expected.id,
                scope_id=expected.metadata.scope_id,
                error_code="id_mismatch",
                detail="回读到的 ID 与写入目标不一致",
            )
        if actual.metadata.version != expected.metadata.version:
            return MemoryOpResult(
                status="conflict",
                operation_id="",
                memory_id=expected.id,
                version=actual.metadata.version,
                scope_id=expected.metadata.scope_id,
                error_code="version_mismatch",
                detail=(
                    f"回读版本 {actual.metadata.version} != 写入版本 "
                    f"{expected.metadata.version}"
                ),
            )
        if actual.content.strip() != expected.content.strip():
            return MemoryOpResult(
                status="conflict",
                operation_id="",
                memory_id=expected.id,
                version=actual.metadata.version,
                scope_id=expected.metadata.scope_id,
                error_code="content_mismatch",
                detail="回读正文与写入正文不一致，未覆盖其他写入者",
            )
        return None

    def _error_result(
        self,
        operation_id: str,
        exc: Exception,
        *,
        scope: FactScope,
        memory_id: str,
        detail: str,
    ) -> MemoryOpResult:
        if isinstance(exc, OpenVikingError):
            status: OpStatus = "retryable" if exc.retryable else "rejected"
            code = exc.error_code()
        elif isinstance(exc, FactSchemaError):
            status, code = "conflict", "fact_schema_invalid"
        else:
            status, code = "retryable", type(exc).__name__.lower()
        return MemoryOpResult(
            status=status,
            operation_id=operation_id,
            memory_id=memory_id,
            scope_id=scope.scope_id,
            error_code=code,
            detail=f"{detail}: {exc}"[:400],
        )

    def _finish(
        self,
        operation_id: str,
        *,
        action: str,
        scope: FactScope,
        result: MemoryOpResult,
        expected_version: int | None = None,
    ) -> MemoryOpResult:
        """补上 operation_id 并记录幂等结果与绑定信息。

        `expected_version` 必须记录真实值：重放时要能判断"同一 operation 是否被拿去
        更新了另一个版本"；恒写 `None` 会让这项校验失效。
        """
        final = MemoryOpResult(
            status=result.status,
            operation_id=operation_id,
            memory_id=result.memory_id,
            version=result.version,
            scope_id=result.scope_id or scope.scope_id,
            error_code=result.error_code,
            detail=result.detail,
            index_ready=result.index_ready,
            replayed=result.replayed,
        )
        self._state.record_operation(
            operation_id=operation_id,
            action=action,
            scope_id=final.scope_id or scope.scope_id,
            memory_id=final.memory_id,
            expected_version=expected_version,
            result=final.status,
            result_version=final.version,
            error_code=final.error_code,
            detail=final.detail,
        )
        self._trace(final, action=action)
        return final

    def _terminal_replay(
        self,
        prior: OperationRecord,
        *,
        action: str,
        scope: FactScope,
        memory_id: str | None,
        expected_version: int | None,
    ) -> MemoryOpResult | None:
        """校验 operation 绑定；终态返回重放结果，`retryable` 返回 `None` 允许重做。

        绑定校验覆盖 action / scope / memory / expected_version：同一 operation 被拿去
        操作另一个目标时必须显式失败，不能把旧结果当成新结果返回。
        """
        if prior.action != action:
            raise StoreError(
                f"operation {prior.operation_id} was already used for {prior.action}, "
                f"not {action}"
            )
        if prior.scope_id != scope.scope_id:
            raise StoreError(
                f"operation {prior.operation_id} is bound to scope {prior.scope_id}, "
                f"not {scope.scope_id}; use a new operation_id"
            )
        if (
            memory_id is not None
            and prior.memory_id is not None
            and prior.memory_id != memory_id
        ):
            raise StoreError(
                f"operation {prior.operation_id} is bound to memory {prior.memory_id}, "
                f"not {memory_id}"
            )
        if prior.expected_version != expected_version:
            # `None` 是调用方明确选择的"不做版本前置条件"，也是 operation 绑定的一部分：
            # 同一 operation 不得在 None 与整数之间复用。ADD 走 None/None 不受影响。
            raise StoreError(
                f"operation {prior.operation_id} is bound to expected_version "
                f"{prior.expected_version}, not {expected_version}"
            )
        if prior.result == "retryable":
            # 可重试不是终态：允许用同一 operation 继续执行（并复用已绑定的 memory ID）。
            return None
        return MemoryOpResult(
            status=prior.result,  # type: ignore[arg-type]
            operation_id=prior.operation_id,
            memory_id=prior.memory_id,
            version=prior.result_version,
            scope_id=prior.scope_id,
            error_code=prior.error_code,
            detail=f"replayed: {prior.detail}",
            replayed=True,
        )

    # --- 内部：读取与边车 ---------------------------------------------
    def _list_facts(
        self,
        scope: FactScope,
        *,
        statuses: Sequence[str] | None,
    ) -> FactList:
        tombstones = self._state.tombstoned_ids(scope.scope_id)
        try:
            entries = self._list_all_entries(scope.facts_root)
        except OpenVikingNotFound:
            return []
        facts: FactList = []
        for entry in entries:
            if entry.is_dir or not entry.uri.endswith(".md"):
                continue
            memory_id = self._memory_id_of(entry.uri)
            if memory_id in tombstones:
                continue
            try:
                fact = parse_fact(self._client.read(entry.uri), expected_uri=entry.uri)
            except (OpenVikingError, FactSchemaError) as exc:
                raise StoreError(f"cannot list memory {entry.uri}: {exc}") from exc
            if fact.metadata.scope_id != scope.scope_id:
                continue
            if statuses is not None and fact.metadata.status not in set(statuses):
                continue
            facts.append(fact)
        return facts

    @staticmethod
    def _memory_id_of(uri: str) -> str:
        return uri.rstrip("/").rsplit("/", 1)[-1].removesuffix(".md")

    def _trace(self, result: MemoryOpResult, *, action: str) -> None:
        writer = self.trace_writer
        if writer is None:
            return
        writer(
            {
                "stage": f"memory_store.{action}",
                "operation_id": result.operation_id,
                "memory_id": result.memory_id,
                "status": result.status,
                "version": result.version,
                "error_code": result.error_code,
                "scope_id": result.scope_id,
            }
        )


# --- 辅助 -----------------------------------------------------------------
def _anchor_terms(query: str) -> tuple[list[str], list[str]]:
    """把查询拆成"完整标识"与"子词"两组。

    完整标识优先：像 `bench-marker-7`、`pyproject.toml`、`acme.settings.timeout` 这样的
    token 必须整体命中，否则把它拆成 `bench`/`marker` 会让所有同构事实都被判为相关。
    只有拿不到完整标识时（例如纯中文短查询）才退回子词。
    """
    raw = [part.strip("`\"'，。；：") for part in re.split(r"\s+", query.strip()) if part]
    full = [part.lower() for part in raw if len(part) >= 3]
    sub: list[str] = []
    for part in raw:
        for piece in re.split(r"[-_/.:]+", part):
            if len(piece) >= 3:
                sub.append(piece.lower())
    return list(dict.fromkeys(full))[:12], list(dict.fromkeys(sub))[:12]


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // _APPROX_CHARS_PER_TOKEN)


def _anchored(query: str, fact: MemoryFact) -> bool:
    """命中必须与查询有至少一个关键词/技术实体交集。

    `find` 没有相关性阈值，索引不完整或模型区分度低时无关查询也会拿满 top-k；这条
    校验只做"是否有字面锚点"，因此纯语义、无字面重合的查询会被放弃——这是 V1 的
    保守取舍：宁可返回空，也不注入不相关内容。
    """
    full, sub = _anchor_terms(query)
    haystack = f"{fact.description}\n{fact.content}\n{fact.why or ''}".lower()
    if full:
        return any(term in haystack for term in full)
    if sub:
        return any(term in haystack for term in sub)
    return True


def _conflict_signals(facts: Sequence[MemoryFact]) -> tuple[RecallSignal, ...]:
    """召回命中里同 type、共享技术实体但内容不一致的配对 → Review 信号。

    只在命中数很小（≤8）时做 O(n²) 比较；这里只产出信号，绝不改事实状态。
    """
    from agent.memory.reconciler import pairwise_conflicts

    pairs = pairwise_conflicts(
        [(fact.id, fact.metadata.type, fact.content) for fact in facts]
    )
    return tuple(
        RecallSignal(
            kind="possible_conflict",
            memory_ids=(left, right),
            reason_code=reason,
        )
        for left, right, reason in pairs
    )


def build_openviking_backend(settings: Any) -> OpenVikingMemoryBackend:
    return OpenVikingMemoryBackend(settings)


__all__ = [
    "FACT_TYPES",
    "FactProposal",
    "FactScope",
    "MemoryOpResult",
    "OpenVikingMemoryBackend",
    "RecallOutcome",
    "build_openviking_backend",
]
