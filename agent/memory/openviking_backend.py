"""OpenViking 长期记忆后端。

一条 active 事实的权威正文只存在 OpenViking（`viking://~/memories/aca/...`）。本地 SQLite
只保留幂等操作结果、墓碑和 scope 映射，不保存第二份正文。

这里把两个契约分开实现，避免把旧模型硬塞进新 schema：

* **原生事实 API**（`remember_fact/revise_fact/forget_fact/get_fact/list_facts/
  recall_facts`）：四类 type、三态 status、`expected_version`、`operation_id`，
  结果只有 `done/conflict/retryable/rejected`，`done` 必须通过原 URI 回读核验。
* **旧 `MemoryBackend` 协议**（`add/list/search/update/activate_pending/forget/stats`）：
  让现有 CLI/API/Agent/Governance 调用链继续工作。旧 6 kind 按
  `agent.memory.facts.LEGACY_KIND_RULES` 显式映射到 4 type，并把治理簿记（subject、
  stability、evidence、run_id、candidate_id 等）放进同 scope 下的
  `meta/<id>.json` 边车，`legacy_kind` 原样保留，不做静默字段改名。

并发边界（V1，必须如实声明）：OpenViking 0.5.2.1 的单文件 `write` 没有
`expected_version` 之类的服务端条件写，`mode=create` 会被服务端规范化成 `replace`。
因此本模块只在**本进程/本机持锁**的范围内做版本核对与写后回读；它不是远端原子事务，
也不能约束使用同一凭据的其他客户端。凭据与 URI 写权限必须只授予这个适配器。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeAlias

from filelock import FileLock

from agent.errors import StoreError
from agent.memory.backend import content_hash
from agent.memory.facts import (
    FACT_TYPES,
    LEGACY_KIND_RULES,
    FactSchemaError,
    FactSource,
    FactStatus,
    FactType,
    MemoryFact,
    build_fact,
    fact_uri,
    new_memory_id,
    parse_fact,
    scope_key,
    scope_root,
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
from agent.types import MemoryRecord

log = logging.getLogger(__name__)

OpStatus = Literal["done", "conflict", "retryable", "rejected"]

#: 旧 6 kind → 新 4 type 的在线写入映射（迁移另有 LEGACY_KIND_RULES.requires_review）。
LEGACY_KIND_TO_TYPE: dict[str, FactType] = {
    kind: rule.fact_type for kind, rule in LEGACY_KIND_RULES.items()
}
#: 旧状态 → 新三态；`deleted` 只用于“即将物理删除”，映射成不可注入状态。
LEGACY_STATUS_TO_FACT: dict[str, FactStatus] = {
    "active": "active",
    "pending": "needs_review",
    "needs_review": "needs_review",
    "superseded": "superseded",
    "rejected": "needs_review",
    "expired": "needs_review",
    "archived": "needs_review",
    "deleted": "needs_review",
}
FACT_TO_LEGACY_KIND: dict[str, str] = {
    "user": "preference",
    "feedback": "preference",
    "project": "project_config",
    "reference": "fact",
}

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

    @classmethod
    def user(cls, identity: str) -> FactScope:
        key = scope_key(f"user|{identity}")
        return cls(
            identity=identity,
            key=key,
            scope_id=scope_id_of(project_key=None, user_key=key),
            root_uri=scope_root(project_key=None, user_key=key),
        )

    @classmethod
    def from_legacy(cls, scope: dict[str, Any] | None) -> FactScope:
        """把历史 `{"project": ...}` 作用域转成事实作用域。"""
        project = str((scope or {}).get("project") or "").strip()
        if not project:
            raise ValueError("memory operations require a scope.project")
        reserved = {"project"}
        extras = {
            str(key): str(value)
            for key, value in (scope or {}).items()
            if key not in reserved and value is not None
        }
        return cls.project(project, extras=extras)

    @property
    def facts_root(self) -> str:
        return f"{self.root_uri}/facts"

    @property
    def meta_root(self) -> str:
        return f"{self.root_uri}/meta"

    def fact_uri(self, memory_id: str) -> str:
        return fact_uri(memory_id, project_key=self.key)

    def meta_uri(self, memory_id: str) -> str:
        return f"{self.meta_root}/{memory_id}.json"


@dataclass(frozen=True, slots=True)
class FactProposal:
    """一条待写入的事实提案；LLM/调用方只能提供这些字段。"""

    description: str
    content: str
    fact_type: FactType
    source_kind: str = "user_message"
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
    status: Literal["ok", "index_not_ready", "unavailable"] = "ok"
    detail: str = ""
    dropped: int = 0
    review_signals: tuple[RecallSignal, ...] = ()


#: 类里实现了 `list` 协议方法，会遮蔽内置 `list`；模块级别名让注解仍指向内置类型。
FactList: TypeAlias = list[MemoryFact]
RecordList: TypeAlias = list[MemoryRecord]
ScopeList: TypeAlias = list[FactScope]

class OpenVikingMemoryBackend:
    """实现 `MemoryBackend` 协议，并额外提供原生事实 API。"""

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
        self._state = state or MemoryStateStore(Path(settings.memory_state_path))
        self._thread_lock = threading.RLock()
        self._lock_path = Path(settings.memory_state_path).with_suffix(".lock")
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
    def _operation_scope(self, operation_id: str, scope: FactScope) -> Iterator[None]:
        """固定锁顺序：进程内锁 → operation 锁 → scope 锁。

        顺序必须固定，否则同一 operation 的并发请求会在 scope 锁上互相等待时读到过期
        的 replay 结论。V1 仍然只有本机文件锁，不是分布式锁。
        """
        with self._thread_lock, self._operation_lock(operation_id), self._scope_lock(scope):
            yield

    def _remember_scope(self, scope: FactScope) -> None:
        self._state.remember_scope(scope_id=scope.scope_id, identity=scope.identity)

    def scope_for(self, scope: dict[str, Any] | None) -> FactScope:
        return FactScope.from_legacy(scope)

    def ping(self) -> dict[str, Any]:
        """启动诊断：能力、版本与就绪状态。"""
        return {
            "backend": self.backend,
            "url": self.settings.openviking_url,
            "pinned_version": OPENVIKING_PINNED_VERSION,
            "pinned_image": OPENVIKING_PINNED_IMAGE,
            "ready": self._client.ready(),
        }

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
            uri = self._resolve_tombstone_uri(tombstone.scope_id, tombstone.memory_id)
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
        for scope in self._known_scopes():
            if scope.scope_id == scope_id:
                return scope.fact_uri(memory_id)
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
                    detail="正文已回读核验",
                    index_ready=not written.index_pending if written else None,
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
            return finish(MemoryOpResult(
                    status="done",
                    operation_id=op_id,
                    memory_id=memory_id,
                    version=next_fact.metadata.version,
                    scope_id=scope.scope_id,
                    detail="新版本已回读核验",
                    index_ready=not written.index_pending if written else None,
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
        uri = scope.fact_uri(memory_id)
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
            self._state.add_tombstone(
                memory_id=memory_id,
                scope_id=scope.scope_id,
                operation_id=op_id,
                version=current.metadata.version,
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
            self._drop_sidecar(scope, memory_id)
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
        return self._list_facts(scope, statuses=statuses, limit=limit)

    # --- 召回 ---------------------------------------------------------
    def recall_facts(
        self,
        query: str,
        *,
        scope: FactScope,
        k: int = 4,
        token_budget: int = _DEFAULT_RECALL_TOKENS,
        allow_scan_fallback: bool = True,
        min_score: float | None = None,
        lexical_anchor: bool | None = None,
    ) -> RecallOutcome:
        """`find(target_uri=...)` 取候选，再逐条按 URI 回读并过滤。

        OpenViking 的索引是派生数据：命中不等于事实仍有效，所以每个 hit 都要回读正文，
        再过墓碑、scope、status 与来源有效性。

        `find` 本身**没有相关性阈值**：索引不完整或 embedding 区分度低时，无关查询也会
        拿到 top-k。因此默认要求命中与查询至少有一个关键词/技术实体交集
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
        try:
            hits = self._client.find(
                query,
                target_uri=[scope.facts_root],
                limit=max(k * 3, k),
                context_type="memory",
            )
        except OpenVikingUnavailable as exc:
            if not allow_scan_fallback:
                return RecallOutcome(status="unavailable", detail=str(exc))
            outcome = self._scan_recall(query, scope=scope, k=k, token_budget=token_budget)
            if outcome is not None:
                return outcome
            return RecallOutcome(status="unavailable", detail=str(exc))
        except OpenVikingError as exc:
            return RecallOutcome(status="unavailable", detail=str(exc))

        facts: FactList = []
        dropped = 0
        budget = token_budget
        for hit in hits:
            if threshold and hit.score < threshold:
                dropped += 1
                continue
            if self._memory_id_of(hit.uri) in tombstones:
                dropped += 1
                continue
            try:
                fact = parse_fact(self._client.read(hit.uri), expected_uri=hit.uri)
            except (OpenVikingNotFound, OpenVikingError, FactSchemaError):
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
        if not facts and allow_scan_fallback:
            scanned = self._scan_recall(query, scope=scope, k=k, token_budget=token_budget)
            if scanned is not None and scanned.facts:
                return scanned
        signals = _conflict_signals(facts)
        if not hits:
            return RecallOutcome(
                facts=facts,
                status="index_not_ready" if not facts else "ok",
                detail="find 没有返回命中；索引可能尚未覆盖最新写入",
                dropped=dropped,
                review_signals=signals,
            )
        return RecallOutcome(
            facts=facts, status="ok", dropped=dropped, review_signals=signals
        )

    def _scan_recall(
        self,
        query: str,
        *,
        scope: FactScope,
        k: int,
        token_budget: int,
        max_scan: int | None = None,
    ) -> RecallOutcome | None:
        """`ls/read` + 本地关键词匹配的兜底；仍然只注入 active 且授权的事实。

        设计容量边界是单项目 ≤1000 条，所以兜底按**全量**扫描（可配置上限），否则
        "最新 N 条之外的事实"会永久召回不到。
        """
        scan_limit = max_scan or int(
            getattr(self.settings, "memory_recall_scan_limit", 2_000) or 2_000
        )
        try:
            facts = self._list_facts(
                scope, statuses=["active"], limit=max(k * 20, scan_limit)
            )
        except (OpenVikingError, StoreError):
            return None
        terms = _anchor_terms(query)
        best = terms[0] or terms[1]
        if not best:
            return RecallOutcome(
                facts=[], status="index_not_ready", detail="query 没有可匹配的关键词"
            )
        scored: list[tuple[float, MemoryFact]] = []
        for fact in facts:
            haystack = f"{fact.description}\n{fact.content}\n{fact.why or ''}".lower()
            score = _keyword_score(best, haystack)
            if score > 0:
                scored.append((score, fact))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        picked: FactList = []
        budget = token_budget
        for _, fact in scored:
            cost = _approx_tokens(fact.content) + _approx_tokens(fact.description)
            if cost > budget and picked:
                break
            budget = max(0, budget - cost)
            picked.append(fact)
            if len(picked) >= k:
                break
        return RecallOutcome(
            facts=picked,
            status="index_not_ready",
            detail="语义索引不可用或不完整，本次使用 ls/read + 关键词匹配",
        )

    # --- 旧 MemoryBackend 协议 -----------------------------------------
    def add(
        self,
        text: str,
        *,
        kind: str = "lesson",
        scope: dict[str, Any] | None = None,
        source: str = "tool",
        subject: str | None = None,
        status: str = "active",
        metadata: dict[str, Any] | None = None,
        expires_at: datetime | None = None,
        supersedes_id: str | None = None,
    ) -> str:
        if not text.strip():
            raise StoreError("memory text must not be blank")
        fact_scope = self.scope_for(scope)
        payload = dict(metadata or {})
        idempotency = str(
            payload.get("idempotency_key") or payload.get("candidate_id") or ""
        )
        if idempotency:
            existing = self._find_by_idempotency(fact_scope, idempotency)
            if existing is not None:
                return existing
        proposal = FactProposal(
            description=_describe(text),
            content=text.strip(),
            fact_type=LEGACY_KIND_TO_TYPE.get(kind, "project"),
            source_kind=_source_kind(source),
            source_ref=str(
                payload.get("run_id")
                or payload.get("candidate_id")
                or payload.get("source_ref")
                or "manual"
            ),
        )
        result = self.remember_fact(
            proposal,
            scope=fact_scope,
            status=LEGACY_STATUS_TO_FACT.get(status, "needs_review"),
        )
        if result.status != "done" or result.memory_id is None:
            raise StoreError(
                f"openviking {result.status} while adding memory: "
                f"{result.error_code or 'unknown'} {result.detail}"
            )
        if supersedes_id is not None:
            self.update(supersedes_id, status="superseded")
        self._write_sidecar(
            fact_scope,
            result.memory_id,
            {
                "legacy_kind": kind,
                "kind": kind,
                "legacy_status": status,
                "subject": subject,
                "canonical_subject": payload.get("canonical_subject") or subject,
                "identity_mode": payload.get("identity_mode"),
                "stability": payload.get("stability"),
                "evidence_event_ids": payload.get("evidence_event_ids")
                or payload.get("evidence_ids")
                or [],
                "run_id": payload.get("run_id"),
                "candidate_id": payload.get("candidate_id"),
                "idempotency_key": payload.get("idempotency_key"),
                "gate_decision": payload.get("gate_decision"),
                "gate_reasons": payload.get("gate_reasons"),
                "problem_signature": payload.get("problem_signature"),
                "action": payload.get("action"),
                "outcome": payload.get("outcome"),
                "environment": payload.get("environment"),
                "content_hash": content_hash(text),
                "expires_at": payload.get("expires_at")
                or (expires_at.astimezone(UTC).isoformat(timespec="seconds")
                    if expires_at is not None else None),
                "scope_extras": {
                    key: value
                    for key, value in (scope or {}).items()
                    if key != "project" and value is not None
                },
            },
        )
        return result.memory_id

    def list(
        self,
        *,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 20,
    ) -> RecordList:
        fact_scope = self.scope_for(scope)
        wanted = (
            sorted({LEGACY_STATUS_TO_FACT.get(s, s) for s in statuses})
            if statuses
            else None
        )
        facts = self._list_facts(fact_scope, statuses=wanted, limit=limit)
        return [self._record(fact, fact_scope) for fact in facts][:limit]

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kinds: Sequence[str] | None = None,
        scope: dict[str, Any] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> RecordList:
        fact_scope = self.scope_for(scope)
        outcome = self.recall_facts(
            query, scope=fact_scope, k=max(k * 2, k), allow_scan_fallback=True
        )
        if outcome.status == "unavailable":
            raise StoreError(f"openviking memory recall is unavailable: {outcome.detail}")
        records = [self._record(fact, fact_scope) for fact in outcome.facts]
        wanted = {str(status) for status in statuses} if statuses else {"active"}
        records = [
            record
            for record in records
            if str(record.metadata.get("status", "active")) in wanted
        ]
        if kinds:
            records = [record for record in records if record.kind in kinds]
        return records[:k]

    def update(
        self,
        memory_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        text: str | None = None,
    ) -> bool:
        scope = self._scope_for_memory(memory_id)
        if scope is None:
            return False
        uri = scope.fact_uri(memory_id)
        try:
            current = parse_fact(self._client.read(uri), expected_uri=uri)
        except OpenVikingNotFound:
            return False
        except (OpenVikingError, FactSchemaError) as exc:
            log.warning("openviking update cannot read %s: %s", memory_id, exc)
            return False
        new_status: FactStatus = (
            LEGACY_STATUS_TO_FACT.get(status, "needs_review")
            if status is not None
            else current.metadata.status
        )
        proposal = FactProposal(
            description=current.description,
            content=(text or current.content),
            fact_type=current.metadata.type,
            source_kind=current.metadata.source.kind,
            source_ref=current.metadata.source.ref,
            why=current.why,
            how_to_apply=current.how_to_apply,
        )
        result = self.revise_fact(
            memory_id,
            expected_version=current.metadata.version,
            proposal=proposal,
            scope=scope,
            status=new_status,
        )
        if metadata:
            self._merge_sidecar(scope, memory_id, metadata)
        if result.status != "done":
            log.warning(
                "openviking update %s returned %s (%s)",
                memory_id,
                result.status,
                result.error_code,
            )
            return False
        return True

    def activate_pending(
        self,
        memory_id: str,
        *,
        supersedes_id: str | None,
        evidence_ids: Sequence[str],
    ) -> bool:
        """把 needs_review 候选提升为 active，并（可选）把旧事实置为 superseded。"""
        scope = self._scope_for_memory(memory_id)
        if scope is None:
            return False
        candidate = self.get_fact(memory_id, scope=scope)
        if candidate is None or candidate.metadata.status != "needs_review":
            return False
        previous: MemoryFact | None = None
        if supersedes_id is not None:
            previous = self.get_fact(supersedes_id, scope=scope)
            if previous is None or previous.metadata.status != "active":
                return False
        proposal = FactProposal(
            description=candidate.description,
            content=candidate.content,
            fact_type=candidate.metadata.type,
            source_kind=candidate.metadata.source.kind,
            source_ref=candidate.metadata.source.ref,
            why=candidate.why,
            how_to_apply=candidate.how_to_apply,
        )
        activated = self.revise_fact(
            memory_id,
            expected_version=candidate.metadata.version,
            proposal=proposal,
            scope=scope,
            status="active",
        )
        if activated.status != "done":
            return False
        self._merge_sidecar(
            scope, memory_id, {"evidence_event_ids": list(evidence_ids)}
        )
        if previous is None or supersedes_id is None:
            return True
        superseded = self.revise_fact(
            supersedes_id,
            expected_version=previous.metadata.version,
            proposal=FactProposal(
                description=previous.description,
                content=previous.content,
                fact_type=previous.metadata.type,
                source_kind=previous.metadata.source.kind,
                source_ref=previous.metadata.source.ref,
                why=previous.why,
                how_to_apply=previous.how_to_apply,
            ),
            scope=scope,
            status="superseded",
        )
        if superseded.status == "done":
            return True
        # 旧事实没被替代：把候选退回待复核，和 Mem0 后端一样不伪装原子性。
        self.revise_fact(
            memory_id,
            expected_version=activated.version or candidate.metadata.version + 1,
            proposal=proposal,
            scope=scope,
            status="needs_review",
        )
        raise StoreError(f"cannot supersede active memory {supersedes_id}")

    def forget(self, memory_id: str) -> bool:
        scope = self._scope_for_memory(memory_id)
        if scope is None:
            return False
        result = self.forget_fact(memory_id, scope=scope)
        if result.status != "done":
            log.warning(
                "openviking forget %s returned %s (%s)",
                memory_id,
                result.status,
                result.error_code,
            )
            return False
        return True

    def stats(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        by_type: dict[str, int] = {}
        roots: dict[str, str] = {}
        for scope in self._known_scopes():
            try:
                facts = self._list_facts(scope, statuses=None, limit=1000)
            except (OpenVikingError, StoreError) as exc:
                counts["unavailable"] = counts.get("unavailable", 0) + 1
                roots[scope.scope_id] = f"unavailable: {exc}"
                continue
            for fact in facts:
                counts[fact.metadata.status] = counts.get(fact.metadata.status, 0) + 1
                label = f"{fact.metadata.type}/{fact.metadata.status}"
                by_type[label] = by_type.get(label, 0) + 1
            roots[scope.scope_id] = scope.root_uri
        return {
            "backend": self.backend,
            "count": sum(counts.values()),
            "by_status": counts,
            "by_type": by_type,
            "tombstones": len(self._state.tombstones()),
            "scopes": roots,
            "openviking_version": OPENVIKING_PINNED_VERSION,
        }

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
            source_kind=proposal.source_kind,  # type: ignore[arg-type]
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
            return self._client.write(uri, fact.render(), mode="replace", wait=False), None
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
                self._repair_index_safely(uri)
                return None, None
            return None, exc

    def _repair_index_safely(self, uri: str) -> None:
        try:
            self._client.reindex(uri)
        except OpenVikingError as exc:  # 索引修复失败不影响正文判定
            log.info("openviking reindex of %s failed: %s", uri, exc)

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
        limit: int,
    ) -> FactList:
        tombstones = self._state.tombstoned_ids(scope.scope_id)
        try:
            entries = self._client.ls(scope.facts_root, node_limit=max(limit, 1))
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
            except (OpenVikingNotFound, OpenVikingError, FactSchemaError) as exc:
                log.info("skipping unreadable memory %s: %s", entry.uri, exc)
                continue
            if fact.metadata.scope_id != scope.scope_id:
                continue
            if statuses is not None and fact.metadata.status not in set(statuses):
                continue
            facts.append(fact)
            if len(facts) >= limit:
                break
        facts.sort(key=lambda fact: fact.metadata.updated_at, reverse=True)
        return facts

    def _record(self, fact: MemoryFact, scope: FactScope) -> MemoryRecord:
        sidecar = self._read_sidecar(scope, fact.id)
        metadata: dict[str, Any] = {
            **fact.as_record_metadata(),
            "scope": {"project": scope.identity, **sidecar.get("scope_extras", {})},
            "content_hash": sidecar.get("content_hash") or content_hash(fact.content),
            "use_count": int(sidecar.get("use_count", 0)),
            "last_used_at": sidecar.get("last_used_at"),
        }
        for key in (
            "subject",
            "canonical_subject",
            "identity_mode",
            "stability",
            "evidence_event_ids",
            "evidence_ids",
            "run_id",
            "candidate_id",
            "idempotency_key",
            "gate_decision",
            "gate_reasons",
            "problem_signature",
            "action",
            "outcome",
            "environment",
            "expires_at",
        ):
            if sidecar.get(key) is not None:
                metadata[key] = sidecar[key]
        kind = str(
            sidecar.get("legacy_kind")
            or FACT_TO_LEGACY_KIND.get(fact.metadata.type, "fact")
        )
        return MemoryRecord(
            id=fact.id,
            kind=kind,
            text=fact.content,
            score=0.0,
            created_at=_epoch(fact.metadata.created_at),
            metadata=metadata,
        )

    def _known_scopes(self) -> ScopeList:
        scopes: ScopeList = []
        seen: set[str] = set()
        configured = str(getattr(self.settings, "memory_project", "") or "").strip()
        identities: list[str] = []
        if configured:
            identities.append(configured)
        workspace_root = getattr(self.settings, "workspace_root", None)
        if workspace_root:
            identities.append(os.path.normcase(str(Path(workspace_root).expanduser().resolve())))
        for identity in identities:
            scope = FactScope.project(identity)
            if scope.scope_id not in seen:
                seen.add(scope.scope_id)
                scopes.append(scope)
        return scopes

    def _scope_for_memory(self, memory_id: str) -> FactScope | None:
        """按 ID 找回作用域：先查本地 scope 映射，再退回当前配置的项目作用域。"""
        for scope in self._known_scopes():
            if self._state.is_tombstoned(memory_id):
                continue
            uri = scope.fact_uri(memory_id)
            if self._exists(uri) is True:
                return scope
        return None

    def _find_by_idempotency(self, scope: FactScope, key: str) -> str | None:
        if not key:
            return None
        try:
            entries = self._client.ls(scope.meta_root, node_limit=1000)
        except OpenVikingNotFound:
            # 该 scope 还没有任何边车文件：不存在可复用的幂等结果。
            return None
        for entry in entries:
            if entry.is_dir or not entry.uri.endswith(".json"):
                continue
            try:
                sidecar = json.loads(self._client.read(entry.uri))
            except (OpenVikingError, ValueError):
                continue
            if not isinstance(sidecar, dict):
                continue
            if sidecar.get("idempotency_key") == key or sidecar.get("candidate_id") == key:
                memory_id = self._memory_id_of(entry.uri)
                if not self._state.is_tombstoned(memory_id):
                    return memory_id
        return None

    def _read_sidecar(self, scope: FactScope, memory_id: str) -> dict[str, Any]:
        try:
            raw = self._client.read(scope.meta_uri(memory_id))
        except (OpenVikingError, StoreError):
            return {}
        try:
            value = json.loads(raw)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}

    def _write_sidecar(
        self, scope: FactScope, memory_id: str, payload: dict[str, Any]
    ) -> None:
        """治理簿记写在同 scope 的 meta/ 目录；失败不回滚正文，只记日志。"""
        body = json.dumps(
            {key: value for key, value in payload.items() if value is not None},
            ensure_ascii=False,
            sort_keys=True,
        )
        try:
            self._client.write(scope.meta_uri(memory_id), body, mode="replace", wait=False)
        except OpenVikingError as exc:
            log.warning("cannot persist memory sidecar %s: %s", memory_id, exc)

    def _merge_sidecar(
        self, scope: FactScope, memory_id: str, patch: dict[str, Any]
    ) -> None:
        merged = {**self._read_sidecar(scope, memory_id), **patch}
        self._write_sidecar(scope, memory_id, merged)

    def _drop_sidecar(self, scope: FactScope, memory_id: str) -> None:
        try:
            self._client.rm(scope.meta_uri(memory_id))
        except OpenVikingError as exc:
            log.info("cannot drop memory sidecar %s: %s", memory_id, exc)

    @staticmethod
    def _memory_id_of(uri: str) -> str:
        return uri.rstrip("/").rsplit("/", 1)[-1].removesuffix(".md").removesuffix(".json")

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
def _describe(text: str) -> str:
    """旧协议没有 description；用首句生成可独立判断相关性的描述。"""
    cleaned = " ".join(text.split())
    for separator in ("。", ". ", "\n"):
        head, sep, _ = cleaned.partition(separator)
        if sep and 4 <= len(head) <= 200:
            return head.strip()
    return cleaned[:200]


def _source_kind(source: str) -> str:
    return {
        "user": "user_message",
        "tool": "tool_observation",
        "verified-task": "tool_observation",
    }.get(source, "inference")


def _terms(query: str) -> list[str]:
    raw = [part for part in re.split(r"\s+", query.strip()) if part]
    return [part.lower() for part in raw if len(part) >= 2][:12]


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


def _keyword_score(terms: Sequence[str], haystack: str) -> float:
    lowered = haystack.lower()
    hits = sum(1 for term in terms if term in lowered)
    return hits / max(len(terms), 1)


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


def _epoch(value: str) -> float:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def build_openviking_backend(settings: Any) -> OpenVikingMemoryBackend:
    return OpenVikingMemoryBackend(
        settings,
        client=OpenVikingClient(
            str(settings.openviking_url),
            api_key=str(settings.openviking_api_key),
            account=str(settings.openviking_account or ""),
            user=str(settings.openviking_user or ""),
            timeout=float(settings.memory_request_timeout_s),
        ),
    )


__all__ = [
    "FACT_TYPES",
    "FactProposal",
    "FactScope",
    "LEGACY_KIND_TO_TYPE",
    "LEGACY_STATUS_TO_FACT",
    "MemoryOpResult",
    "OpenVikingMemoryBackend",
    "RecallOutcome",
    "build_openviking_backend",
]


# `FactSource` 与 `MemoryFact` 在类型注释里用到；显式引用避免 linter 误删导入。
_ = (FactSource, OpenVikingConflict)
