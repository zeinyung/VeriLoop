"""R2-3 发布门探针：验证 `memory.extraction_enabled=false` 在运行时阻止原生提取。

这是**发布门**，不是配置检查：脚本在真实 OpenViking 上创建一个隔离 session，加入一段
"很容易被提取为长期记忆"的消息，调用该版本真实支持的 `commit` 入口，等后台提取任务
到终态，然后逐条比较**该用户完整 memory 根目录**的 URI 与内容摘要。

观测范围刻意覆盖 `viking://~/memories` 整棵树（**不是**应用自有的
`viking://~/memories/aca` 子树）：固定版本的原生提取会写 `identity.md`、`soul.md`
等 memory 根目录文件，只看应用子树会漏掉它们。

判定规则（三者同时满足才判 passed）：

1. 服务端**实际加载**的配置里 `memory.extraction_enabled=false`（由 `--ov-conf` 读回）；
2. `commit` 成功返回，且后台任务到达终态（超时不算完成）；
3. 调用前后完整 memory 根**没有新增、删除或修改**，且两次快照都是**完整观测**。

观测完整性优先于结论：只有明确的"目录不存在"才算空目录；鉴权失败、服务不可达、
节点上限截断、目录读取失败、文件读取失败一律判 `blocked` 并以**非零码退出**，
绝不把"没看到"当成"没变化"。

用法（凭据只从环境读，不要放进命令行）：

    export ACA_OPENVIKING_URL=http://127.0.0.1:1933
    export ACA_OPENVIKING_API_KEY=<用户级 key>
    python scripts/probe_native_extraction.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.memory.openviking_client import (  # noqa: E402
    OPENVIKING_PINNED_VERSION,
    OpenVikingClient,
    OpenVikingError,
    OpenVikingNotFound,
)

EVIDENCE = REPO_ROOT / "evidence" / "openviking" / "remediation-r2-runtime.json"

#: OpenViking 原生 memory 根：必须覆盖整棵树，不能用应用事实子树代替。
SNAPSHOT_ROOT = "viking://~/memories"

#: 这句话故意包含"长期记忆"特征，若原生提取开启，应当被抽成事实。
PROBE_MESSAGE = (
    "请记住一个长期约定：本项目统一使用 pytest -q 运行单元测试，"
    "并且在提交前必须运行 ruff check。这是跨会话都要遵守的规则。"
)


@dataclass
class Snapshot:
    """memory 根目录的脱敏快照：只留 URI、类型、大小与内容摘要。"""

    root: str
    entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    complete: bool = True
    error: str | None = None

    @property
    def count(self) -> int:
        return len(self.entries)

    def diff(self, other: Snapshot) -> dict[str, list[str]]:
        before, after = set(self.entries), set(other.entries)
        changed = sorted(
            uri
            for uri in before & after
            if self.entries[uri].get("sha256") != other.entries[uri].get("sha256")
        )
        return {
            "added": sorted(after - before),
            "removed": sorted(before - after),
            "modified": changed,
        }


def _snapshot(
    client: OpenVikingClient, root: str, *, node_limit: int = 5_000
) -> Snapshot:
    """完整遍历 `root`；无法证明完整时返回 `complete=False` 并带上原因。"""
    try:
        entries = client.ls(root, recursive=True, node_limit=node_limit)
    except OpenVikingNotFound:
        # 只有明确的 not-found 才有资格被当成空目录。
        return Snapshot(root=root, entries={}, complete=True)
    except OpenVikingError as exc:
        return Snapshot(
            root=root,
            complete=False,
            error=f"ls failed: {type(exc).__name__}: {exc}"[:300],
        )

    if len(entries) >= node_limit:
        return Snapshot(
            root=root,
            complete=False,
            error=f"ls truncated at node_limit={node_limit}",
        )

    snapshot = Snapshot(root=root)
    for entry in entries:
        if entry.is_dir:
            continue
        try:
            text = client.read(entry.uri)
        except OpenVikingNotFound:
            return Snapshot(
                root=root,
                complete=False,
                error=f"entry vanished during snapshot: {entry.uri}"[:300],
            )
        except OpenVikingError as exc:
            return Snapshot(
                root=root,
                complete=False,
                error=f"read failed: {entry.uri}: {type(exc).__name__}: {exc}"[:300],
            )
        snapshot.entries[entry.uri] = {
            "kind": "file",
            "size": len(text),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    return snapshot


def _wait_task(
    client: OpenVikingClient, task_id: str, *, timeout_s: float = 60.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = client.get_task(task_id)
        status = str(last.get("status") or "").lower()
        if status in {"completed", "done", "failed", "cancelled", "blocked", "error"}:
            return last
        time.sleep(1.0)
    last = dict(last)
    last["status"] = last.get("status") or "timeout"
    last["timed_out"] = True
    return last


def _task_summary(task: dict[str, Any]) -> dict[str, Any]:
    """只留计数与短码，避免把正文写进证据。"""
    raw_result = task.get("result")
    result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
    raw_usage = result.get("token_usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    raw_llm = usage.get("llm")
    llm: dict[str, Any] = raw_llm if isinstance(raw_llm, dict) else {}
    extraction = result.get("memory_extraction")
    return {
        "task_status": task.get("status"),
        "task_stage": task.get("stage"),
        "task_error": str(task.get("error"))[:200] if task.get("error") else None,
        "memories_extracted": result.get("memories_extracted"),
        "memory_extraction_skipped": (
            extraction.get("skipped") if isinstance(extraction, dict) else None
        ),
        "llm_total_tokens": llm.get("total_tokens"),
    }


def _read_extraction_enabled(conf_path: str | None) -> tuple[bool | None, str | None]:
    if not conf_path:
        return None, None
    path = Path(conf_path)
    if not path.is_file():
        return None, f"config not found: {conf_path}"
    try:
        conf = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"config unreadable: {exc}"
    value = (conf.get("memory") or {}).get("extraction_enabled")
    return (value if isinstance(value, bool) else None), None


def evaluate(probe: dict[str, Any]) -> tuple[str, str | None]:
    """按验收标准给出 status 与 blocked_reason（纯函数，便于单测）。"""
    if probe.get("blocked_reason"):
        return "blocked", str(probe["blocked_reason"])
    if not probe.get("snapshot_complete"):
        return "blocked", "memory root snapshot incomplete: " + str(
            probe.get("observation_errors")
        )
    if probe.get("configured_extraction_enabled") is not False:
        return "blocked", (
            "configured extraction_enabled is not false: "
            f"{probe.get('configured_extraction_enabled')!r}"
        )
    task_status = str(probe.get("task_status") or "")
    # 只有真正到达终态、且没有被超时打断才算完成；`no_task_id` 与 `running`
    # 都无法证明后台副作用已结束，一律 blocked。
    if not probe.get("request_completed") or task_status not in {"completed", "done"}:
        return "blocked", (
            "commit/task did not reach a completed state: "
            f"status={task_status!r}, error={probe.get('task_error')!r}"
        )
    if probe.get("task_timed_out"):
        return "blocked", "commit task timed out before reaching a terminal state"
    if probe.get("session_created") and probe.get("session_cleaned") is not True:
        # 探针自己创建的 session 不清掉，会污染下一次观测。
        return "blocked", (
            "probe session was not cleaned: " + str(probe.get("session_cleanup_error"))
        )
    if probe.get("changed_uris"):
        return "failed", "native extraction changed memories without approval"
    return "passed", None


def run_probe(
    client: OpenVikingClient,
    *,
    snapshot_root: str,
    extraction_enabled: bool | None,
    timeout_s: float = 60.0,
    run_prefix: str,
) -> dict[str, Any]:
    session_id = f"{run_prefix}-session"
    probe: dict[str, Any] = {
        "interface": (
            "POST /api/v1/sessions + /messages + /commit "
            "(task via GET /api/v1/tasks/{id})"
        ),
        "openviking_version": OPENVIKING_PINNED_VERSION,
        "test_prefix": run_prefix,
        "evidence_type": "real",
        "snapshot_root": snapshot_root,
        "snapshot_complete": False,
        "before_count": 0,
        "after_count": 0,
        "changed_uris": [],
        "request_completed": False,
        "status": "blocked",
        "blocked_reason": None,
        "configured_extraction_enabled": extraction_enabled,
    }

    before = _snapshot(client, snapshot_root)
    probe["before_count"] = before.count
    probe["before_uris"] = sorted(before.entries)
    probe["before_complete"] = before.complete

    session_created = False
    task: dict[str, Any] = {}
    try:
        created = client.create_session(session_id=session_id)
        session_created = True
        probe["session_created"] = bool(created)
        client.add_session_message(session_id, role="user", content=PROBE_MESSAGE)
        commit = client.commit_session(session_id)
        probe["commit_accepted"] = True
        task_id = commit.get("task_id") or commit.get("id")
        probe["task_id_present"] = bool(task_id)
        if task_id:
            task = _wait_task(client, str(task_id), timeout_s=timeout_s)
            probe["task_timed_out"] = bool(task.get("timed_out"))
        else:
            task = {"status": "no_task_id"}
        probe["request_completed"] = True
    except OpenVikingError as exc:
        probe["blocked_reason"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        after = _snapshot(client, snapshot_root)
        probe["after_count"] = after.count
        probe["after_uris"] = sorted(after.entries)
        probe["after_complete"] = after.complete
        diff = before.diff(after)
        probe["changed_uris"] = diff["added"] + diff["removed"] + diff["modified"]
        probe["diff"] = diff
        probe["snapshot_complete"] = before.complete and after.complete
        errors = [
            f"before: {before.error}" if before.error else None,
            f"after: {after.error}" if after.error else None,
        ]
        probe["observation_errors"] = [item for item in errors if item]
        probe.update(_task_summary(task))
        if session_created:
            try:
                deleted = client.delete_session(session_id)
                probe["session_cleaned"] = bool(deleted.get("deleted", True))
                if not probe["session_cleaned"]:
                    probe["session_cleanup_error"] = "delete_session reported deleted=false"
            except OpenVikingError as exc:
                probe["session_cleaned"] = False
                probe["session_cleanup_error"] = str(exc)[:200]

    status, reason = evaluate(probe)
    probe["status"] = status
    probe["blocked_reason"] = reason
    return probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default=os.environ.get("ACA_OPENVIKING_URL", "http://127.0.0.1:1933")
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ACA_OPENVIKING_API_KEY", ""),
        help="仅兼容用途；R2 流程一律通过 ACA_OPENVIKING_API_KEY 环境变量注入",
    )
    parser.add_argument(
        "--ov-conf",
        default=os.environ.get(
            "ACA_OPENVIKING_CONF",
            str(
                Path(os.environ.get("LOCALAPPDATA", "~"))
                / "aca-openviking"
                / "data"
                / "ov.conf"
            ),
        ),
        help="服务端实际加载的 ov.conf（用于读回 memory.extraction_enabled）",
    )
    parser.add_argument("--snapshot-root", default=SNAPSHOT_ROOT)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--evidence", default=str(EVIDENCE))
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "need ACA_OPENVIKING_API_KEY in environment (user-level key, not root)"
        )

    run_prefix = f"r2-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{os.urandom(3).hex()}"
    client = OpenVikingClient(args.url, api_key=args.api_key, timeout=60.0)
    extraction_enabled, conf_error = _read_extraction_enabled(args.ov_conf)
    try:
        probe = run_probe(
            client,
            snapshot_root=args.snapshot_root,
            extraction_enabled=extraction_enabled,
            timeout_s=args.timeout,
            run_prefix=run_prefix,
        )
    finally:
        client.close()

    if conf_error:
        probe["status"] = "blocked"
        probe["blocked_reason"] = conf_error

    _merge_evidence(Path(args.evidence), {"native_extraction_probe": probe})
    print(json.dumps(probe, ensure_ascii=False, indent=2))
    return 0 if probe["status"] == "passed" else 1


def _merge_evidence(path: Path, patch: dict[str, Any]) -> None:
    payload: dict[str, Any] = {}
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            payload = {}
    payload.update(patch)
    payload["updated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
