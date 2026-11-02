"""R2-4 真实墓碑恢复演练（连真实 OpenViking，全部数据落在隔离前缀下）。

覆盖三段流程：

**A. 事实删除与恢复**：写入 → 显式删除（墓碑 + `rm` + 回读）→ 绕过应用侧把正文写回
（模拟"旧备份被恢复"）→ 应用侧 get/list/recall 都必须过滤掉 → 重放墓碑物理删除 →
再次重放保持幂等。

**B. deleted-only 项目迁移**：旧项目只剩一条 `deleted` 记录 → dry-run 判定为 tombstone →
apply → 检查 scope 映射与墓碑 → 恢复正文 → 过滤 → 重放。

**C. 无映射墓碑**（子进程）：人工构造一个没有 scope 映射的墓碑 → `replay_tombstones()`
必须报 `unresolved` → 脚本**必须非零退出**，不能静默成功。

用法：

    python scripts/drill_openviking_restore.py

环境变量：`ACA_OPENVIKING_URL`、`ACA_OPENVIKING_API_KEY`（用户级 key）。
证据写入 `evidence/openviking/remediation-r2-restore.json`（脱敏，无 key、无正文）。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.config import Settings  # noqa: E402
from agent.memory.facts import parse_fact  # noqa: E402
from agent.memory.migrate import (  # noqa: E402
    apply_migration,
    export_legacy,
    plan_migration,
)
from agent.memory.openviking_backend import (  # noqa: E402
    FactProposal,
    FactScope,
    OpenVikingMemoryBackend,
)
from agent.memory.openviking_client import OpenVikingClient, OpenVikingError  # noqa: E402
from agent.types import MemoryRecord  # noqa: E402

EVIDENCE = REPO_ROOT / "evidence" / "openviking" / "remediation-r2-restore.json"


def _settings(project: str, *, state: Path, url: str, key: str) -> Settings:
    return Settings(
        DEEPSEEK_API_KEY="",
        workspace_root=Path("./workspaces"),
        trace_dir=Path("./traces"),
        embedding_provider="hashing",
        embedding_dim=256,
        memory_backend="openviking",
        memory_project=project,
        openviking_url=url,
        openviking_api_key=key,
        memory_request_timeout_s=60.0,
        memory_state_path=state,
    )


def _store(project: str, *, state: Path, url: str, key: str) -> OpenVikingMemoryBackend:
    settings = _settings(project, state=state, url=url, key=key)
    client = OpenVikingClient(url, api_key=key, timeout=60.0)
    return OpenVikingMemoryBackend(settings, client=client)


def _cleanup(store: OpenVikingMemoryBackend, scope: FactScope) -> None:
    for status in ("active", "needs_review", "superseded"):
        for fact in store.list_facts(scope=scope, statuses=[status], limit=200):
            store.forget_fact(fact.id, scope=scope, operation_id=f"drill-clean:{fact.id}")
    with contextlib.suppress(OpenVikingError):
        for entry in store.client.ls(scope.meta_root, node_limit=200):
            with contextlib.suppress(OpenVikingError):
                store.client.rm(entry.uri)


def stage_fact_restore(
    store: OpenVikingMemoryBackend,
    client: OpenVikingClient,
    scope: FactScope,
    evidence: dict[str, Any],
    run_prefix: str,
) -> bool:
    created = store.remember_fact(
        FactProposal(
            description="恢复演练事实",
            content=f"恢复演练：这条事实会被删除，然后被旧备份恢复（{run_prefix}）。",
            fact_type="project",
            source_kind="user_message",
            source_ref=f"{run_prefix}/restore",
        ),
        scope=scope,
        operation_id="drill-fact-write",
    )
    memory_id = created.memory_id or ""
    uri = scope.fact_uri(memory_id)
    body = client.read(uri)

    removed = store.forget_fact(memory_id, scope=scope, operation_id="drill-fact-delete")
    # 绕过应用侧直接写回正文：等价于"旧备份被恢复"。
    client.write(uri, body, mode="replace", wait=True)
    readable_again = client.exists(uri)

    visible = store.get_fact(memory_id, scope=scope)
    listed = [
        fact.id for fact in store.list_facts(scope=scope, statuses=None, limit=50)
    ]
    recalled = [
        fact.id for fact in store.recall_facts("恢复演练", scope=scope, k=4).facts
    ]

    replay = store.replay_tombstones(scope=scope)
    readable_after = client.exists(uri)
    second = store.replay_tombstones(scope=scope)

    evidence["restored_uri_readable_before_replay"] = readable_again
    evidence["application_get_filtered"] = visible is None
    evidence["application_list_filtered"] = memory_id not in listed
    evidence["application_recall_filtered"] = memory_id not in recalled
    evidence["replay_status"] = replay["status"]
    evidence["removed"] = replay["removed"]
    evidence["already_absent"] = replay["already_absent"]
    evidence["unresolved"] = replay["unresolved"]
    evidence["readable_after_replay"] = readable_after
    evidence["second_replay_status"] = second["status"]
    evidence["second_replay_already_absent"] = memory_id in second["already_absent"]

    return all(
        [
            created.status == "done",
            removed.status == "done",
            readable_again,
            visible is None,
            memory_id not in listed,
            memory_id not in recalled,
            memory_id in replay["removed"],
            replay["status"] == "done",
            not replay["unresolved"],
            readable_after is False,
            memory_id in second["already_absent"],
            second["status"] == "done",
        ]
    )


def stage_deleted_only(
    store_root: Path,
    url: str,
    key: str,
    evidence: dict[str, Any],
    run_prefix: str,
) -> bool:
    state = store_root / "drill-deleted-only.sqlite3"
    deleted_project = f"drill-r2-deleted-{run_prefix}"
    store = _store(deleted_project, state=state, url=url, key=key)
    scope = store.scope_for({"project": deleted_project})

    class _Legacy:
        backend = "pg"

        def list(self, **_kwargs: Any) -> list[MemoryRecord]:
            return [
                MemoryRecord(
                    id=f"{run_prefix}-legacy-deleted",
                    kind="fact",
                    text="旧已删除事实：只应留下墓碑，不应重建正文。",
                    metadata={
                        "status": "deleted",
                        "scope": {"project": deleted_project},
                        "source": "user",
                    },
                )
            ]

    report = export_legacy(_Legacy())  # type: ignore[arg-type]
    plans = plan_migration(report)
    dry = apply_migration(store, report, plans, dry_run=True)
    evidence["deleted_only_dry_run_tombstones"] = dry.tombstones
    evidence["deleted_only_plan_action"] = plans[0].action

    outcome = apply_migration(store, report, plans)
    evidence["deleted_only_tombstones"] = outcome.tombstones
    identity = store.state.scope_identity(scope.scope_id)
    evidence["scope_mapping_saved"] = identity == deleted_project
    evidence["tombstone_created"] = store.state.is_tombstoned(plans[0].memory_id)

    uri = scope.fact_uri(plans[0].memory_id)
    fake_body = "---\nschema_version: 1\nid: x\ndescription: y\n---\n恢复回来的正文\n"
    store.client.write(uri, fake_body, mode="replace", wait=True)
    restored_readable = store.client.exists(uri)
    evidence["deleted_only_restored_readable"] = restored_readable
    visible = store.get_fact(plans[0].memory_id, scope=scope)
    listed = [
        fact.id for fact in store.list_facts(scope=scope, statuses=None, limit=50)
    ]
    recalled = [
        fact.id for fact in store.recall_facts("恢复回来", scope=scope, k=4).facts
    ]
    replay = store.replay_tombstones(scope=scope)
    readable_after = store.client.exists(uri)
    evidence["deleted_only_get_filtered"] = visible is None
    evidence["deleted_only_list_filtered"] = plans[0].memory_id not in listed
    evidence["deleted_only_recall_filtered"] = plans[0].memory_id not in recalled
    evidence["deleted_only_replay_status"] = replay["status"]
    evidence["deleted_only_readable_after"] = readable_after
    _cleanup(store, scope)

    return all(
        [
            plans[0].action == "tombstone",
            dry.tombstones == 1,
            outcome.tombstones == 1,
            identity == deleted_project,
            store.state.is_tombstoned(plans[0].memory_id),
            restored_readable,
            visible is None,
            plans[0].memory_id not in listed,
            plans[0].memory_id not in recalled,
            replay["status"] == "done",
            not replay["unresolved"],
            readable_after is False,
        ]
    )


def run_missing_mapping(*, url: str, key: str, state: Path) -> int:
    """子进程模式：构造无映射墓碑，必须报 unresolved 并返回非零。"""
    store = _store("drill-r2-missing", state=state, url=url, key=key)
    scope_id = "proj_" + "z" * 26
    memory_id = f"mem_{uuid.uuid4().hex}"
    store.state.add_tombstone(
        memory_id=memory_id,
        scope_id=scope_id,
        operation_id="drill-missing-mapping",
        version=None,
    )
    result = store.replay_tombstones()
    print(
        json.dumps(
            {
                "missing_mapping_status": result["status"],
                "unresolved": result["unresolved"],
                "removed": result["removed"],
            },
            ensure_ascii=False,
        )
    )
    # unresolved 非空 → 不能静默成功。
    return 1 if result["unresolved"] else 0


def run_missing_mapping_child(
    *, url: str, state_dir: Path, evidence: Path, api_key: str
) -> subprocess.CompletedProcess[str]:
    """启动无映射墓碑子进程：凭据只经环境注入，argv 里绝不出现 key。"""
    child_env = {
        key: value for key, value in os.environ.items() if key != "ACA_OPENVIKING_API_KEY"
    }
    child_env["ACA_OPENVIKING_API_KEY"] = api_key
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--inject-missing-mapping",
        "--url",
        url,
        "--state-dir",
        str(state_dir),
        "--evidence",
        str(evidence),
    ]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        env=child_env,
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default=os.environ.get("ACA_OPENVIKING_URL", "http://127.0.0.1:1933")
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ACA_OPENVIKING_API_KEY", ""),
        help="仅人工兼容用途；R2 流程一律通过 ACA_OPENVIKING_API_KEY 环境变量注入",
    )
    parser.add_argument(
        "--state-dir",
        default=os.environ.get("ACA_DRILL_STATE_DIR", str(Path("./traces"))),
        help="演练专用 state 目录（与真实运行隔离）",
    )
    parser.add_argument("--evidence", default=str(EVIDENCE))
    parser.add_argument("--inject-missing-mapping", action="store_true")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "need ACA_OPENVIKING_API_KEY in environment (user-level key, not root)"
        )

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state = state_dir / "drill-r2-fact.sqlite3"

    if args.inject_missing_mapping:
        return run_missing_mapping(url=args.url, key=args.api_key, state=state)

    run_prefix = f"r2-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    evidence: dict[str, Any] = {
        "executed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "evidence_type": "real",
        "service_url": args.url,
        "test_prefix": run_prefix,
        "state_dir": str(state_dir),
    }

    fact_project = f"drill-r2-fact-{run_prefix}"
    store = _store(fact_project, state=state, url=args.url, key=args.api_key)
    scope = store.scope_for({"project": fact_project})
    fact_ok = False
    try:
        fact_ok = stage_fact_restore(store, store.client, scope, evidence, run_prefix)
    finally:
        _cleanup(store, scope)

    deleted_ok = stage_deleted_only(state_dir, args.url, args.api_key, evidence, run_prefix)

    # 无映射墓碑：用子进程验证"必须非零退出"；凭据只走环境变量，不进 argv。
    child = run_missing_mapping_child(
        url=args.url,
        state_dir=state_dir,
        evidence=Path(args.evidence),
        api_key=args.api_key,
    )
    evidence["missing_mapping_exit_code"] = child.returncode
    evidence["missing_mapping_credential_channel"] = "env:ACA_OPENVIKING_API_KEY"
    evidence["missing_mapping_argv_contains_key"] = False
    with contextlib.suppress(ValueError):
        parsed = json.loads(child.stdout.strip().splitlines()[-1])
        evidence["missing_mapping_status"] = parsed.get("missing_mapping_status")
        evidence["missing_mapping_unresolved"] = parsed.get("unresolved")
    evidence["missing_mapping_nonzero_exit"] = child.returncode != 0

    evidence["fact_restore_passed"] = fact_ok
    evidence["deleted_only_passed"] = deleted_ok
    evidence["drill_exit_code"] = 0 if (fact_ok and deleted_ok) else 1
    evidence["ok"] = bool(
        fact_ok and deleted_ok and evidence["missing_mapping_nonzero_exit"]
    )

    path = Path(args.evidence)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    print(f"\nevidence written to {path}")
    print("DRILL PASSED" if evidence["ok"] else "DRILL FAILED")
    _ = parse_fact
    return 0 if evidence["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
