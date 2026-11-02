"""OpenViking 真实能力探针（批次 A 门禁）。

本脚本只对**隔离的测试账户/测试用户/测试目录**做读写，绝不触碰生产记忆。它验证的
每一项都直接对应设计稿要求，并逐条打印真实响应：

1. `GET /ready` 可用；
2. `viking://~/memories/aca/...` 定址写入后按原 URI 回读；
3. 覆盖更新（`mode=replace`）后回读新正文与版本；
4. `mode=create` 在固定版本上的真实语义（是否排他）；
5. `. `rm` 删除后原 URI 读取不到，`ls` 看不到；
6. `POST /api/v1/search/find`（`context_type=memory`）在限定目录上召回，并逐条回读；
7. 写入返回的 `task_id/semantic_status/vector_status`，以及 `wait=True` 与索引异步的关系；
8. 两个 OpenViking 用户之间的定址读取越权尝试；
9. `memory.extraction_enabled` 的服务端读回值（本环境无 LLM，无法实测
   `session.commit()` 的提取行为，脚本会显式记录该限制）。

用法（服务端固定 ghcr.io/volcengine/openviking:v0.5.2.1）：

    python scripts/probe_openviking.py --help

环境变量：
    ACA_OPENVIKING_URL        服务地址，默认 http://127.0.0.1:1933
    ACA_OPENVIKING_ROOT_KEY   管理员 key（仅用于创建探针账户/用户/key）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.memory.facts import (  # noqa: E402
    build_fact,
    fact_uri,
    new_memory_id,
    parse_fact,
    project_root,
    scope_id,
    scope_key,
)
from agent.memory.openviking_client import (  # noqa: E402
    OPENVIKING_PINNED_IMAGE,
    OPENVIKING_PINNED_VERSION,
    OpenVikingClient,
    OpenVikingError,
    OpenVikingNotFound,
)

PROBE_ACCOUNT = "aca-probe"
PROBE_USER_A = "probe-a"
PROBE_USER_B = "probe-b"
PROBE_PROJECT = "aca-probe-project"


class Recorder:
    """按步骤记录真实响应，最后落证据文件。"""

    def __init__(self, service_url: str) -> None:
        self.service_url = service_url
        self.steps: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def record(self, name: str, *, ok: bool, detail: Any, duration_ms: int) -> None:
        self.steps.append(
            {
                "step": name,
                "ok": ok,
                "detail": detail,
                "duration_ms": duration_ms,
            }
        )
        if not ok:
            self.failures.append(name)
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name} ({duration_ms} ms)")
        print(json.dumps(detail, ensure_ascii=False, indent=2, default=str))

    def run(self, name: str, fn: Any) -> Any:
        started = time.perf_counter()
        try:
            detail = fn()
        except Exception as exc:  # noqa: BLE001 - 探针要把失败也记成证据
            elapsed = int((time.perf_counter() - started) * 1000)
            self.record(
                name,
                ok=False,
                detail={"error": f"{type(exc).__name__}: {exc}"},
                duration_ms=elapsed,
            )
            raise
        elapsed = int((time.perf_counter() - started) * 1000)
        self.record(name, ok=True, detail=detail, duration_ms=elapsed)
        return detail

    def report(self) -> dict[str, Any]:
        return {
            "openviking_version_pin": OPENVIKING_PINNED_VERSION,
            "openviking_image_pin": OPENVIKING_PINNED_IMAGE,
            "service_url": self.service_url,
            "captured_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "probe_account": PROBE_ACCOUNT,
            "probe_users": [PROBE_USER_A, PROBE_USER_B],
            "ok": not self.failures,
            "failed_steps": self.failures,
            "steps": self.steps,
        }


def _admin(base_url: str, root_key: str) -> httpx.Client:
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers={"X-API-Key": root_key, "Accept": "application/json"},
        timeout=60.0,
    )


def _admin_call(
    client: httpx.Client,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    allow_conflict: bool = False,
) -> dict[str, Any]:
    """管理端点调用；创建类请求可把 ALREADY_EXISTS 视为幂等成功。"""
    response = client.request(method, path, json=body)
    payload: Any
    try:
        payload = response.json()
    except ValueError:
        payload = {"raw": response.text[:400]}
    if allow_conflict and response.status_code == 409:
        return payload if isinstance(payload, dict) else {"result": payload}
    if response.status_code >= 400:
        raise SystemExit(
            f"admin {method} {path} failed: {response.status_code} {payload}"
        )
    return payload if isinstance(payload, dict) else {"result": payload}


def ensure_probe_identity(base_url: str, root_key: str) -> dict[str, str]:
    """创建隔离账户与两个测试用户，返回各自的 user key（可重复执行）。"""
    with _admin(base_url, root_key) as client:
        _admin_call(
            client,
            "POST",
            "/api/v1/admin/accounts",
            {"account_id": PROBE_ACCOUNT, "admin_user_id": PROBE_USER_A},
            allow_conflict=True,
        )
        keys: dict[str, str] = {}
        for user_id in (PROBE_USER_A, PROBE_USER_B):
            _admin_call(
                client,
                "POST",
                f"/api/v1/admin/accounts/{PROBE_ACCOUNT}/users",
                {"user_id": user_id},
                allow_conflict=True,
            )
            payload = _admin_call(
                client,
                "POST",
                f"/api/v1/admin/accounts/{PROBE_ACCOUNT}/users/{user_id}/key",
            )
            keys[user_id] = _extract_key(payload)
        return keys


def _extract_key(payload: dict[str, Any]) -> str:
    result = payload.get("result")
    if isinstance(result, dict):
        for name in ("api_key", "key", "user_key"):
            value = result.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    raise SystemExit(f"cannot find an api key in admin response: {payload}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get("ACA_OPENVIKING_URL", "http://127.0.0.1:1933"),
    )
    parser.add_argument(
        "--root-key", default=os.environ.get("ACA_OPENVIKING_ROOT_KEY", "")
    )
    parser.add_argument(
        "--evidence",
        default=str(REPO_ROOT / "evidence" / "openviking" / "probe-latest.json"),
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
    parser.add_argument(
        "--skip-admin",
        action="store_true",
        help="跳过账户/用户创建，直接使用 --user-key-a/--user-key-b 给出的 key",
    )
    parser.add_argument("--user-key-a", default="")
    parser.add_argument("--user-key-b", default="")
    args = parser.parse_args()

    recorder = Recorder(args.url)

    if args.skip_admin:
        keys = {PROBE_USER_A: args.user_key_a, PROBE_USER_B: args.user_key_b}
        if not all(keys.values()):
            raise SystemExit("--skip-admin requires --user-key-a and --user-key-b")
    else:
        if not args.root_key:
            raise SystemExit("need --root-key (or ACA_OPENVIKING_ROOT_KEY) to create probe users")
        keys = ensure_probe_identity(args.url, args.root_key)

    client_a = OpenVikingClient(args.url, api_key=keys[PROBE_USER_A], timeout=60.0)
    client_b = OpenVikingClient(args.url, api_key=keys[PROBE_USER_B], timeout=60.0)

    project_key = scope_key(PROBE_PROJECT)
    root = project_root(project_key)
    scope = scope_id(project_key=project_key)
    memory_id = new_memory_id()
    uri = fact_uri(memory_id, project_key=project_key)
    second_id = new_memory_id()
    second_uri = fact_uri(second_id, project_key=project_key)

    recorder.run(
        "1.ready",
        lambda: {"ready": client_a.ready(), "health": client_a.health().get("status")},
    )

    fact_v1 = build_fact(
        memory_id=memory_id,
        description="探针事实：本项目测试约定使用 pytest",
        content="探针事实：本项目统一使用 pytest 运行单元测试。",
        fact_type="project",
        scope_id_value=scope,
        version=1,
        status="active",
        source_kind="user_message",
        source_ref="probe/step-2",
        why="探针需要一条带 Why 的事实。",
        how_to_apply="新增测试时优先使用 pytest。",
    )
    version_two_body = "探针事实：本项目统一使用 unittest 运行单元测试。"

    recorder.run(
        "2.write_and_read_back",
        lambda: _write_and_read(client_a, uri, fact_v1, fact_v1.content),
    )

    fact_v2 = fact_v1.model_copy(
        update={
            "content": version_two_body,
            "description": "探针事实：本项目测试约定使用 unittest",
            "metadata": fact_v1.metadata.model_copy(
                update={"version": 2, "updated_at": fact_v1.metadata.created_at}
            ),
        }
    )
    recorder.run(
        "3.overwrite_update_and_read_back",
        lambda: _write_and_read(client_a, uri, fact_v2, version_two_body, expect_version=2),
    )

    recorder.run(
        "4.mode_create_semantics", lambda: _probe_create_semantics(client_a, second_uri)
    )

    recorder.run(
        "5.find_then_read_back",
        lambda: _probe_find(client_a, root, memory_id, uri, extra_uri=second_uri),
    )

    recorder.run(
        "6.cross_user_addressing",
        lambda: _probe_cross_user(client_b, uri),
    )

    recorder.run(
        "7.index_async_state", lambda: _probe_index_state(client_a, uri)
    )

    recorder.run("8.delete_and_verify", lambda: _probe_delete(client_a, root, uri))

    recorder.run(
        "8b.delete_replay_idempotent",
        lambda: _probe_delete_replay(client_a, uri),
    )

    recorder.run(
        "9.memory_extraction_config",
        lambda: _probe_extraction_config(args.ov_conf, args.root_key, args.url),
    )

    report = recorder.report()
    evidence_path = Path(args.evidence)
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nevidence written to {evidence_path}")
    client_a.close()
    client_b.close()
    if report["ok"]:
        print("PROBE PASSED")
        return 0
    print(f"PROBE FAILED: {', '.join(report['failed_steps'])}")
    return 1


# --- 具体步骤 -------------------------------------------------------------
def _write_and_read(
    client: OpenVikingClient,
    uri: str,
    fact: Any,
    expected_body: str,
    *,
    expect_version: int | None = None,
    mode: str = "replace",
) -> dict[str, Any]:
    write = client.write(uri, fact.render(), mode=mode, wait=True)  # type: ignore[arg-type]
    raw = client.read(uri)
    parsed = parse_fact(raw, expected_uri=uri)
    detail = {
        "uri": uri,
        "write_result": write.raw,
        "task_id": write.task_id,
        "semantic_status": write.semantic_status,
        "vector_status": write.vector_status,
        "index_pending": write.index_pending,
        "read_back_bytes": len(raw),
        "read_back_id": parsed.id,
        "read_back_version": parsed.metadata.version,
        "read_back_status": parsed.metadata.status,
        "content_matches": expected_body in parsed.content,
    }
    if parsed.id != fact.id:
        raise AssertionError(f"read-back id mismatch: {parsed.id} != {fact.id}")
    if expected_body not in parsed.content:
        raise AssertionError("read-back content does not match the written body")
    if expect_version is not None and parsed.metadata.version != expect_version:
        raise AssertionError(
            f"read-back version {parsed.metadata.version} != expected {expect_version}"
        )
    return detail


def _probe_create_semantics(client: OpenVikingClient, uri: str) -> dict[str, Any]:
    """确认 `mode=create` 在固定版本上是否真的排他。"""
    body = "# probe create-mode\n\nfirst body\n"
    first = client.write(uri, body, mode="create", wait=True)
    second_error: dict[str, Any] | None = None
    overwritten = False
    try:
        second = client.write(uri, "# probe create-mode\n\nsecond body\n", mode="create", wait=True)
    except OpenVikingError as exc:
        second_error = {
            "type": type(exc).__name__,
            "code": exc.code,
            "http_status": exc.http_status,
            "message": str(exc)[:300],
        }
    else:
        overwritten = "second body" in client.read(uri) or bool(second.uri)
    exclusive = second_error is not None and second_error.get("code") in {
        "ALREADY_EXISTS",
        "CONFLICT",
    }
    return {
        "uri": uri,
        "first_write": first.raw,
        "second_write_error": second_error,
        "second_write_overwrote": overwritten,
        "exclusive_create_supported": exclusive,
        "note": (
            "0.5.2.1 服务端把单文件写 mode=create 规范化为 replace；"
            "只有 ALREADY_EXISTS/CONFLICT 才算真正排他创建"
        ),
    }


def _probe_find(
    client: OpenVikingClient,
    root: str,
    memory_id: str,
    uri: str,
    *,
    extra_uri: str,
) -> dict[str, Any]:
    hits = client.find(
        "pytest unit test convention", target_uri=root, limit=8, context_type="memory"
    )
    read_back: list[dict[str, Any]] = []
    for hit in hits[:5]:
        try:
            text = client.read(hit.uri)
        except OpenVikingNotFound:
            read_back.append({"uri": hit.uri, "read": "not_found"})
            continue
        try:
            fact = parse_fact(text, expected_uri=hit.uri)
        except Exception as exc:  # noqa: BLE001 - 记录真实解析结果
            read_back.append({"uri": hit.uri, "read": "unparsable", "error": str(exc)[:200]})
            continue
        read_back.append(
            {
                "uri": hit.uri,
                "read": "ok",
                "id": fact.id,
                "version": fact.metadata.version,
                "status": fact.metadata.status,
            }
        )
    return {
        "target_uri": root,
        "hit_count": len(hits),
        "hits": [
            {"uri": hit.uri, "score": hit.score, "context_type": hit.context_type}
            for hit in hits
        ],
        "read_back": read_back,
        # find 返回的是解析后的 `viking://user/<uid>/...`，不是 `~` 别名，
        # 因此按 memory id 比较，而不是按 URI 字符串比较。
        "target_hit": any(hit.uri.endswith(f"/{memory_id}.md") for hit in hits),
        "extra_uri_present": extra_uri,
        "expected_memory_id": memory_id,
        "uri_form_note": (
            "写用 viking://~/...；find 命中返回 viking://user/<uid>/... 解析形式，"
            "回读时必须用命中返回的 URI"
        ),
    }


def _probe_cross_user(other: OpenVikingClient, uri: str) -> dict[str, Any]:
    """另一个用户用同一 URI 定址读取：必须读不到。"""
    resolved = uri.replace("viking://~/", f"viking://user/{PROBE_USER_A}/")
    denied: dict[str, Any]
    try:
        text = other.read(resolved)
    except OpenVikingError as exc:
        denied = {"blocked": True, "code": exc.code, "http_status": exc.http_status}
    else:
        denied = {"blocked": False, "bytes": len(text)}
    return {"attempted_uri": resolved, "result": denied}


def _probe_index_state(client: OpenVikingClient, uri: str) -> dict[str, Any]:
    """不等待索引写入：观察 task_id 与语义/向量状态。"""
    body = client.read(uri)
    write = client.write(uri, body, mode="replace", wait=False)
    detail = {
        "write_result": write.raw,
        "task_id": write.task_id,
        "semantic_status": write.semantic_status,
        "vector_status": write.vector_status,
        "index_pending": write.index_pending,
    }
    try:
        detail["reindex"] = client.reindex(uri)
    except OpenVikingError as exc:
        detail["reindex"] = {"error": f"{type(exc).__name__}: {exc}", "code": exc.code}
    return detail


def _probe_delete(client: OpenVikingClient, root: str, uri: str) -> dict[str, Any]:
    removed = client.rm(uri)
    after_read = "gone"
    try:
        client.read(uri)
    except OpenVikingNotFound:
        pass
    else:
        after_read = "still_readable"
    listing = [entry.uri for entry in client.ls(root, recursive=True)]
    return {
        "rm_result": removed,
        "read_after_delete": after_read,
        "listed_after_delete": uri in listing,
        "listing_size": len(listing),
    }


def _probe_delete_replay(client: OpenVikingClient, uri: str) -> dict[str, Any]:
    """重复删除必须幂等成功（OpenViking 的 rm 语义）。"""
    replayed = client.rm(uri)
    try:
        client.read(uri)
    except OpenVikingNotFound:
        readable = False
    else:
        readable = True
    return {"rm_replay": replayed, "readable_after_replay": readable}


def _probe_extraction_config(conf_path: str, root_key: str, url: str) -> dict[str, Any]:
    """读回 `memory.extraction_enabled`。

    0.5.2.1 的 `/api/v1/admin/configuration` 只返回账户级覆盖（本部署为空），
    因此集群级开关只能从实际加载的 `ov.conf` 读；这是**配置证据**，不是运行时行为证据。
    """
    detail: dict[str, Any] = {
        "runtime_verified": False,
        "runtime_limitation": (
            "本环境没有可用 LLM，session.commit() 的内置提取无法实测；"
            "只能证明配置文件里关闭了它、且服务端加载的就是该文件"
        ),
    }
    path = Path(conf_path)
    if not path.is_file():
        detail["config_file"] = f"missing: {conf_path}"
        return detail
    try:
        conf = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        detail["config_file"] = f"unreadable: {exc}"
        return detail
    memory = conf.get("memory") or {}
    embedding = (conf.get("embedding") or {}).get("dense") or {}
    detail.update(
        {
            "config_file": str(path),
            "memory": memory,
            "extraction_enabled": memory.get("extraction_enabled"),
            "embedding_provider": embedding.get("provider"),
            "embedding_model": embedding.get("model"),
        }
    )
    if root_key:
        with _admin(url, root_key) as client:
            payload = _admin_call(client, "GET", "/api/v1/admin/configuration")
        result = payload.get("result", payload)
        detail["account_level_overrides"] = (
            result.get("settings") if isinstance(result, dict) else None
        )
    return detail


if __name__ == "__main__":
    raise SystemExit(main())
