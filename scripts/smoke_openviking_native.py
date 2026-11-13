"""Run one isolated native-session extraction against a test OpenViking server.

The server's root key is read from --conf and never printed. The generated
account/user keys are kept in memory. Use only with an isolated test instance.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from agent.memory.facts import FactSchemaError
from agent.memory.native_reader import native_id, native_roots, parse_native_fact
from agent.memory.native_session import NativeSessionCommitter, NativeSessionJobs, SessionMessage
from agent.memory.openviking_backend import FactScope, OpenVikingMemoryBackend
from agent.memory.openviking_client import OpenVikingClient, OpenVikingNotFound
from scripts.probe_openviking import PROBE_USER_A, ensure_probe_identity


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--conf", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument(
        "--message",
        default=(
            "Remember this durable project rule: the native-smoke-project test "
            "command is pytest -q. This is a project fact, not my personal preference."
        ),
    )
    args = parser.parse_args()

    config = json.loads(args.conf.read_text(encoding="utf-8-sig"))
    if not config.get("memory", {}).get("extraction_enabled"):
        raise SystemExit("test server extraction is disabled")
    root_key = config["server"]["root_api_key"]
    keys = ensure_probe_identity(args.url, root_key)
    scope = FactScope.project("native-smoke-project")
    jobs = NativeSessionJobs(args.state)
    if args.inspect_only:
        recent = jobs.recent(limit=1)
        if not recent:
            raise SystemExit("no native smoke job to inspect")
        job = recent[0]
    else:
        source = f"smoke:{uuid.uuid4().hex}"
        job = jobs.enqueue(
            scope=scope,
            source_key=source,
            messages=[SessionMessage(
                "user",
                args.message,
                source,
            )],
        )
    client = OpenVikingClient(args.url, api_key=keys[PROBE_USER_A], timeout=120)
    writer = NativeSessionCommitter(client, jobs)
    deadline = time.monotonic() + args.timeout
    try:
        if not args.inspect_only:
            while time.monotonic() < deadline:
                job = writer.step(job.job_id)
                if job.status in {"done", "failed", "uncertain"}:
                    break
                time.sleep(3)
        paths: list[str] = []
        kinds: list[str] = []
        versions: list[int] = []
        unparsed: list[str] = []
        for root in native_roots(scope):
            try:
                entries = client.ls(root, node_limit=100)
            except OpenVikingNotFound:
                continue
            for entry in entries:
                if entry.is_dir or not entry.uri.endswith(".md") or (
                    entry.uri.rsplit("/", 1)[-1].startswith(".")
                ):
                    continue
                content = client.read(entry.uri, raw=True)
                try:
                    fact = parse_native_fact(content, uri=entry.uri, scope=scope)
                except FactSchemaError:
                    unparsed.append(entry.uri)
                    continue
                paths.append(entry.uri)
                kinds.append(fact.metadata.type)
                versions.append(fact.metadata.version)
        store = OpenVikingMemoryBackend(
            SimpleNamespace(
                memory_native_sessions=True,
                memory_state_path=args.state,
                memory_retrieval_mode="find",
                memory_recall_min_score=0.0,
                memory_recall_lexical_anchor=False,
            ),
            client=client,
        )
        get_ok = bool(paths and store.get_fact(native_id(paths[0]), scope=scope))
        list_count = len(store.list_facts(scope=scope))
        recalled = store.recall_facts("pytest", scope=scope, lexical_anchor=False)
        other_scope = FactScope.project("native-smoke-other-project")
        other_get = store.get_fact(native_id(paths[0]), scope=other_scope) if paths else None
        other_list_count = len(store.list_facts(scope=other_scope))
        other_recall = store.recall_facts("pytest", scope=other_scope, lexical_anchor=False)
        print(json.dumps({
            "job_id": job.job_id,
            "status": job.status,
            "task_id_present": bool(job.task_id),
            "error": job.error,
            "native_fact_count": len(paths),
            "native_fact_types": kinds,
            "native_fact_versions": versions,
            "native_fact_uris": paths,
            "project_get_ok": get_ok,
            "project_list_count": list_count,
            "project_recall_status": recalled.status,
            "project_recall_count": len(recalled.facts),
            "other_project_get_found": other_get is not None,
            "other_project_list_count": other_list_count,
            "other_project_recall_count": len(other_recall.facts),
            "unparsed_uris": unparsed,
        }, ensure_ascii=False, indent=2))
        return 0 if (
            job.status == "done" and paths and get_ok and list_count
            and recalled.status == "ok" and recalled.facts
            and other_get is None and other_list_count == 0
            and len(other_recall.facts) == 0
        ) else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
