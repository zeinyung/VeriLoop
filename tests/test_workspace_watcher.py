"""P0a-4 两层保证、真实工具执行、版本与成本验收。"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

from agent.config import Settings
from agent.errors import SandboxViolation, ToolError
from agent.tools.registry import ToolContext
from agent.tools.sandbox import Workspace
from agent.tools.shell import RunPythonArgs, RunTestsArgs, run_python, run_tests
from agent.workspace.watcher import WorkspaceWatcher


def test_fake_llm_agent_injects_watcher_and_increments_only_on_write(tmp_path: Path) -> None:
    from agent.llm.scripted import ScriptedClient
    from agent.loop import Agent

    settings = Settings(
        _env_file=None,
        sandbox="local",
        embedding_provider="hashing",
        trace_dir=tmp_path / "traces",
    )
    result = Agent(settings=settings, llm=ScriptedClient.demo(), trace=False).run(
        "write fizzbuzz", workspace=tmp_path / "workspace"
    )
    rows = [
        json.loads(line)
        for line in (settings.trace_dir / f"{result.run_id}.workspace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    # 完成门由 test_plan_gate.py 覆盖，demo 无可信检查故为 unverified。
    assert result.completion_status == "unverified"
    assert rows[0]["workspace_version"] == 0
    assert rows[-1]["workspace_version"] == 1
    assert [row["changed_paths"] for row in rows if row["changed_paths"]] == [["solution.py"]]


def test_tool_node_watcher_versions_pytest_write_and_failed_python(ctx: ToolContext) -> None:
    from langchain_core.messages import AIMessage

    from agent.graph.nodes import Deps, Nodes
    from agent.graph.state import initial_state
    from agent.llm.scripted import ScriptedClient
    from agent.observability.events import EventBus
    from agent.tools import registry

    ctx.workspace.write("test_ok.py", "def test_ok():\n    assert True\n")
    watcher = make_watcher(ctx)
    ctx.scratch["workspace_watcher"] = watcher
    assert ctx.on_files_changed is None
    nodes = Nodes(
        Deps(
            settings=ctx.settings,
            llm=ScriptedClient.demo(),
            registry=registry,
            ctx=ctx,
            bus=EventBus(),
            tool_names=registry.names(),
        )
    )

    def execute(name: str, args: dict) -> dict:
        state = initial_state("watcher-test", "exercise real tools")
        state["messages"] = [
            AIMessage(content="", tool_calls=[{"id": name, "name": name, "args": args}])
        ]
        return nodes.tools(state)

    assert execute("run_tests", {})["last_results"][0].ok
    assert watcher.workspace_version == 0  # 基础回归：真实 pytest 产物不增版本。
    assert execute("write_file", {"path": "app.py", "content": "x = 1"})["last_results"][0].ok
    assert watcher.workspace_version == 1  # 基础回归：执行节点消费源码变化 +1。
    result = execute(
        "run_python",
        {
            "code": (
                "from pathlib import Path; Path('app.py').write_text('x = 200'); "
                "raise SystemExit(7)"
            )
        },
    )
    assert not result["last_results"][0].ok
    assert watcher.workspace_version == 2
    assert records(watcher)[-1]["changed_paths"] == ["app.py"]

    # 外部编辑器在两个只读调用之间替换内容，并保留大小和时间戳。
    assert execute("read_file", {"path": "app.py"})["last_results"][0].ok
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; from pathlib import Path; p = Path('app.py'); s = p.stat(); "
            "p.write_bytes(b'x = 300'); os.utime(p, ns=(s.st_atime_ns, s.st_mtime_ns))",
        ],
        cwd=ctx.workspace.root,
        check=True,
    )
    read = execute("read_file", {"path": "app.py"})["last_results"][0]
    assert read.ok and "x = 300" in read.content
    assert read.metadata["workspace_version"] == 3
    assert read.metadata["workspace_before"] != read.metadata["workspace_digest"]
    assert records(watcher)[-1]["changed_paths"] == ["app.py"]


def test_fake_llm_task_creation_rejects_sensitive_workspace_before_model(tmp_path: Path) -> None:
    from agent.llm.scripted import ScriptedClient
    from agent.loop import Agent

    root = tmp_path / "workspace"
    root.mkdir()
    (root / ".env").write_text("SECRET=sentinel", encoding="utf-8")
    fake_llm = ScriptedClient.demo()
    with pytest.raises(SandboxViolation, match="sensitive"):
        Agent(settings=Settings(_env_file=None, trace_dir=tmp_path / "traces"), llm=fake_llm).run(
            "task", workspace=root
        )
    assert fake_llm.calls == []


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    return ToolContext(
        workspace=Workspace(tmp_path / "workspace"),
        settings=Settings(
            _env_file=None,
            sandbox="local",
            embedding_provider="hashing",
            trace_dir=tmp_path / "traces",
        ),
    )


def make_watcher(ctx: ToolContext) -> WorkspaceWatcher:
    return WorkspaceWatcher(
        ctx.workspace.root, record_path=ctx.settings.trace_dir / "watcher.jsonl"
    )


def records(watcher: WorkspaceWatcher) -> list[dict]:
    return [
        json.loads(line) for line in watcher.record_path.read_text(encoding="utf-8").splitlines()
    ]


def test_real_run_tests_artifacts_do_not_increment_version(ctx: ToolContext) -> None:
    ctx.workspace.write("test_value.py", "def test_value():\n    assert 1 + 1 == 2\n")
    watcher = make_watcher(ctx)
    original = watcher.workspace_digest
    output = run_tests(ctx, RunTestsArgs())
    assert "1 passed" in output
    change = watcher.scan()
    assert change.workspace_version == 0
    assert change.changed_paths == ()
    assert change.cost.files_hashed == 0  # 预筛层：没有候选源码内容需要读取。
    assert any(path.startswith(".pytest_cache/") for path in change.excluded_changes)
    assert watcher.scan(full=True).workspace_version == 0
    assert watcher.workspace_digest == original
    assert records(watcher)[1]["excluded_changes"] == list(change.excluded_changes)


def test_prefilter_hashes_candidates_and_versions_content_only(ctx: ToolContext) -> None:
    ctx.workspace.write("a.py", "x = 1\n")
    ctx.workspace.write("b.py", "y = 2\n")
    watcher = make_watcher(ctx)
    source = ctx.workspace.root / "a.py"
    info = source.stat()
    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
    touched = watcher.scan()
    assert touched.workspace_version == 0
    assert touched.cost.files_hashed == 1
    assert touched.cost.bytes_hashed == len(source.read_bytes())
    ctx.workspace.write("a.py", "x = 100\n")
    changed = watcher.scan()
    assert changed.workspace_version == 1
    assert changed.changed_paths == ("a.py",)
    assert changed.cost.files_hashed == 1
    assert watcher.scan().cost.files_hashed == 0
    assert watcher.workspace_version == 1


def test_real_run_python_restored_mtime_detected_by_full_layer(ctx: ToolContext) -> None:
    # 用字节固定换行；Windows 文本写入会把 LF 转成 CRLF，破坏“同大小”前提。
    source = ctx.workspace.root / "app.py"
    source.write_bytes(b"x = 1\n")
    initial = source.stat()
    watcher = make_watcher(ctx)
    previous = watcher.snapshot
    output = run_python(
        ctx,
        RunPythonArgs(
            code=(
                "from pathlib import Path; import os; p=Path('app.py'); s=p.stat(); "
                "p.write_bytes(b'x = 2\\n'); os.utime(p, ns=(s.st_atime_ns,s.st_mtime_ns))"
            )
        ),
    )
    assert "exit code: 0" in output
    assert source.stat().st_size == initial.st_size
    assert source.stat().st_mtime_ns == initial.st_mtime_ns
    prefilter = watcher.scan()
    assert prefilter.workspace_version == 0  # 预筛保证不覆盖同大小且还原 mtime 的改动。
    assert prefilter.cost.files_hashed == 0
    full = watcher.scan(full=True)
    assert full.workspace_version == 1  # 全量层保证检出。
    assert full.changed_paths == ("app.py",)
    assert full.snapshot.workspace_digest != previous.workspace_digest
    assert full.snapshot.digests["app.py"] == hashlib.sha256(b"x = 2\n").hexdigest()
    assert [row["layer"] for row in records(watcher)] == ["full", "prefilter", "full"]


def test_create_delete_rename_and_revert_are_monotonic(ctx: ToolContext) -> None:
    ctx.workspace.write("app.py", "A")
    watcher = make_watcher(ctx)
    original = watcher.snapshot
    ctx.workspace.write("app.py", "BBB")
    assert watcher.scan().workspace_version == 1
    ctx.workspace.write("app.py", "A")
    assert watcher.scan().workspace_version == 2
    assert watcher.workspace_digest == original.workspace_digest
    ctx.workspace.write("new.lock", "lock")
    assert watcher.scan().changed_paths == ("new.lock",)
    (ctx.workspace.root / "new.lock").rename(ctx.workspace.root / "renamed.lock")
    change = watcher.scan()
    assert change.changed_paths == ("new.lock", "renamed.lock")
    (ctx.workspace.root / "renamed.lock").unlink()
    assert watcher.scan().workspace_version == 5
    assert watcher.workspace_digest == original.workspace_digest


def test_excluded_changes_audited_without_reading_content(ctx: ToolContext) -> None:
    watcher = make_watcher(ctx)
    ctx.workspace.write("tmp/result.py", "artifact")
    ctx.workspace.write("worker.log", "message")
    first = watcher.scan(full=True)
    assert first.workspace_version == 0
    assert first.excluded_changes == ("tmp/result.py", "worker.log")
    assert first.cost.files_hashed == 0
    assert first.cost.bytes_hashed == 0
    ctx.workspace.write("tmp/result.py", "changed artifact")
    (ctx.workspace.root / "worker.log").unlink()
    change = watcher.scan()
    assert change.excluded_changes == ("tmp/result.py", "worker.log")
    assert records(watcher)[-1]["excluded_changes"] == list(change.excluded_changes)


def test_full_cost_records_counts_bytes_and_real_percentiles(ctx: ToolContext) -> None:
    ctx.workspace.write("src/one.py", "abc")
    ctx.workspace.write("uv.lock", "12345")
    ctx.workspace.write("tmp/result.log", "ignored")
    watcher = make_watcher(ctx)
    for _ in range(4):
        change = watcher.scan(full=True)
        assert change.cost.files_scanned == 3
        assert change.cost.protected_files == change.cost.files_hashed == 2
        assert change.cost.bytes_hashed == 8
    costs = records(watcher)
    samples = [row["cost"]["elapsed_ms"] for row in costs]
    assert all(sample >= 0 for sample in samples)
    assert costs[-1]["full_scan_count"] == 5
    assert costs[-1]["full_scan_p50_ms"] == statistics.median(samples)
    assert (
        costs[-1]["full_scan_p95_ms"]
        == statistics.quantiles(samples, n=100, method="inclusive")[94]
    )


def test_record_failure_does_not_publish_and_retry_detects_change(ctx: ToolContext) -> None:
    ctx.workspace.write("app.py", "A")
    watcher = make_watcher(ctx)
    original = watcher.snapshot
    ctx.workspace.write("app.py", "new content")
    record_path = watcher.record_path
    record_path.unlink()
    record_path.mkdir()  # 真实 I/O 故障：记录目标变成目录。
    with pytest.raises(ToolError, match="persist watcher"):
        watcher.scan(full=True)
    assert watcher.workspace_version == 0
    assert watcher.snapshot is original
    record_path.rmdir()
    assert watcher.scan().workspace_version == 1


def test_record_inside_workspace_rejected_and_instances_independent(ctx: ToolContext) -> None:
    with pytest.raises(SandboxViolation, match="outside the workspace"):
        WorkspaceWatcher(ctx.workspace.root, record_path=ctx.workspace.root / "tmp/cost.jsonl")
    a = make_watcher(ctx)
    b = WorkspaceWatcher(ctx.workspace.root, record_path=ctx.settings.trace_dir / "b.jsonl")
    ctx.workspace.write("new.py", "new")
    assert a.scan().workspace_version == 1
    assert b.workspace_version == 0
    assert b.scan().workspace_version == 1
    with pytest.raises(TypeError):
        a.snapshot.digests["new.py"] = "forged"


def test_restore_checkpoint_preserves_version_or_marks_changed_content(
    ctx: ToolContext,
) -> None:
    ctx.workspace.write("app.py", "VALUE = 1\n")
    original = make_watcher(ctx)
    ctx.workspace.write("app.py", "VALUE = 2\n")
    assert original.scan(full=True).workspace_version == 1
    digest = original.workspace_digest

    restarted = make_watcher(ctx)
    assert restarted.workspace_version == 0
    assert not restarted.restore_checkpoint(1, digest)
    assert restarted.scan(full=True).workspace_version == 1

    changed_while_stopped = make_watcher(ctx)
    ctx.workspace.write("app.py", "VALUE = 3\n")
    assert changed_while_stopped.restore_checkpoint(1, digest)
    assert changed_while_stopped.scan(full=True).workspace_version == 2


def test_full_scan_matches_independent_content_digest(ctx: ToolContext) -> None:
    root = ctx.workspace.root
    files = {
        "empty": b"",
        "pkg/a": b"x" * (1024 * 1024),
        "pkg/子目录/b": b"\x00\xff" * (1024 * 1024 + 1),
        "pkg.txt": b"prefix",
    }
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    watcher = make_watcher(ctx)
    for content in (b"prefix", b"PREFIX", b"prefix"):
        files["pkg.txt"] = content
        (root / "pkg.txt").write_bytes(content)
        result = watcher.scan(full=True)
        expected = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        raw = b"".join(
            name.encode() + b"\0" + expected[name].encode() + b"\0" for name in sorted(files)
        )
        assert result.snapshot.digests == expected
        assert result.snapshot.workspace_digest == hashlib.sha256(raw).hexdigest()
        assert result.cost.bytes_hashed == sum(map(len, files.values()))
        assert result.cost.files_hashed == len(files)
    assert watcher.workspace_version == 2


def test_missing_and_malformed_checkpoint_do_not_publish(ctx: ToolContext) -> None:
    watcher = make_watcher(ctx)
    assert not watcher.restore_checkpoint(7, "")
    for version, digest in [(-1, "missing"), (True, "missing"), (1, None)]:
        with pytest.raises(ValueError, match="invalid checkpoint workspace"):
            watcher.restore_checkpoint(version, digest)
    assert watcher.workspace_version == 0
    assert len(records(watcher)) == 1


@pytest.mark.parametrize("fault", ["unreadable", "growing", "shrinking"])
def test_scan_failure_leaves_last_published_snapshot(ctx, monkeypatch, fault):
    source = ctx.workspace.root / "value"
    source.write_bytes(b"before")
    watcher = make_watcher(ctx)
    published = watcher.snapshot
    source.write_bytes(b"after")
    original = Path.open

    def open_after_inventory(path, *args, **kwargs):
        if path == source and args == ("rb",):
            if fault == "unreadable":
                raise PermissionError("denied")
            with original(path, "wb") as out:
                out.write(b"longer" if fault == "growing" else b"")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_after_inventory)
        with pytest.raises(ToolError, match="cannot hash|changed during scan"):
            watcher.scan(full=True)
    assert watcher.snapshot is published
    assert watcher.workspace_version == 0
    assert len(records(watcher)) == 1
    assert watcher.scan(full=True).workspace_version == 1


def _pause_after_write(tmp_path: Path) -> None:
    from agent.graph.verification import CheckSpec
    from agent.llm.base import LLMResponse
    from agent.llm.scripted import ScriptedClient
    from agent.loop import Agent
    from agent.types import RunStatus, ToolCall

    settings = Settings(_env_file=None, sandbox="local", trace_dir=tmp_path / "traces")
    check = CheckSpec(
        check_id="answer",
        name="answer",
        source="task_meta",
        tool="run_command",
        command_template=[
            sys.executable,
            "-c",
            "from pathlib import Path; assert Path('answer').read_bytes() in (b'A', b'B')",
        ],
    )
    client = ScriptedClient(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(name="write_file", arguments={"path": "answer", "content": "A"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        name="propose_goal_checks",
                        arguments={
                            "checks": [{"requirement": "review answer", "coverage": "value"}]
                        },
                    )
                ]
            ),
        ]
    )
    result = Agent(settings=settings, llm=client).run(
        "deliver",
        run_id="restart",
        workspace=tmp_path / "ws",
        strategy="react",
        task_checks=[check],
    )
    assert result.status == RunStatus.ACTING


@pytest.mark.parametrize("changed", [False, True])
def test_new_process_restores_checkpoint_before_accepting(tmp_path, settings, changed):
    from langgraph.checkpoint.sqlite import SqliteSaver

    from agent.llm.base import LLMResponse
    from agent.llm.scripted import ScriptedClient
    from agent.loop import Agent
    from agent.types import ToolCall

    worker = multiprocessing.get_context("spawn").Process(
        target=_pause_after_write, args=(tmp_path,)
    )
    worker.start()
    worker.join(timeout=60)
    if worker.is_alive():
        worker.terminate()
        worker.join()
        pytest.fail("checkpoint writer did not exit")
    assert worker.exitcode == 0
    path = tmp_path / "ws" / "answer"
    if changed:
        stamp = path.stat()
        path.write_bytes(b"B")
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    submit = ToolCall(name="submit_result", arguments={"summary": "done", "artifacts": ["answer"]})
    client = ScriptedClient([LLMResponse(tool_calls=[submit]), LLMResponse(text="done")])
    result = Agent(settings=settings, llm=client).run(
        "deliver",
        run_id="restart",
        workspace=path.parent,
        resume={"approved": False},
    )
    assert result.completion_status == "verified", result.error
    with SqliteSaver.from_conn_string(str(settings.trace_dir / "checkpoints.sqlite")) as saver:
        state = saver.get({"configurable": {"thread_id": "restart"}})["channel_values"]
    version = 1 + int(changed)
    content = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256(b"answer\0" + content.encode() + b"\0").hexdigest()
    assert state["workspace_version"] == state["submission"]["snapshot_version"] == version
    assert state["workspace_digest"] == state["submission"]["snapshot_digest"] == digest
    assert state["evidence"][-1].workspace_version == version
    assert state["evidence"][-1].files_digest == digest
