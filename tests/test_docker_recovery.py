"""Run-scoped Docker identity, fault recovery and dispatch boundaries."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.errors import ToolError
from agent.graph.state import initial_state
from agent.graph.verification import CheckSpec, CompletionGate, run_check
from agent.llm.base import LLMResponse
from agent.llm.scripted import ScriptedClient
from agent.loop import Agent
from agent.policy.approval import command_condition
from agent.run_recovery import ResumeConflict, sandbox_blocker
from agent.runtime_state import read_snapshots
from agent.sandbox.base import ExecutionRequest
from agent.sandbox.docker import DockerBackend, SandboxUnavailable
from agent.types import RunStatus, ToolCall


@pytest.fixture
def docker_image():
    try:
        return subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", "aca-sandbox:latest"],
            text=True,
            timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pytest.skip("local Docker and aca-sandbox:latest required")


def _ping(backend):
    result = backend.execute(ExecutionRequest(argv=["python", "-c", "print(42)"]))
    assert result.exit_code == 0 and result.stdout.strip() == "42"


@pytest.mark.parametrize(
    "uid,gid,owner,expected",
    [(1001, 1002, 1001, "1001:1002"), (1001, 1002, 2000, "1000:1000"),
     (0, 1002, 0, "1000:1000"), (1001, 0, 1001, "1000:1000")],
)
def test_linux_bind_user_and_command_approval(ctx, monkeypatch, uid, gid, owner, expected):
    root = ctx.workspace.root
    ctx.settings = ctx.settings.model_copy(update={"sandbox": "docker"})
    call = {"name": "run_python", "args": {"code": "pass"}, "id": "identity"}
    backend = DockerBackend()
    created = []

    def capture(command):
        if command[1] == "image":
            return subprocess.CompletedProcess(command, 0, "sha256:" + "1" * 64)
        assert command[1] == "create"
        created.append(command[command.index("--user") + 1])
        return subprocess.CompletedProcess(command, 1, "")

    monkeypatch.setattr(backend, "_run", capture)
    original_stat = type(root).stat

    def stat(path, *args, **kwargs):
        info = original_stat(path, *args, **kwargs)
        if path == root:
            fields = list(info)
            fields[4] = owner
            return os.stat_result(fields)
        return info

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "linux")
        patch.setattr(type(root), "stat", stat)
        patch.setattr(os, "geteuid", lambda: uid, raising=False)
        patch.setattr(os, "getegid", lambda: gid, raising=False)
        with pytest.raises(SandboxUnavailable, match="docker create failed"):
            backend.start(root)
        approved = command_condition(ctx, call, "same-files")
        patch.setattr(os, "geteuid", lambda: 0)
        fallback = command_condition(ctx, call, "same-files")
    assert created == [expected]
    assert (approved == fallback) == (expected == "1000:1000")


def test_shared_workspace_independent_lifetimes(tmp_path, docker_image):
    first, second = DockerBackend(), DockerBackend()
    try:
        first.start(tmp_path)
        second.start(tmp_path)
        assert first._container != second._container
        second.stop()
        _ping(first)
    finally:
        second.stop()
        first.stop()


def _lose(backend):
    assert backend._container
    subprocess.run(["docker", "rm", "-f", backend._container], check=True, timeout=20)


def test_rebuild_shared_across_processes(tmp_path, docker_image):
    marker = tmp_path / "runtime" / "docker-rebuild.used"
    root = tmp_path / "work"
    root.mkdir()
    first = DockerBackend(rebuild_marker=marker)
    try:
        first.start(root)
        original = first._container
        _lose(first)
        _ping(first)
        assert first._container != original and marker.is_file()
    finally:
        first.stop()
    worker = """
from pathlib import Path
import subprocess, sys
from agent.sandbox.docker import DockerBackend, SandboxUnavailable
from agent.sandbox.base import ExecutionRequest
backend = DockerBackend(image=sys.argv[1], rebuild_marker=Path(sys.argv[2]))
try:
    backend.start(Path(sys.argv[3]))
    subprocess.run(["docker", "rm", "-f", backend._container], check=True, timeout=20)
    try:
        backend.execute(ExecutionRequest(argv=["python", "-c", "print('unexpected')"]))
    except SandboxUnavailable as exc:
        assert "already used" in str(exc)
    else:
        raise AssertionError("second automatic rebuild")
finally:
    backend.stop()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", worker, docker_image, str(marker), str(root)],
        check=True,
        timeout=60,
    )


def test_reservation_precedes_creation_and_survives_failure(tmp_path, monkeypatch):
    marker = tmp_path / "run" / "docker-rebuild.used"
    backend = DockerBackend(rebuild_marker=marker)
    backend._root, backend._container = tmp_path, "a" * 64
    monkeypatch.setattr(backend, "_ready", lambda: False)
    monkeypatch.setattr(backend, "_remove_container", lambda: None)

    def fail():
        assert marker.exists()
        raise SandboxUnavailable("mount failed")

    monkeypatch.setattr(backend, "_create", fail)
    with pytest.raises(SandboxUnavailable, match="mount failed"):
        _ping(backend)
    with pytest.raises(SandboxUnavailable, match="already used"):
        DockerBackend(rebuild_marker=marker)._reserve_rebuild()


def test_old_image_contract(settings):
    assert sandbox_blocker({}, settings) is None
    assert sandbox_blocker({"sandbox": "docker"}, settings) == "sandbox_changed"
    settings.sandbox = "docker"
    for identity in (None, "latest", "sha256:abc", 1):
        assert (
            sandbox_blocker({"sandbox": "docker", "sandbox_image_id": identity}, settings)
            == "docker_image_id_missing"
        )


def _agent(settings, *calls):
    return Agent(settings=settings, llm=ScriptedClient([LLMResponse(tool_calls=list(calls))]))


def test_approval_pinned_even_if_tag_moves(settings, docker_image, monkeypatch):
    settings.sandbox = "docker"
    calls = [
        ToolCall(id=key, name="write_file", arguments={"path": path, "content": "ok"})
        for key, path in [("first", "requirements.txt"), ("second", "pyproject.toml")]
    ]
    result = _agent(settings, *calls).run("write files", strategy="react", run_id="pin")
    assert result.status == RunStatus.ACTING, result.summary
    snap = read_snapshots(settings.trace_dir, "pin")["pin"]
    assert snap.values["trusted_run"]["sandbox_image_id"] == docker_image
    assert snap.approval_id("pin") == "pin:first"
    real = DockerBackend._run
    seen = []

    def inspect(command):
        if command[1:3] == ["image", "inspect"]:
            seen.append(command[-1])
            if command[-1] != docker_image:
                return subprocess.CompletedProcess(command, 0, "sha256:" + "b" * 64, "")
            if len(seen) == 1:
                return subprocess.CompletedProcess(command, 1, "", "No such image")
        return real(command)

    monkeypatch.setattr(DockerBackend, "_run", staticmethod(inspect))
    resume = {"approval_id": "pin:first", "approved": False}
    with pytest.raises(ResumeConflict, match=docker_image):
        _agent(settings).run("write files", run_id="pin", resume=resume)
    assert read_snapshots(settings.trace_dir, "pin")["pin"].checkpoint_id == snap.checkpoint_id
    _agent(settings).run("write files", run_id="pin", resume=resume)
    assert seen == [docker_image, docker_image]
    assert read_snapshots(settings.trace_dir, "pin")["pin"].approval_id("pin") == "pin:second"
    assert settings.sandbox_image != docker_image


def test_timeout_after_write_keeps_only_pre(settings, docker_image):
    settings.sandbox = "docker"
    call = ToolCall(
        id="once",
        name="run_python",
        arguments={
            "code": "import time; open('hit','a').write('x'); time.sleep(30)",
            "timeout": 2,
        },
    )
    result = _agent(settings, call).run("run code", strategy="react", run_id="uncertain")
    assert result.status == RunStatus.ACTING, result.summary
    snap = read_snapshots(settings.trace_dir, "uncertain")["uncertain"]
    assert snap.approval["kind"] == "unknown_side_effect"
    assert (settings.workspace_root / "uncertain" / "hit").read_text() == "x"
    lines = next(settings.trace_dir.glob("tool-intents-*.jsonl")).read_text().splitlines()
    assert [json.loads(line)["phase"] for line in lines] == ["pre"]


def test_lost_report_never_rebuilds_or_passes(ctx, docker_image, monkeypatch):
    ctx.settings.sandbox = "docker"
    ctx.workspace.write("test_ok.py", "def test_ok(): assert True\n")
    backend = DockerBackend()
    ctx.scratch["sandbox_backend"] = backend
    execute = backend.execute

    def lose_before_cat(req, **options):
        if req.argv[0] == "cat":
            _lose(backend)
        return execute(req, **options)

    monkeypatch.setattr(backend, "execute", lose_before_cat)
    check = CheckSpec(
        check_id="required",
        name="tests",
        tool="run_tests",
        source="task_meta",
        command_template=["python", "-m", "pytest", "-q", "test_ok.py"],
    )
    try:
        backend.start(ctx.workspace.root)
        result = run_check(check, ctx, workspace_version=0, files_digest="a" * 64)
        assert result.exit_code == 0 and result.status == "invalid"
        assert not backend._rebuilt
    finally:
        backend.stop()


def test_pause_before_dispatch_then_manual_resume(settings, docker_image, monkeypatch):
    settings.sandbox = "docker"
    first = ToolCall(id="run", name="run_python", arguments={"code": "print('hello')"})
    second = ToolCall(
        id="write", name="run_python", arguments={"code": "open('hit','a').write('x')"}
    )
    execute = DockerBackend.execute

    def lose_container(self, request, **options):
        _lose(self)
        return execute(self, request, **options)

    with monkeypatch.context() as patch:
        patch.setattr(DockerBackend, "execute", lose_container)
        result = _agent(settings, first, second).run("run", strategy="react", run_id="loss")
    assert result.status == RunStatus.ACTING and "already used" in result.summary, result
    path = settings.workspace_root / "loss" / "hit"
    assert not path.exists()
    snap = read_snapshots(settings.trace_dir, "loss")["loss"]
    assert not snap.approval
    log = next(settings.trace_dir.glob("tool-intents-*.jsonl"))
    assert [json.loads(x)["phase"] for x in log.read_text().splitlines()] == ["pre", "post"]
    next_call = ToolCall(
        id="pause", name="write_file", arguments={"path": "requirements.txt", "content": "ok"}
    )
    settings.sandbox_image = "unavailable:changed"
    continued = _agent(settings, next_call).run(
        "run", run_id="loss", resume_checkpoint_id=snap.checkpoint_id
    )
    assert continued.status == RunStatus.ACTING, continued.summary
    assert path.read_text() == "x"
    assert read_snapshots(settings.trace_dir, "loss")["loss"].approval_id("loss") == "loss:pause"
    assert [json.loads(x)["phase"] for x in log.read_text().splitlines()] == ["pre", "post"] * 2


@pytest.mark.parametrize("mismatch", ["mount", "user"])
def test_mount_mismatch_fails_before_command(tmp_path, docker_image, monkeypatch, mismatch):
    backend = DockerBackend()
    run = backend._run

    def wrong_mount(command):
        result = run(command)
        if command[1:3] == ["container", "inspect"]:
            data = json.loads(result.stdout)
            if mismatch == "user":
                data[0]["Config"]["User"] = "0:0"
            else:
                mount = next(m for m in data[0]["Mounts"] if m["Destination"] == "/workspace")
                mount["RW"] = False
            result.stdout = json.dumps(data)
        return result

    monkeypatch.setattr(backend, "_run", wrong_mount)
    try:
        with pytest.raises(SandboxUnavailable, match="mount mismatch"):
            backend.start(tmp_path)
        assert backend._container is None
    finally:
        backend.stop()


@pytest.mark.parametrize("status", [0, 1, 125])
def test_transport_loss_is_never_a_command_result(tmp_path, monkeypatch, status):
    backend = DockerBackend()
    backend._container = "a" * 64
    backend._root = tmp_path
    monkeypatch.setattr(backend, "_ready", lambda: True)
    calls = []

    def lost(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, status, "partial", "connection lost")

    monkeypatch.setattr(subprocess, "run", lost)
    result = backend.execute(ExecutionRequest(argv=["python", "-V"]))
    assert result.exit_code is None and not backend._rebuilt and len(calls) == 1


def test_protected_check_reuses_evidence_and_shared_quota(ctx, docker_image, monkeypatch):
    ctx.settings.sandbox = "docker"
    ctx.settings.sandbox_image = docker_image
    marker = ctx.settings.trace_dir / "context" / ctx.run_id / "docker-rebuild.used"
    ctx.scratch["docker_rebuild_marker"] = marker
    ctx.workspace.write("test_ok.py", "def test_ok(): assert True\n")
    check = CheckSpec(
        check_id="required",
        name="tests",
        tool="run_tests",
        source="task_meta",
        command_template=["python", "-m", "pytest", "-q", "test_ok.py"],
        protected_inputs=["test_ok.py"],
    )
    state = initial_state(ctx.run_id, "test")
    state["submission"] = {"snapshot_digest": "d", "snapshot_version": 0}
    state["workspace_digest"] = "d"
    original = DockerBackend.execute
    images = []

    def lose_before_pytest(self, request, **options):
        if "pytest" in request.argv:
            images.append(self.image)
            assert self.protected_tests is not None
            _lose(self)
        return original(self, request, **options)

    monkeypatch.setattr(DockerBackend, "execute", lose_before_pytest)
    item, recovered = CompletionGate(ctx, [check])._run_confirmed_check(check, state, 20)
    assert not recovered and item.status == "passed" and marker.is_file()
    other, recovered = CompletionGate(ctx, [check])._run_confirmed_check(check, state, 20)
    assert recovered and other.id == item.id and images == [docker_image]
    with pytest.raises(SandboxUnavailable, match="already used"):
        DockerBackend(rebuild_marker=marker)._reserve_rebuild()


def test_explicit_failure_preserves_stderr_and_argv(tmp_path, docker_image):
    root = tmp_path / "repo,one"
    root.mkdir()
    backend = DockerBackend()
    try:
        backend.start(root)
        arg = "a b; $PATH"
        result = backend.execute(
            ExecutionRequest(
                argv=[
                    "python",
                    "-c",
                    "import sys; sys.stderr.write(sys.argv[1]); sys.exit(1)",
                    arg,
                ]
            )
        )
        assert result.exit_code == 1
        assert result.stderr == arg
    finally:
        backend.stop()


def test_check_container_deleted_after_write_no_replay(ctx, docker_image, monkeypatch):
    ctx.settings.sandbox = "docker"
    ctx.settings.sandbox_image = docker_image
    check = CheckSpec(
        check_id="fixed",
        name="write",
        tool="run_command",
        source="task_meta",
        command_template=[
            "python",
            "-c",
            "import time; open('count','a').write('x'); time.sleep(30)",
        ],
    )
    state = initial_state(ctx.run_id, "test")
    state["submission"] = {"snapshot_digest": "d", "snapshot_version": 0}
    state["workspace_digest"] = "d"
    count = ctx.workspace.root / "count"
    backend = DockerBackend(image=docker_image)
    ctx.scratch["sandbox_backend"] = backend
    interrupts = []
    monkeypatch.setattr("agent.graph.verification.interrupt", interrupts.append)

    def remove_after_write():
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if count.exists() and count.read_bytes() == b"x":
                _lose(backend)
                return
            time.sleep(0.05)
        pytest.fail("check did not write its file")

    try:
        backend.start(ctx.workspace.root)
        with ThreadPoolExecutor(max_workers=1) as pool:
            lost = pool.submit(remove_after_write)
            with pytest.raises(ToolError, match="uncertain prior outcome"):
                CompletionGate(ctx, [check])._run_confirmed_check(check, state, 20)
            lost.result()
        with pytest.raises(ToolError, match="uncertain prior outcome"):
            CompletionGate(ctx, [check])._run_confirmed_check(check, state, 20)
        assert count.read_bytes() == b"x" and not backend._rebuilt
        assert [item["kind"] for item in interrupts] == ["unknown_side_effect"] * 2
    finally:
        backend.stop()
