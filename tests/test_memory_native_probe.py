"""R2 小整改（R2-B01 / R2-B02）的定向测试，全部 mock，不连真实服务。

覆盖两件事：

* **R2-B01**：原生提取探针必须递归覆盖完整 `viking://~/memories`（含 `identity.md`、
  `soul.md` 等根目录文件），并且任何观测不完整（鉴权失败、服务不可达、节点上限截断、
  单文件读取失败）都必须判 blocked、不能判 passed。
* **R2-B02**：恢复演练启动子进程时，用户级 key 只能经环境变量注入，不能出现在 argv。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from agent.memory.openviking_client import OpenVikingClient
from tests.ov_fakes import FakeOpenViking, _ok

REPO_ROOT = Path(__file__).resolve().parents[1]
MEMORIES_ROOT = "viking://~/memories"
IDENTITY = f"{MEMORIES_ROOT}/identity.md"
SOUL = f"{MEMORIES_ROOT}/soul.md"
APP_FACT = f"{MEMORIES_ROOT}/aca/projects/abcdefghij/facts/mem_deadbeef.md"


def _load(name: str, filename: str) -> ModuleType:
    """按文件路径加载脚本模块，避免依赖 scripts/ 是否是包。"""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def probe_module() -> ModuleType:
    return _load("r2_probe_native_extraction", "probe_native_extraction.py")


@pytest.fixture(scope="module")
def drill_module() -> ModuleType:
    return _load("r2_drill_openviking_restore", "drill_openviking_restore.py")


@pytest.fixture
def fake() -> FakeOpenViking:
    return FakeOpenViking()


def _client(fake: FakeOpenViking) -> OpenVikingClient:
    return OpenVikingClient(
        "http://ov.test",
        api_key="test-key",
        timeout=5.0,
        transport=httpx.MockTransport(fake.handler),
    )


# --- R2-B01：快照范围 -----------------------------------------------------
def test_snapshot_covers_full_memory_root(probe_module: ModuleType, fake) -> None:
    """根目录原生文件与应用子树必须同时进入快照。"""
    fake.files[IDENTITY] = "identity body"
    fake.files[SOUL] = "soul body"
    fake.files[APP_FACT] = "---\nschema_version: 1\n---\nfact body"

    snapshot = probe_module._snapshot(_client(fake), MEMORIES_ROOT)

    assert snapshot.complete is True
    assert snapshot.error is None
    assert set(snapshot.entries) == {IDENTITY, SOUL, APP_FACT}
    assert snapshot.entries[IDENTITY]["kind"] == "file"
    assert snapshot.entries[IDENTITY]["size"] > 0
    assert snapshot.entries[IDENTITY]["sha256"]


def test_snapshot_reports_change_outside_app_subtree(
    probe_module: ModuleType, fake
) -> None:
    """只在 `identity.md` 上发生的修改也必须进入 diff（这是旧实现的盲区）。"""
    fake.files[IDENTITY] = "v1"
    fake.files[APP_FACT] = "fact"
    client = _client(fake)
    before = probe_module._snapshot(client, MEMORIES_ROOT)

    fake.files[IDENTITY] = "v2-native-extraction"
    after = probe_module._snapshot(client, MEMORIES_ROOT)

    diff = before.diff(after)
    assert diff["modified"] == [IDENTITY]
    assert diff["added"] == [] and diff["removed"] == []


def test_snapshot_added_native_file_is_reported(
    probe_module: ModuleType, fake
) -> None:
    fake.files[APP_FACT] = "fact"
    client = _client(fake)
    before = probe_module._snapshot(client, MEMORIES_ROOT)

    fake.files[f"{MEMORIES_ROOT}/soul.md"] = "new soul"
    after = probe_module._snapshot(client, MEMORIES_ROOT)

    assert before.diff(after)["added"] == [SOUL]


def test_snapshot_missing_root_counts_as_empty_and_complete(
    probe_module: ModuleType, fake
) -> None:
    """只有明确的 not-found 才有资格被当成空目录。"""
    snapshot = probe_module._snapshot(_client(fake), MEMORIES_ROOT)
    assert snapshot.complete is True
    assert snapshot.count == 0
    assert snapshot.error is None


@pytest.mark.parametrize("status", [401, 403, 503])
def test_snapshot_auth_or_service_error_is_incomplete(
    probe_module: ModuleType, fake, status: int
) -> None:
    """鉴权失败与服务不可达都不能被当成空目录。"""
    fake.ls_status = status
    snapshot = probe_module._snapshot(_client(fake), MEMORIES_ROOT)
    assert snapshot.complete is False
    assert snapshot.error is not None
    assert "ls failed" in snapshot.error


def test_snapshot_read_failure_is_incomplete(probe_module: ModuleType, fake) -> None:
    fake.files[IDENTITY] = "body"
    fake.files[APP_FACT] = "fact"
    fake.fail_read_uris = {APP_FACT}

    snapshot = probe_module._snapshot(_client(fake), MEMORIES_ROOT)

    assert snapshot.complete is False
    assert "read failed" in (snapshot.error or "")


def test_snapshot_truncation_is_incomplete(probe_module: ModuleType, fake) -> None:
    for index in range(3):
        fake.files[f"{MEMORIES_ROOT}/f{index}.md"] = f"body {index}"

    snapshot = probe_module._snapshot(_client(fake), MEMORIES_ROOT, node_limit=3)

    assert snapshot.complete is False
    assert "truncated" in (snapshot.error or "")


# --- R2-B01：判定逻辑 -----------------------------------------------------
def _passed_probe(**overrides: Any) -> dict[str, Any]:
    probe: dict[str, Any] = {
        "configured_extraction_enabled": False,
        "snapshot_complete": True,
        "request_completed": True,
        "task_status": "completed",
        "task_error": None,
        "changed_uris": [],
        "blocked_reason": None,
    }
    probe.update(overrides)
    return probe


def test_evaluate_passes_only_with_complete_comparison(
    probe_module: ModuleType,
) -> None:
    assert probe_module.evaluate(_passed_probe()) == ("passed", None)


def test_evaluate_blocks_on_incomplete_snapshot(probe_module: ModuleType) -> None:
    status, reason = probe_module.evaluate(
        _passed_probe(
            snapshot_complete=False,
            observation_errors=["after: ls failed: OpenVikingUnavailable: down"],
        )
    )
    assert status == "blocked"
    assert "incomplete" in (reason or "")


def test_evaluate_blocks_when_task_never_completes(probe_module: ModuleType) -> None:
    status, _ = probe_module.evaluate(_passed_probe(task_status="running"))
    assert status == "blocked"


def test_evaluate_fails_when_native_write_detected(probe_module: ModuleType) -> None:
    status, reason = probe_module.evaluate(
        _passed_probe(changed_uris=[IDENTITY])
    )
    assert status == "failed"
    assert "without approval" in (reason or "")


def test_evaluate_blocks_when_config_not_false(probe_module: ModuleType) -> None:
    status, _ = probe_module.evaluate(
        _passed_probe(configured_extraction_enabled=True)
    )
    assert status == "blocked"


def test_run_probe_detects_native_extraction_write(
    probe_module: ModuleType, fake
) -> None:
    """端到端负向用例：commit 期间原生写入 identity.md，探针必须判 failed。"""
    fake.files[APP_FACT] = "existing fact"
    fake.native_extraction_writes = (IDENTITY, "identity written by extraction")

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-prefix",
    )

    assert probe["status"] == "failed"
    assert IDENTITY in probe["changed_uris"]
    assert probe["snapshot_complete"] is True
    assert probe["session_cleaned"] is True


def test_run_probe_passes_when_extraction_disabled(
    probe_module: ModuleType, fake
) -> None:
    fake.files[APP_FACT] = "existing fact"

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-prefix-ok",
    )

    assert probe["status"] == "passed"
    assert probe["changed_uris"] == []
    assert probe["before_count"] == probe["after_count"] == 1
    assert probe["snapshot_root"] == MEMORIES_ROOT


def test_run_probe_blocks_when_observation_fails(
    probe_module: ModuleType, fake
) -> None:
    fake.ls_status = 503

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-prefix-broken",
    )

    assert probe["status"] == "blocked"
    assert probe["snapshot_complete"] is False


# --- R2-B03：缺省分支与收尾动作不得放行 ----------------------------------
def test_evaluate_blocks_when_task_id_missing(probe_module: ModuleType) -> None:
    """没有 task_id 无法证明后台副作用已结束，必须 blocked。"""
    status, reason = probe_module.evaluate(_passed_probe(task_status="no_task_id"))
    assert status == "blocked"
    assert "did not reach a completed state" in (reason or "")


def test_evaluate_blocks_when_task_timed_out(probe_module: ModuleType) -> None:
    status, reason = probe_module.evaluate(
        _passed_probe(task_status="completed", task_timed_out=True)
    )
    assert status == "blocked"
    assert "timed out" in (reason or "")


def test_evaluate_blocks_when_session_not_cleaned(probe_module: ModuleType) -> None:
    """探针自己建的 session 没清掉，会污染下一次观测，不能判 passed。"""
    status, reason = probe_module.evaluate(
        _passed_probe(
            session_created=True,
            session_cleaned=False,
            session_cleanup_error="delete_session failed: 503",
        )
    )
    assert status == "blocked"
    assert "not cleaned" in (reason or "")


def test_evaluate_passes_when_session_cleaned(probe_module: ModuleType) -> None:
    assert probe_module.evaluate(
        _passed_probe(session_created=True, session_cleaned=True)
    ) == ("passed", None)


def test_run_probe_blocks_when_commit_has_no_task_id(
    probe_module: ModuleType, fake
) -> None:
    fake.commit_returns_task_id = False

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-no-task-id",
    )

    assert probe["task_id_present"] is False
    assert probe["task_status"] == "no_task_id"
    assert probe["status"] == "blocked"


def test_run_probe_blocks_when_session_cleanup_fails(
    probe_module: ModuleType, fake
) -> None:
    fake.fail_session_delete = True

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-cleanup-fail",
    )

    assert probe["session_cleaned"] is False
    assert probe["status"] == "blocked"
    assert "not cleaned" in (probe["blocked_reason"] or "")


def test_run_probe_passes_and_cleans_session(probe_module: ModuleType, fake) -> None:
    fake.files[APP_FACT] = "existing fact"

    probe = probe_module.run_probe(
        _client(fake),
        snapshot_root=MEMORIES_ROOT,
        extraction_enabled=False,
        timeout_s=5.0,
        run_prefix="r2-test-clean-ok",
    )

    assert probe["status"] == "passed"
    assert probe["session_cleaned"] is True
    assert not fake.sessions

# --- R2-B02：子进程凭据通道 ----------------------------------------------
def test_missing_mapping_child_argv_has_no_api_key(
    drill_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env") or {}
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout='{"missing_mapping_status":"failed"}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    secret = "user-key-should-never-be-in-argv"
    monkeypatch.setenv("ACA_OPENVIKING_API_KEY", "stale-key-from-parent")

    child = drill_module.run_missing_mapping_child(
        url="http://127.0.0.1:1933",
        state_dir=tmp_path,
        evidence=tmp_path / "evidence.json",
        api_key=secret,
    )

    argv = " ".join(captured["cmd"])
    assert secret not in argv
    assert "stale-key-from-parent" not in argv
    assert "--api-key" not in captured["cmd"]
    assert captured["env"]["ACA_OPENVIKING_API_KEY"] == secret
    assert "stale-key-from-parent" not in str(captured["env"])
    assert child.returncode == 1
    assert secret not in child.stdout and secret not in child.stderr


def test_missing_mapping_child_env_only_adds_the_key(
    drill_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["env"] = kwargs.get("env") or {}
        return subprocess.CompletedProcess(cmd, 1, stdout="{}", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("UNRELATED_FLAG", "1")

    drill_module.run_missing_mapping_child(
        url="http://127.0.0.1:1933",
        state_dir=tmp_path,
        evidence=tmp_path / "evidence.json",
        api_key="k",
    )

    assert captured["env"]["UNRELATED_FLAG"] == "1"
    assert captured["env"]["ACA_OPENVIKING_API_KEY"] == "k"


def test_missing_mapping_child_uses_inject_flag(
    drill_module: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 1, stdout="{}", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    drill_module.run_missing_mapping_child(
        url="http://127.0.0.1:1933",
        state_dir=tmp_path,
        evidence=tmp_path / "evidence.json",
        api_key="k",
    )

    assert "--inject-missing-mapping" in captured["cmd"]
    assert str(tmp_path) in captured["cmd"]
    assert captured["cmd"][0] == sys.executable


# --- 探针脚本不再依赖应用事实子树常量 ------------------------------------
def test_probe_snapshot_root_is_full_memories_tree(probe_module: ModuleType) -> None:
    assert probe_module.SNAPSHOT_ROOT == MEMORIES_ROOT
    assert not probe_module.SNAPSHOT_ROOT.endswith("/aca")
    source = (REPO_ROOT / "scripts" / "probe_native_extraction.py").read_text(
        encoding="utf-8"
    )
    assert "MEMORY_ROOT" not in source


def test_fake_ls_supports_recursive(probe_module: ModuleType, fake) -> None:
    """守卫：fake 的递归语义必须与真实端点一致，否则定向测试没有意义。"""
    fake.files[APP_FACT] = "fact"
    flat = fake.handler(
        httpx.Request("GET", "http://ov.test/api/v1/fs/ls", params={"uri": MEMORIES_ROOT})
    )
    deep = fake.handler(
        httpx.Request(
            "GET",
            "http://ov.test/api/v1/fs/ls",
            params={"uri": MEMORIES_ROOT, "recursive": "true"},
        )
    )
    assert flat.status_code == 404
    assert deep.status_code == 200
    assert deep.json()["result"][0]["uri"] == APP_FACT
    _ = _ok  # 保持导入用于形状一致性检查
