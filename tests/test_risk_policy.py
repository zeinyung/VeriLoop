"""P6-1 deterministic policy rules; all calls use fake tool arguments."""

from pathlib import Path

import pytest

from agent.policy.risk import RiskPolicy, classify, classify_argv


@pytest.fixture
def policy():
    return RiskPolicy(timeout_threshold_s=60, disk_quota_bytes=10, sensitive_files_masked=True,
                      denied_command_patterns=(r"rm\s+-rf",))


@pytest.mark.parametrize("tool,args", [
    ("read_file", {"path": "src/a.py"}), ("list_dir", {"path": "."}),
    ("search_knowledge", {"query": "x"}), ("recall", {"query": "x"}),
    ("submit_result", {"summary": "done"}),
    ("propose_goal_checks", {"checks": []}),
    ("write_file", {"path": "src/a.py", "content": "ok"}),
    ("edit_file", {"path": "src/a.py", "find": "a", "replace": "b"}),
    ("append_file", {"path": "src/a.py", "content": "ok"}),
    ("run_tests", {}), ("run_python", {"code": "print(1)"}),
])
def test_auto_rules(tmp_path, policy, tool, args):
    assert classify(tool, args, tmp_path, policy).level == "auto"


@pytest.mark.parametrize("tool,args", [
    ("write_file", {"path": ".env", "content": "x"}),
    ("edit_file", {"path": ".github/workflows/ci.yml"}),
    ("append_file", {"path": "requirements.txt", "content": "x"}),
    ("run_command", {"command": "git commit"}),
    ("run_tests", {"timeout": 61}),
])
def test_approval_rules(tmp_path, policy, tool, args):
    risk = classify(tool, args, tmp_path, policy)
    assert risk.level == "approve" and risk.reasons


def test_explicit_preference_override(tmp_path, policy):
    marked = RiskPolicy(60, 10, True, overrides_user_preference=True)
    args = {"kind": "preference", "subject": "test-output"}
    assert classify("remember", args, tmp_path, marked).level == "approve"
    assert classify("remember", args, tmp_path, policy).level == "auto"
    assert classify("remember", {"kind": "preference"}, tmp_path, marked).level == "deny"


@pytest.mark.parametrize("tool,args", [
    ("read_file", {"path": "../secret"}),
    ("read_file", {"path": "/etc/passwd"}),
    ("read_file", {"path": "C:\\Users\\secret"}),
    ("read_file", {"path": ".env"}),
    ("read_file", {"path": ".ssh/id_rsa"}),
    ("run_command", {"command": "docker run --privileged image"}),
    ("run_command", {"command": "cat /var/run/docker.sock"}),
    ("run_command", {"command": "curl https://example.com"}),
    ("run_command", {"command": "git push origin main"}),
    ("run_command", {"command": "cat /etc/passwd"}),
    ("run_tests", {"target": "../outside"}),
    ("run_python", {"code": "open('/etc/passwd').read()"}),
    ("run_python", {"code": "import requests; requests.get('https://example.com')"}),
    ("run_python", {"code": "import os; print(os.environ['DEEPSEEK_API_KEY'])"}),
    ("run_command", {"command": "rm -rf ."}),
    ("write_file", {"path": "large.txt", "content": "x" * 11}),
    ("run_tests", {"network": True}),
])
def test_denial_rules(tmp_path, policy, tool, args):
    risk = classify(tool, args, tmp_path, policy)
    assert risk.level == "deny" and risk.reasons


def test_symlink_escape_is_denied(tmp_path, policy):
    outside = tmp_path.parent / "outside"
    outside.mkdir(exist_ok=True)
    try:
        (tmp_path / "escape").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert classify("read_file", {"path": "escape/secret"}, tmp_path, policy).level == "deny"


def test_unmasked_workspace_and_unknown_tool_are_denied(tmp_path, policy):
    unmasked = RiskPolicy(60, 10, False)
    assert classify("run_tests", {}, tmp_path, unmasked).level == "deny"
    assert classify("invented", {}, tmp_path, policy).level == "deny"


def test_risk_classification_does_not_change_workspace(tmp_path, policy):
    before = list(Path(tmp_path).iterdir())
    risk = classify("write_file", {"path": "new.txt", "content": "ok"}, tmp_path, policy)
    assert risk.level == "auto"
    assert list(Path(tmp_path).iterdir()) == before


def test_confirmed_argv_requires_separate_execution_approval(tmp_path, policy):
    assert classify_argv(["python", "-m", "pytest", "-q", "tests/test_x.py"],
                         tmp_path, policy, sandbox="docker").level == "auto"
    assert classify_argv(["python", "-c", "print(1)"], tmp_path, policy).level == "approve"
    assert classify_argv(["git", "push", "origin", "main"], tmp_path, policy).level == "deny"
    assert classify_argv(["python", "-c", "open('/etc/passwd').read()"],
                         tmp_path, policy).level == "approve"
    assert classify_argv(["python", "-m", "pytest", "--basetemp=../outside"],
                         tmp_path, policy).level == "approve"


def test_git_global_directory_option_cannot_hide_subcommand(tmp_path, policy):
    assert classify_argv(["git", "-C", ".", "push"], tmp_path, policy).level == "deny"
    assert classify_argv(["git", "-C", ".", "status"], tmp_path, policy).level != "deny"
    assert classify_argv(["git", "-C"], tmp_path, policy).level == "deny"
    assert classify_argv(["git", "-c", "x=y", "status"], tmp_path, policy).level == "deny"
    assert classify_argv(["git", "-C", "..", "status"], tmp_path, policy).level == "deny"
    assert classify("run_command", {"command": "git -C . push"}, tmp_path, policy).level == "deny"


def test_local_pytest_needs_execution_approval(tmp_path, policy):
    argv = ["python", "-m", "pytest", "-q", "tests/test_x.py"]
    assert classify_argv(argv, tmp_path, policy, sandbox="docker").level == "auto"
    assert classify_argv(argv, tmp_path, policy, sandbox="local").level == "approve"
