"""Task takeover policy without a model, graph invocation, or filesystem lock."""

import pytest

from agent.run_recovery import effective_settings, recovery_blocker, supported_snapshot
from agent.runtime_state import Snapshot


def checkpoint(settings, **changes):
    workspace = str(settings.workspace_root)
    values = {
        "task": "inspect",
        "trusted_run": {
            "version": 1,
            "workspace": workspace,
            "run_id": "one",
            "checks": [],
            "protected_tests": {},
        },
        "branch:to:act": None,
        "iterations": 2,
        "deadline_at": 100,
        "usage": {"usd": 0.2},
        **changes,
    }
    snap = Snapshot("cid", values, False)
    assert supported_snapshot(snap, "one", workspace)
    return snap


@pytest.mark.parametrize(
    ("old", "current", "expected"),
    [(0, 0, 0), (0, 2, 2), (2, 0, 2), (1.5, 3, 1.5), (1.5, 1, 1)],
)
def test_limits_cannot_increase(settings, old, current, expected):
    settings.usd_budget = current
    settings.max_iterations = 50
    assert effective_settings(settings, {}) is settings
    trusted = {"limits": {"max_iterations": 20, "usd_budget": old}}
    effective = effective_settings(settings, trusted)
    assert effective.max_iterations == 20 and effective.usd_budget == expected
    assert (settings.max_iterations, settings.usd_budget) == (50, current)
    settings.max_iterations = 10
    assert effective_settings(settings, trusted).max_iterations == 10


def test_admission_preserves_last_round_and_deadline(settings):
    snap = checkpoint(settings)
    assert recovery_blocker(snap, settings, 99) is None
    assert recovery_blocker(snap, settings, 100) == "deadline_exceeded"
    settings.usd_budget = 0.2
    assert recovery_blocker(snap, settings, 99)
    settings.usd_budget = 0
    settings.max_iterations = 2
    assert recovery_blocker(snap, settings, 99)
    del snap.values["branch:to:act"]
    assert recovery_blocker(snap, settings, 99) == "no_continuation"
    snap.values["branch:to:collect_results"] = None
    assert recovery_blocker(snap, settings, 99) is None
    snap.values["trusted_run"]["sandbox"] = "docker"
    assert recovery_blocker(snap, settings, 99) == "sandbox_changed"


def test_invalid_limits_fail_closed(settings):
    snap = checkpoint(settings)
    snap.values["trusted_run"].update(project="one", limits={"max_iterations": -1, "usd_budget": 0})
    assert not supported_snapshot(snap, "one", str(settings.workspace_root))
