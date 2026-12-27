import threading
from types import SimpleNamespace

from agent.types import RunStatus
from server.runs import RunManager


def test_active_records_survive_history_limit(monkeypatch):
    monkeypatch.setattr("server.runs.MAX_KEPT_RUNS", 1)
    started = threading.Event()
    release = threading.Event()

    class SlowAgent:
        def run(self, *args, **kwargs):
            started.set()
            assert release.wait(15)
            return SimpleNamespace(status=RunStatus.ACTING)

    manager = RunManager(SlowAgent, max_workers=1)
    try:
        records = [manager.start("task") for _ in range(3)]
        assert started.wait(10)
        assert all(manager.get(r.id) is r for r in records)
        release.set()
        for r in records:
            r.future.result(timeout=10)
        assert manager.list() == records[-1:]
    finally:
        release.set()
        manager.shutdown()
