from collections import Counter

from evals.experiment import POLICY, SEED
from evals.experiment_grading import suites
from evals.phase2 import ARMS, paired, qualify, schedule


def test_balanced_frozen_schedule():
    tasks = suites(phase2=True)
    plan = schedule(*tasks, SEED)
    assert plan == schedule(*tasks, SEED)
    assert len({r["trial_id"] for r in plan}) == 456
    assert Counter(r["stage"] for r in plan) == {"pilot": 24, "screening": 144, "replication": 288}
    assert set(
        Counter((r["variant"], r["position"]) for r in plan if r["stage"] != "pilot").values()
    ) == {12}
    for task in tasks[1]:
        rows = [r for r in plan if r["task_id"] == task["id"]]
        assert Counter(r["variant"] for r in rows) == dict.fromkeys(ARMS, 3)
        assert "test_public.py" not in task["reference"] and "test_public.py" not in task["mutant"]


def test_paired_unit_and_veto():
    data = [
        {**r, "trusted": r["variant"] == "auto_v2"}
        for r in schedule(*suites(True), SEED)
        if r["stage"] != "pilot"
    ]
    test = paired(data, "auto_v1", "auto_v2", SEED, 1000)
    assert test["tasks"] == 24 and test["wins"] == 24 and test["interval"] == [1, 1]
    old = {"cost_per_delivery": 1, "p90_s": 60}
    new = {**old, "false_success_rate": 0}
    test["holm"] = test["p"] * 2
    assert qualify(test, old, new, POLICY)
    assert not qualify(test, old, {**new, "false_success_rate": 0.01}, POLICY)
    tied = paired(data, "legacy_v1", "legacy_v2", SEED, 1000)
    assert not qualify(tied, old, {**new, "cost_per_delivery": 0.5}, POLICY)


def test_offline_six_arm_report(tmp_path):
    import json

    from evals.analysis import report
    from evals.experiment_store import save
    from tests.test_experiment import outcome

    plan = schedule(*suites(True), SEED)
    save(tmp_path / "schedule.json", plan)
    save(
        tmp_path / "manifest.json",
        {"version": 2, "rates": [1, 2, 1], "seed": SEED, "policy": {**POLICY, "bootstrap": 500}},
    )
    assert not report(tmp_path)["complete"]
    ledger, trials = [], []
    for spec in plan:
        key = spec["trial_id"]
        for kind in ("reserve", "settle"):
            ledger.append(json.dumps(dict(kind=kind, id=key, trial=key, amount=20000)))
        ok = spec["variant"] == "auto_v2" or spec["task_id"].endswith("1")
        row = dict(outcome(spec, ok), reviews=[], recovery_rules=[], replays=0)
        if spec["stage"] == "pilot":
            row.update(status="succeeded", external_resolved=False, trusted=False)
        trials.append(json.dumps(row))
    (tmp_path / "trials.jsonl").write_text("\n".join(trials) + "\n", encoding="utf8")
    assert not report(tmp_path)["candidates"]
    (tmp_path / "budget.jsonl").write_text("\n".join(ledger) + "\n", encoding="utf8")
    result = report(tmp_path)
    assert result["complete"] and result["candidates"] == ["auto_v2"]
    assert result["pilot"]["auto_v2"]["false_success_rate"] == 1
    assert result["formal"]["auto_v2"]["false_success_rate"] == 0
    assert result["requires_holdout"] and not result["default_changed"]
