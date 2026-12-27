import pytest

from evals.strategy_eval import RoleClient


def test_strict_script():
    task = {"actions": [{"text": "test"}], "expect_summary": False}
    llm = RoleClient(task, "react")
    with pytest.raises(ValueError, match="unused"):
        llm.verify()
    assert llm.complete(system="", messages=[], tools=["act"]).text == "test"
    llm.verify()
    with pytest.raises(ValueError, match="unexpected"):
        llm.complete_structured(schema_name="observation", system="", messages=[])
    with pytest.raises(ValueError, match="unexpected"):
        llm.verify()


def test_scripted_metrics_are_not_pricing_data():
    from types import SimpleNamespace

    from evals.runner import RunFacts
    from evals.strategy_eval import phase_costs

    facts = RunFacts(calls=[{"phase": "observe", "usd": 0.0}])
    report = SimpleNamespace(model="scripted", outcomes=[SimpleNamespace(facts=facts)])
    assert phase_costs(report) == {"observe": {"requests": 1}}
    facts.progress = [
        {"iteration": 1, "no_progress_streak": 2},
        {"iteration": 2, "no_progress_streak": 0},
    ]
    facts.recovery_rounds = [1]
    assert facts.execution_metrics()["recoveries_with_later_progress"] == 1


def test_strategy_arguments():
    from evals.runner import main

    for args in [
        ["--strategy", "bad"],
        ["--strategy", "react", "--ablation", "A"],
        ["--compare-strategies", "react,react"],
        ["--compare-strategies", "legacy,react", "--ablation", "D"],
    ]:
        with pytest.raises(SystemExit) as stop:
            main(args)
        assert stop.value.code == 2
