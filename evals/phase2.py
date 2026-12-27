"""Design and analysis of the phase 2 paired experiment. No model access."""

from collections import Counter, defaultdict
from random import Random
from statistics import fmean

from agent.graph.strategy import VARIANTS
from evals.experiment_store import rows, save

ARMS = ("legacy_v1", "legacy_v2", "react", "plan_execute", "auto_v1", "auto_v2")
PRIMARY = (("legacy_v1", "legacy_v2"), ("auto_v1", "auto_v2"))
SECONDARY = (("react", "auto_v2"), ("plan_execute", "auto_v2"), ("legacy_v2", "auto_v2"))
ABLATIONS = {
    "auto": ["react", "auto_actor", "auto_recovery", "auto_v2", "auto_direct"],
    "legacy": ["legacy_v1", "legacy_objective", "legacy_review", "legacy_v2"],
}
# Cumulative ceilings, in dollars and active minutes. Individual authorizations may be lower.
LIMITS = {"pilot": (1.44, 360), "screening": (10.08, 2520), "replication": (27.36, 6840)}


def schedule(pilot, formal, seed):
    if len(pilot) != 4 or len(formal) != 24 or len({t["id"] for t in pilot + formal}) != 28:
        raise ValueError("phase 2 requires four pilot and 24 distinct formal tasks")
    rng = Random(seed)
    result = []
    base = rng.sample(formal, len(formal))
    for repeat, stage in enumerate(("pilot", "screening", "replication", "replication")):
        tasks = base if repeat else pilot
        for task in rng.sample(tasks, len(tasks)):
            offset = (tasks.index(task) + repeat) % len(ARMS)
            block = f"{task['id']}-{max(1, repeat)}"
            for pos, variant in enumerate(ARMS[offset:] + ARMS[:offset], 1):
                strategy = next(k for k, variants in VARIANTS.items() if variant in variants)
                result.append(
                    dict(
                        trial_id=f"{block}-{variant}",
                        task_id=task["id"],
                        block=block,
                        difficulty=task.get("difficulty", "pilot"),
                        strategy=strategy,
                        variant=variant,
                        position=pos,
                        repeat=max(1, repeat),
                        stage=stage,
                    )
                )
    return result


def paired(data, base, candidate, seed, n):
    by_task = defaultdict(lambda: defaultdict(list))
    for row in data:
        by_task[row["difficulty"], row["task_id"]][row["variant"]].append(int(row["trusted"]))
    strata = defaultdict(list)
    for (level, _), arms in sorted(by_task.items()):
        if not arms[base] or len(arms[base]) != len(arms[candidate]):
            raise ValueError("unpaired observations")
        strata[level].append(fmean(arms[candidate]) - fmean(arms[base]))
    delta = sum(strata.values(), [])
    if not delta:
        return {}
    rng = Random(seed)
    samples = sorted(
        sum(sum(rng.choices(v, k=len(v))) for v in strata.values()) / len(delta) for _ in range(n)
    )
    observed = abs(sum(delta))
    extreme = sum(
        abs(sum(x if rng.getrandbits(1) else -x for x in delta)) >= observed - 1e-10
        for _ in range(n)
    )
    return dict(
        tasks=len(delta),
        gain=fmean(delta),
        interval=[samples[int(0.025 * n)], samples[int(0.975 * n)]],
        p=(extreme + 1) / (n + 1),
        layers={k: fmean(v) for k, v in strata.items()},
        wins=sum(x > 0 for x in delta),
        ties=delta.count(0),
        losses=sum(x < 0 for x in delta),
    )


def qualify(test, old, new, policy):
    if not test or test["tasks"] != 24 or test["ties"] == test["tasks"]:
        return False
    if (
        new["false_success_rate"] != 0
        or not old["cost_per_delivery"]
        or new["cost_per_delivery"] is None
    ):
        return False
    if (
        new["p90_s"] > old["p90_s"] * (1 + policy["p90_increase"])
        or min(test["layers"].values()) < -policy["max_layer_loss"]
    ):
        return False
    ratio = new["cost_per_delivery"] / old["cost_per_delivery"]
    lower = test["interval"][0]
    gain = (
        test["gain"] >= policy["min_gain"]
        and lower > 0
        and test["holm"] < policy["alpha"]
        and ratio <= 1 + policy["cost_increase"]
    )
    return gain or (ratio <= 1 - policy["cost_saving"] and lower >= -policy["max_loss"])


def report(directory, manifest, plan, data):
    from evals.analysis import describe

    counts = Counter(r["block"] for r in data)
    formal = [r for r in data if r["stage"] != "pilot"]
    paired_rows = [r for r in formal if counts[r["block"]] == 6]

    def group(records):
        result = {}
        for arm in ARMS:
            sample = [r for r in records if r["variant"] == arm]
            summary = describe(sample, manifest["rates"])
            summary["decisions"] = Counter(
                f"{e['phase']}/{e.get('source', '')}/{e['decision']}"
                for r in sample
                for e in r["reviews"]
                if "decision" in e
            )
            summary["r5"] = sum(r["recovery_rules"].count("R5") for r in sample)
            if arm == "auto_v2":
                summary["auto"]["eligible"] = sum(
                    any(
                        e["phase"] == "strategy_decision"
                        and e.get("decision") in ("approved", "rejected", "unavailable")
                        for e in r["reviews"]
                    )
                    for r in sample
                )
            summary["switch_sources"] = Counter(
                r["strategy_reason"] for r in sample if r["switches"]
            )
            summary["step_advances"] = Counter(
                "observer" if e["reviewed"] else "objective"
                for r in sample
                for e in r["reviews"]
                if e["phase"] == "complete_step" and e.get("decision") == "approved"
            )
            summary["layers"] = {
                level: fmean(r["trusted"] for r in sample if r["difficulty"] == level)
                for level in sorted({r["difficulty"] for r in sample})
            }
            summary["replays"] = sum(r["replays"] for r in sample)
            result[arm] = summary
        return result

    policy = manifest["policy"]
    tests = {
        f"{b}-{a}": paired(paired_rows, a, b, manifest["seed"], policy["bootstrap"])
        for a, b in PRIMARY + SECONDARY
    }
    main = [tests[f"{b}-{a}"] for a, b in PRIMARY if tests[f"{b}-{a}"]]
    adjusted = 0.0
    for i, test in enumerate(sorted(main, key=lambda t: t["p"])):
        adjusted = max(adjusted, min(1.0, test["p"] * (len(PRIMARY) - i)))
        test["holm"] = adjusted
    ledger = rows(directory / "budget.jsonl")
    pending = set()
    settled = Counter()
    known = 0
    for entry in ledger:
        if entry["kind"] == "reserve":
            pending.add(entry["id"])
        elif entry["kind"] == "settle":
            pending.remove(entry["id"])
            known += entry["amount"]
            settled[entry["trial"]] += entry["amount"]
    summary = group(formal)
    complete = (
        len(plan) == len(data) == 456
        and len(paired_rows) == 432
        and not pending
        and all(abs(settled[r["attempt"]] / 1e6 - r["usd"]) < 1e-7 for r in data)
        and not any(directory.glob("trials/*/incident.json"))
        and all(
            r["external_resolved"] is not None
            and not r["infrastructure"]
            and not r["approval_violations"]
            and not r["isolation_violations"]
            for r in data
        )
    )
    candidates = [
        b
        for a, b in PRIMARY
        if complete and qualify(tests[f"{b}-{a}"], summary[a], summary[b], policy)
    ]
    result = dict(
        complete=complete,
        formal=summary,
        pilot=group([r for r in data if r["stage"] == "pilot"]),
        tests=tests,
        known_usd=known / 1e6,
        excluded_attempt_usd=(known - sum(settled[r["attempt"]] for r in data)) / 1e6,
        unsettled=len(pending),
        candidates=candidates,
        requires_holdout=True,
        default_changed=False,
    )
    save(directory / "phase2-comparison.json", result)
    return result
