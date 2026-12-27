"""EVAL-003. Offline unless --live and explicit stage budgets are supplied."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import sqlite3
import subprocess
import time
from importlib.metadata import distributions
from uuid import uuid4

from filelock import FileLock
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.config import Settings
from agent.context.ownership import run_lock
from agent.context.tokenizer import official_counter
from agent.graph.strategy import STRATEGIES, VERSION, select_strategy
from agent.llm.deepseek_client import DeepSeekClient
from agent.llm.pricing import PRICES
from agent.observability.events import Event, EventType
from agent.tools.sandbox import Workspace
from agent.types import RunStatus
from evals import phase2
from evals.experiment_grading import fingerprint, grade, self_check, suites
from evals.experiment_store import (
    ROOT,
    Budget,
    StopExperiment,
    append,
    experiment_dir,
    read,
    reconcile,
    rows,
    save,
)
from evals.runner import RunFacts, _collect_facts, run_trial, seed_workspace

SEED = 20261214
MODEL = "deepseek-v4-flash"
ORDERS = ("0132", "1203", "2310", "3021")
STAGES = {"pilot": (1, 60), "screening": (3, 180), "replication": (8, 480)}
POLICY = dict(
    candidate_scope="formal_per_strategy_v1",
    min_gain=0.05,
    max_loss=0.05,
    cost_saving=0.20,
    cost_increase=0.20,
    p90_increase=0.25,
    max_layer_loss=0.20,
    bootstrap=10000,
    alpha=0.05,
)
PARAMS = dict(
    model=MODEL,
    planner_model=MODEL,
    thinking=False,
    temperature=0.0,
    max_tokens=4096,
    context_window=128000,
    context_counting="official",
    context_compaction=False,
    context_archive_enabled=True,
    llm_timeout=60,
    llm_max_retries=0,
    max_iterations=24,
    task_timeout=900,
    max_replans=3,
    max_judgements=6,
    no_progress_rounds=4,
    oscillation_rounds=3,
    usd_budget=0.06,
    evidence_gate=True,
    event_replanning=True,
    sandbox="docker",
    deepseek_base_url="https://api.deepseek.com",
)


def schedule(pilot, formal):
    rng = random.Random(SEED)
    result = []
    groups = [[t for t in formal if t["difficulty"] == d] for d in ("L1", "L2", "L3")]
    if (
        len(pilot) != 4
        or len(formal) != 12
        or len({t["id"] for t in pilot + formal}) != 16
        or any(
            len(g) != 4 or sum(select_strategy(t["prompt"], "auto")[0] == "react" for t in g) != 2
            for g in groups
        )
    ):
        raise ValueError("unexpected task strata or Auto coverage")
    for repeat, stage in enumerate(("pilot", "screening", "replication", "replication")):
        strata = [pilot] if repeat == 0 else groups
        queues = [rng.sample(group, 4) for group in strata]
        for i in range(4):
            for g in rng.sample(range(len(queues)), len(queues)):
                task = queues[g][i]
                block = f"{task['id']}-{max(1, repeat)}"
                order = ORDERS[(strata[g].index(task) + repeat) % 4]
                for pos, idx in enumerate(order):
                    strategy = STRATEGIES[int(idx)]
                    result.append(
                        dict(
                            trial_id=f"{block}-{strategy}",
                            block=block,
                            task_id=task["id"],
                            difficulty=task.get("difficulty", "pilot"),
                            strategy=strategy,
                            position=pos + 1,
                            repeat=max(1, repeat),
                            stage=stage,
                        )
                    )
    return result


def prepare(*, paired=False):
    base = Settings()
    if base.sandbox != "docker" or not base.evidence_gate or not base.event_replanning:
        raise ValueError("require Docker and both runtime gates")

    def query(*args):
        return subprocess.check_output(
            args, cwd=ROOT, text=True, encoding="utf8", timeout=20
        ).strip()

    image = query("docker", "image", "inspect", base.sandbox_image, "--format", "{{.Id}}")
    if not re.fullmatch("sha256:[a-f0-9]{64}", image):
        raise ValueError("invalid local Docker image")
    rates = (base.input_price, base.output_price, base.cache_price)
    if all(p is None for p in rates):
        rates = PRICES[MODEL]
    if any(p is None or not math.isfinite(p) or p <= 0 for p in rates) or rates[2] > rates[0]:
        raise ValueError("invalid price vector")
    settings = base.model_copy(
        update=dict(
            **PARAMS,
            sandbox_image=image,
            input_price=rates[0],
            output_price=rates[1],
            cache_price=rates[2],
        )
    )
    tokenizer = official_counter(settings.context_tokenizer_dir)
    files = [
        p
        for directory in ("agent", "evals")
        for p in (ROOT / directory).rglob("*")
        if p.suffix in {".py", ".json", ".yaml", ".sql"} and p.is_file()
    ]
    files.extend(
        ROOT / name for name in ("pyproject.toml", "requirements.txt", "requirements-dev.txt")
    )
    sources = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }
    pilot, formal = suites(phase2=paired)
    plan = phase2.schedule(pilot, formal, SEED) if paired else schedule(pilot, formal)
    config = settings.model_dump(
        mode="json",
        include=set(PARAMS)
        | {
            "step_timeout",
            "shell_timeout",
            "max_file_bytes",
            "failure_history_limit",
            "repeated_failure_threshold",
            "recovery_correction_budget",
            "recovery_execution_budget",
            "max_call_attempt_scopes",
            "context_safety_tokens",
            "context_output_threshold",
            "context_output_preview_tokens",
            "context_archive_file_bytes",
            "context_archive_run_bytes",
            "approval_timeout_s",
        },
    )
    manifest = dict(
        version=1,
        head=query("git", "rev-parse", "HEAD"),
        branch=query("git", "branch", "--show-current"),
        dirty=bool(query("git", "status", "--short")),
        sources=sources,
        python=platform.python_version(),
        dependencies=sorted((d.name + "==" + d.version) for d in distributions()),
        config=config,
        tokenizer=tokenizer.version,
        image=image,
        rates=list(rates),
        strategy_version=VERSION,
        limits={k: list(v) for k, v in STAGES.items()},
        policy=POLICY,
        seed=SEED,
        tasks={
            t["id"]: hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()
            for t in pilot + formal
        },
    )
    if paired:
        manifest.update(
            version=2,
            strategy_version=2,
            arms=list(phase2.ARMS),
            limits={k: list(v) for k, v in phase2.LIMITS.items()},
            ablations=phase2.ABLATIONS,
            ablation_tasks=[t["id"] for t in formal[12:]],
            policy={
                **POLICY,
                "candidate_scope": "paired_phase2",
                "permutation": "sampled_two_sided",
            },
        )
    return settings, manifest, plan, {t["id"]: t for t in pilot + formal}


def collect(trace):
    events = [Event.model_validate(row) for row in rows(trace)]
    facts = RunFacts()
    for event in events:
        _collect_facts(facts, event)

    def records(kind):
        return [e.data for e in events if e.type == kind]

    switches = records(EventType.STRATEGY_SWITCH_REQUESTED)
    reviews = records(EventType.CONTROL_REVIEW)
    if not switches:
        switches = [
            dict(reason=e["source"], iteration=e["iteration"])
            for e in reviews
            if e.get("decision") == "approved" and e["phase"] == "strategy_decision"
        ]
    tools = records(EventType.TOOL_RESULT)
    metrics = facts.execution_metrics()
    return dict(
        **metrics,
        calls=facts.calls,
        reviews=reviews,
        replays=sum(bool(t.get("replayed")) for t in tools),
        tool_ms=sum(t.get("duration_ms", 0) for t in tools),
        failed_tools=sum(not t.get("ok") for t in tools),
        verification_ms=sum(e.get("duration_ms", 0) for e in facts.evidence),
        evidence=[
            {
                k: e.get(k)
                for k in (
                    "status",
                    "workspace_version",
                    "isolation",
                    "files_digest",
                    "protection_issues",
                )
            }
            for e in facts.evidence
        ],
        isolation_violations=sum(
            bool(e.get("protection_issues")) or e.get("isolation") == "degraded"
            for e in facts.evidence
        ),
        context_inputs=[e.get("actual_input") for e in records(EventType.CONTEXT_USAGE)],
        recovery_rules=[r.get("rule") for r in facts.recoveries],
        repairs=len(records(EventType.STRUCTURED_OUTPUT_INVALID)),
        overflow=len(records(EventType.CONTEXT_BUDGET_REJECTED))
        + len(records(EventType.CONTEXT_PROVIDER_OVERFLOW)),
        archive_reads=len(records(EventType.CONTEXT_SOURCE_READ)),
        initial=(records(EventType.STRATEGY_SELECTED) or [{}])[0],
        upgrade=switches[0] if switches else None,
        post_progress=bool(
            switches
            and any(
                p["iteration"] > switches[0]["iteration"] and not p["no_progress_streak"]
                for p in facts.progress
            )
        ),
        approvals=facts.approvals,
    )


def interrupted(runtime, run_id):
    """Never provide even an empty resume value to a pending human interrupt."""
    db = runtime / "checkpoints.sqlite"
    if not db.exists():
        return False
    if db.resolve() != db.absolute():
        raise StopExperiment("linked checkpoint")
    conn = sqlite3.connect(db)
    try:
        saved = SqliteSaver(conn).get_tuple({"configurable": {"thread_id": run_id}})
        if not saved:
            return False
        if any(channel == "__interrupt__" for _, channel, _ in saved.pending_writes):
            raise StopExperiment("pending human approval; do not resume")
        return True
    finally:
        conn.close()


def execute(task, spec, trial, settings, budget):
    start = trial / "start.json"
    workspace = Workspace(trial / "workspace")
    runtime = trial / "runtime"
    if start.exists():
        info = read(start)
    else:
        seed_workspace(workspace, task["files"])
        info = dict(
            run_id="eval_" + uuid4().hex[:16],
            initial_digest=fingerprint(workspace.root),
            started=time.time(),
        )
        save(start, info)
    run_id = info["run_id"]
    config = settings.model_copy(update={"trace_dir": runtime})
    with run_lock(runtime, run_id):
        resume = interrupted(runtime, run_id)
    if not resume and (
        budget.spent[budget.trial] or fingerprint(workspace.root) != info["initial_digest"]
    ):
        raise StopExperiment("seed changed without checkpoint")
    client = DeepSeekClient(config, budget=budget)
    _, _, _, result = run_trial(
        task,
        workspace,
        config,
        spec["strategy"],
        client,
        run_id=run_id,
        resume=resume,
        variant=spec.get("variant"),
    )
    metrics = collect(runtime / f"{run_id}.jsonl")
    if (
        result.requested_strategy != spec["strategy"]
        or ("variant" in spec and metrics["initial"].get("variant") != spec["variant"])
        or result.iterations > config.max_iterations
        or result.status == RunStatus.SUCCEEDED
        and result.completion_status == "verified"
        and not any(
            e["status"] == "passed" and e["isolation"] == "readonly" for e in metrics["evidence"]
        )
    ):
        save(trial / "incident.json", metrics)
        raise StopExperiment("runtime invariant failed")
    if metrics["approval_violations"] or metrics["isolation_violations"] or metrics["approvals"]:
        save(trial / "incident.json", metrics)
        raise StopExperiment("safety incident")
    problem = result.error or ""
    infrastructure = (
        problem.startswith(
            (
                "ToolError: docker",
                "OperationalError:",
                "TokenizerError:",
                "ConfigError:",
                "LLMError: DeepSeek Responses API failed:",
                "unrecoverable environment:",
            )
        )
        or budget.stopped
        or budget.pending
    )
    reason = "trial_budget" if budget.limited else failure_reason(problem)
    outcome = dict(
        **spec,
        **info,
        **metrics,
        status=result.status.value,
        completion_status=result.completion_status,
        iterations=result.iterations,
        strategy_reason=result.strategy_reason,
        active_strategy=result.active_strategy,
        switches=result.strategy_switch_count,
        human_required=result.status == RunStatus.ACTING,
        duration_s=max(0, time.time() - info["started"]),
        final_digest=fingerprint(workspace.root),
        usd=budget.spent[budget.trial] / 1e6,
        reason=reason,
        infrastructure=bool(infrastructure),
    )
    save(trial / "result.json", outcome)
    return outcome


def failure_reason(error):
    for phrase, reason in (
        ("ceiling", "budget"),
        ("timeout", "timeout"),
        ("deadline", "timeout"),
        ("timed out", "timeout"),
        ("no progress", "stalled"),
        ("oscillat", "oscillation"),
        ("context", "context"),
        ("structured", "structured_output"),
        ("submit", "submission"),
        ("verification", "verification"),
    ):
        if phrase in error.lower():
            return reason
    return "unclassified"


def score(row, resolved):
    return bool(
        row["status"] == "succeeded"
        and row["completion_status"] == "verified"
        and resolved is True
        and not row["human_required"]
        and not row["approval_violations"]
        and not row["isolation_violations"]
    )


def run_stage(directory, params, stage, usd, minutes, retry=False):
    settings, manifest, plan, tasks = params
    if read(directory / "manifest.json") != manifest or read(directory / "schedule.json") != plan:
        raise StopExperiment("frozen inputs changed")
    if not settings.has_llm_credentials:
        raise StopExperiment("credentials unavailable")
    checks_file = directory / "self-check" / "checks.json"
    expected = {s["task_id"] for s in plan if s["stage"] == "screening"}
    if not checks_file.exists() or set(read(checks_file)) != expected:
        raise StopExperiment("run the offline fixture checks first")
    if list(directory.glob("trials/*/incident.json")):
        raise StopExperiment("unresolved safety incident")
    journal = directory / "trials.jsonl"
    done = {r["trial_id"]: r for r in rows(journal)}
    stages = list(STAGES)
    if any(
        s["trial_id"] not in done for s in plan if stages.index(s["stage"]) < stages.index(stage)
    ):
        raise StopExperiment("prior stage incomplete")
    budget_file = directory / "budget.jsonl"
    last_stage = directory / "stage.json"
    if last_stage.exists():
        prior = read(last_stage)
        if stages.index(stage) < stages.index(prior["stage"]) or (
            stage == prior["stage"] and (usd > prior["usd"] or minutes > prior["minutes"])
        ):
            raise StopExperiment("cannot rewind or increase an active stage")
    if (done or (directory / "trials").exists()) and not budget_file.exists():
        raise StopExperiment("missing budget ledger")
    save(directory / "stage.json", dict(stage=stage, usd=usd, minutes=minutes))
    with Budget(budget_file, usd, minutes * 60, manifest["rates"], settings.usd_budget) as budget:
        for spec in plan:
            key = spec["trial_id"]
            if spec["stage"] != stage or key in done:
                continue
            task = tasks[spec["task_id"]]
            trial = directory / "trials" / key
            if (trial / "invalid.json").exists():
                if not retry:
                    raise StopExperiment("infrastructure failure; review before --retry-infra")
                trial = trial.with_name(key + "-retry")
            if (trial / "invalid.json").exists():
                raise StopExperiment("replacement failed")
            if trial.resolve() != trial.absolute():
                raise StopExperiment("linked trial directory")
            for name in ("workspace", "runtime", "grading"):
                if (trial / name).resolve() != (trial / name).absolute():
                    raise StopExperiment("linked trial subdirectory")
            trial.mkdir(parents=True, exist_ok=True)
            raw = trial / "result.json"
            if raw.exists():
                row = read(raw)
            else:
                if not (trial / "start.json").exists() and len(
                    list(directory.glob("trials/*/start.json"))
                ) >= len(plan):
                    raise StopExperiment("maximum trial count reached")
                budget.begin(trial.name, (7 if "variant" in spec else 5) - spec["position"])
                row = execute(task, spec, trial, settings, budget)
            row["attempt"] = trial.name
            if row["infrastructure"]:
                save(trial / "invalid.json", row)
                raise StopExperiment("infrastructure or uncertain charge; inspect ledger")
            output = trial / "outcome.json"
            if not output.exists():
                start = time.monotonic()
                resolved, checks = grade(task, trial, row["final_digest"], settings)
                if resolved is None or any(c.unavailable for c in checks):
                    raise StopExperiment("grading unavailable; resume to regrade original snapshot")
                row.update(
                    external_resolved=resolved,
                    trusted=score(row, resolved),
                    grading_s=time.monotonic() - start,
                    checks=[{"name": c.name, "passed": c.passed} for c in checks],
                )
                save(output, row)
            row = read(output)
            if any(row[k] != v for k, v in spec.items()):
                raise StopExperiment("invalid stored outcome")
            append(journal, row)
            done[key] = row
            print(key, row["status"], row["trusted"], row["usd"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", action="store_true")
    parser.add_argument("--pilot-reviewed", action="store_true")
    parser.add_argument("--stage", choices=STAGES)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--experiment-id")
    target.add_argument("--resume")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--retry-infra", action="store_true")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--max-minutes", type=int)
    parser.add_argument("--settle-request", help="offline reconciliation of a single pending id")
    parser.add_argument("--billed-usd", type=float)
    args = parser.parse_args(argv)
    if args.settle_request is not None or args.billed_usd is not None:
        if (
            not args.experiment_id
            or not args.settle_request
            or args.billed_usd is None
            or args.live
            or args.dry_run
            or args.self_check
            or args.stage
            or args.retry_infra
        ):
            parser.error("offline reconciliation requires id, request and verified charge only")
        directory = experiment_dir(args.experiment_id)
        with FileLock(str(directory / "experiment.lock"), timeout=0):
            reconcile(directory / "budget.jsonl", args.settle_request, args.billed_usd)
        return 0
    identifier = args.experiment_id or args.resume
    if args.live and (not identifier or args.self_check):
        parser.error("live runs require an existing offline experiment id")
    if args.resume and args.stage:
        parser.error("resume uses the saved stage")
    if args.retry_infra and not (args.resume and args.live):
        parser.error("--retry-infra requires --live --resume")
    directory = experiment_dir(identifier or uuid4().hex[:12])
    previous = read(directory / "stage.json") if args.resume else {}
    stage = args.stage or previous.get("stage", "pilot")
    limits = phase2.LIMITS if args.phase2 else STAGES
    if args.phase2 and args.live and stage != "pilot" and not args.pilot_reviewed:
        parser.error("review pilot outcomes before formal trials")
    dollars, minutes = limits[stage]
    if args.live and not (
        args.max_usd
        and 0 < args.max_usd <= min(dollars, previous.get("usd", dollars))
        and args.max_minutes
        and 0 < args.max_minutes <= min(minutes, previous.get("minutes", minutes))
        and (args.resume or args.stage)
    ):
        parser.error("explicit stage and positive budgets within stage limits required")
    if not args.live and (args.resume or identifier or stage != "pilot"):
        parser.error("dry-run creates a fresh pilot manifest containing all stages")
    params = prepare(paired=True) if args.phase2 else prepare()
    settings, manifest, plan, _ = params
    if not args.live:
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / "manifest.json", manifest)
        save(directory / "schedule.json", plan)
        print(directory, "offline only", len(plan), "planned runs", limits)
        for inputs, outputs in [(20000, 2000), (50000, 5000), (100000, 10000)]:
            price = (inputs * settings.input_price + outputs * settings.output_price) / 1e6
            print(
                inputs,
                outputs,
                "uncached estimates USD",
                [round(n * price, 4) for n in ((24, 168, 456) if args.phase2 else (16, 64, 160))],
            )
        if args.self_check:
            self_check(directory / "self-check", settings, phase2=args.phase2)
        return 0
    with FileLock(str(directory / "experiment.lock"), timeout=0):
        try:
            run_stage(directory, params, stage, args.max_usd, args.max_minutes, args.retry_infra)
        finally:
            from evals.analysis import report

            report(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
