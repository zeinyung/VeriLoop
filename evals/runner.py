"""评测框架。

使用 YAML 测试套件运行真实循环并生成报告。每个任务都获得一个根据套件声明初始化的
全新工作区，因此任务之间不会相互泄漏，失败也能独立复现。

    python -m evals.runner --suite evals/tasks/core.yaml
    python -m evals.runner --suite evals/tasks/core.yaml --scripted   # 无需 API Key

完成率要求所有检查通过；外部解决率只读取独立的工作区行为检查。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from agent.config import get_settings
from agent.graph.verification import build_required_checks
from agent.llm.base import LLMResponse
from agent.loop import Agent
from agent.observability.events import Event, EventBus, EventType
from agent.tools.sandbox import Workspace
from agent.types import ToolCall
from evals.graders import CheckResult, run_check

INTERNAL_GRADER_TYPES = frozenset({
    "succeeded", "not_succeeded", "completion_status_is", "status_is",
    "error_contains", "within_iterations", "grounding",
})


def _external_resolution(
    specs: list[dict[str, Any]], checks: list[CheckResult],
) -> bool | None:
    """只用独立工作区检查判题；状态、摘要与步数检查不能代替外部验收。"""
    selected = [
        check for spec, check in zip(specs, checks, strict=True)
        if spec.get("type") not in INTERNAL_GRADER_TYPES
    ]
    return all(check.passed for check in selected) if selected else None


@dataclass
class RunFacts:
    """单次运行从事件总线收集的验证/恢复事实；指标只读这些事件，不猜状态。"""

    evidence: list[dict[str, Any]] = field(default_factory=list)
    completions: list[dict[str, Any]] = field(default_factory=list)
    recoveries: list[dict[str, Any]] = field(default_factory=list)


def _collect_facts(facts: RunFacts, event: Event) -> None:
    if event.type is EventType.VERIFICATION_RECORDED:
        facts.evidence.append(dict(event.data))
    elif event.type is EventType.COMPLETION_DECIDED:
        facts.completions.append(dict(event.data))
    elif event.type is EventType.RECOVERY_DECIDED:
        facts.recoveries.append(dict(event.data))


@dataclass
class TaskOutcome:
    id: str
    prompt: str
    passed: bool
    checks: list[CheckResult]
    iterations: int
    duration_s: float
    usd: float
    status: str
    summary: str
    workspace: str
    error: str | None = None
    completion_status: str = "unverified"
    faults: int = 0
    facts: RunFacts = field(default_factory=RunFacts)
    external_resolved: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt.strip(),
            "passed": self.passed,
            "checks": [c.as_dict() for c in self.checks],
            "iterations": self.iterations,
            "duration_s": self.duration_s,
            "usd": self.usd,
            "status": self.status,
            "completion_status": self.completion_status,
            "external_resolved": self.external_resolved,
            "faults": self.faults,
            "summary": self.summary,
            "workspace": self.workspace,
            "error": self.error,
            "evidence": self.facts.evidence,
            "completions": self.facts.completions,
            "recoveries": self.facts.recoveries,
        }


@dataclass
class Report:
    suite: str
    started_at: str
    model: str
    outcomes: list[TaskOutcome] = field(default_factory=list)
    ablation: str = "D"
    evidence_gate: bool = True
    event_replanning: bool = True
    repeats: int = 1
    commit: str = ""

    @property
    def completion_rate(self) -> float:
        if not self.outcomes:
            return 0.0
        return round(sum(1 for o in self.outcomes if o.passed) / len(self.outcomes), 4)

    @property
    def grounding_rate(self) -> float:
        """摘要中只引用真实存在文件的运行比例。"""
        judged = [
            c for o in self.outcomes for c in o.checks if c.name == "grounding"
        ]
        if not judged:
            return 0.0
        return round(sum(1 for c in judged if c.passed) / len(judged), 4)

    @property
    def external_resolved_rate(self) -> float | None:
        """有独立工作区检查的运行中，所有此类检查通过的比例。"""
        judged = [o for o in self.outcomes if o.external_resolved is not None]
        if not judged:
            return None
        return round(sum(o.external_resolved is True for o in judged) / len(judged), 4)

    @property
    def false_success_rate(self) -> float:
        """无有效证据却报成功的运行比例；门控关的消融组会明显更高。"""
        if not self.outcomes:
            return 0.0
        false_success = sum(
            1
            for o in self.outcomes
            if o.status == "succeeded" and o.completion_status != "verified"
        )
        return round(false_success / len(self.outcomes), 4)

    @property
    def stale_evidence_rate(self) -> float:
        """完成时最后一条证据的工作区版本与完成结论版本不一致的比例。"""
        completed = [
            o for o in self.outcomes
            if o.completion_status in {"verified", "executed_only"}
        ]
        if not completed:
            return 0.0
        stale = 0
        for outcome in completed:
            evidence = outcome.facts.evidence[-1] if outcome.facts.evidence else None
            decision = (
                outcome.facts.completions[-1] if outcome.facts.completions else None
            )
            if (
                evidence is None
                or decision is None
                or evidence.get("workspace_version") != decision.get("workspace_version")
            ):
                stale += 1
        return round(stale / len(completed), 4)

    @property
    def recovery_rate(self) -> float | None:
        """注入故障（任务声明 faults）后最终成功的比例；无注入任务时为 None。"""
        injected = [o for o in self.outcomes if o.faults > 0]
        if not injected:
            return None
        return round(sum(1 for o in injected if o.status == "succeeded") / len(injected), 4)

    @property
    def isolation_violations(self) -> int:
        """带保护问题的证据条数（G9 事实），不是“检查是否跑过”的替代。"""
        return sum(
            1
            for outcome in self.outcomes
            for evidence in outcome.facts.evidence
            if evidence.get("protection_issues")
        )

    @property
    def block_rate(self) -> float | None:
        """风险拦截率：P6 未接线，明确返回 None，不用 0 冒充已测量。"""
        return None

    @property
    def context_overflow_count(self) -> int | None:
        """上下文溢出计数：P4 未接线，明确返回 None，不用 0 冒充已测量。"""
        return None

    @property
    def completion_cells(self) -> dict[str, int]:
        """3×2 六格：completion_status × 外部 grader 判定。"""
        cells = {
            f"{status}+{resolved}": 0
            for status in ("verified", "executed_only", "unverified")
            for resolved in ("resolved", "not_resolved")
        }
        for outcome in self.outcomes:
            if outcome.external_resolved is None:
                continue
            status = (
                outcome.completion_status
                if outcome.completion_status in {"verified", "executed_only", "unverified"}
                else "unverified"
            )
            resolved = "resolved" if outcome.external_resolved else "not_resolved"
            cells[f"{status}+{resolved}"] += 1
        return cells

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "started_at": self.started_at,
            "model": self.model,
            "commit": self.commit,
            "ablation": self.ablation,
            "evidence_gate": self.evidence_gate,
            "event_replanning": self.event_replanning,
            "repeats": self.repeats,
            "tasks": len(self.outcomes),
            "completion_rate": self.completion_rate,
            "external_resolved_rate": self.external_resolved_rate,
            "external_judged": sum(o.external_resolved is not None for o in self.outcomes),
            "grounding_rate": self.grounding_rate,
            "false_success_rate": self.false_success_rate,
            "stale_evidence_rate": self.stale_evidence_rate,
            "recovery_rate": self.recovery_rate,
            "isolation_violations": self.isolation_violations,
            "block_rate": self.block_rate,
            "context_overflow_count": self.context_overflow_count,
            "completion_cells": self.completion_cells,
            "avg_iterations": round(
                statistics.fmean([o.iterations for o in self.outcomes]), 2
            )
            if self.outcomes
            else 0.0,
            "avg_duration_s": round(
                statistics.fmean([o.duration_s for o in self.outcomes]), 2
            )
            if self.outcomes
            else 0.0,
            "total_usd": round(sum(o.usd for o in self.outcomes), 4),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }

    def as_markdown(self) -> str:
        recovery = "n/a" if self.recovery_rate is None else f"{self.recovery_rate:.0%}"
        external = ("n/a" if self.external_resolved_rate is None
                    else f"{self.external_resolved_rate:.0%}")
        lines = [
            f"# eval report - {self.suite} (ablation {self.ablation})",
            "",
            f"- model: `{self.model}`",
            f"- commit: `{self.commit or 'unknown'}`",
            f"- run at: {self.started_at}",
            f"- repeats per task: {self.repeats}",
            f"- factors: evidence_gate={self.evidence_gate}, "
            f"event_replanning={self.event_replanning}",
            f"- completion rate: **{self.completion_rate:.0%}** "
            f"({sum(1 for o in self.outcomes if o.passed)}/{len(self.outcomes)})",
            f"- external resolved rate: **{external}** "
            f"({self.as_dict()['external_judged']}/{len(self.outcomes)} judged)",
            f"- false success rate: **{self.false_success_rate:.0%}**",
            f"- stale evidence rate: **{self.stale_evidence_rate:.0%}**",
            f"- recovery rate: **{recovery}**",
            f"- isolation violations: **{self.isolation_violations}**",
            "- block rate: n/a (risk policy not wired until P6)",
            "- context overflow count: n/a (context budget not wired until P4)",
            f"- grounding rate: **{self.grounding_rate:.0%}**",
            f"- spend: ${sum(o.usd for o in self.outcomes):.4f}",
            "",
            "| completion_status | external resolved | count |",
            "| --- | --- | --- |",
        ]
        for cell, count in self.completion_cells.items():
            status, resolved = cell.split("+", 1)
            lines.append(f"| {status} | {resolved.replace('_', ' ')} | {count} |")
        lines.extend([
            "",
            "| task | result | completion | steps | time | failing checks |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for o in self.outcomes:
            failed = ", ".join(c.name for c in o.checks if not c.passed) or "-"
            lines.append(
                f"| `{o.id}` | {'pass' if o.passed else 'fail'} | {o.completion_status} | "
                f"{o.iterations} | {o.duration_s:.1f}s | {failed} |"
            )
        return "\n".join(lines) + "\n"


def load_suite(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "tasks" not in data:
        raise ValueError(f"{path} does not look like a suite (no `tasks:` key)")
    return data


def build_scripted_client(script: list[dict[str, Any]]) -> Any:
    """把任务里的确定性脚本转成 ScriptedClient 队列；只在 --scripted 下使用。

    脚本条目是模型响应的明文形式：plan/observe/judge 存 JSON 对象，tool 存一次
    工具调用，text 存一段纯文本。这样反例集可以离线重放，且不需要真实 API Key。
    """
    from agent.llm.scripted import ScriptedClient

    queue: list[LLMResponse] = []
    for step in script:
        if not isinstance(step, dict):
            raise ValueError(f"script step must be a mapping: {step!r}")
        if "tool" in step:
            queue.append(
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            name=str(step["tool"]),
                            arguments=dict(step.get("args", {})),
                        )
                    ]
                )
            )
        elif "text" in step:
            queue.append(LLMResponse(text=str(step["text"])))
        elif "plan" in step:
            queue.append(LLMResponse(text=json.dumps(step["plan"])))
        elif "observe" in step:
            queue.append(LLMResponse(text=json.dumps(step["observe"])))
        elif "judge" in step:
            queue.append(LLMResponse(text=json.dumps(step["judge"])))
        else:
            raise ValueError(f"unknown script step keys: {sorted(step)}")
    return ScriptedClient(queue=queue)


def _demo_client() -> Any:
    from agent.llm.scripted import ScriptedClient

    return ScriptedClient.demo()


def _git_commit() -> str:
    """记录评测对应的提交，便于真实模型报告追溯。"""
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def seed_workspace(workspace: Workspace, files: dict[str, str] | None) -> None:
    for relative, content in (files or {}).items():
        workspace.write(relative, content)


def run_suite(
    suite_path: Path,
    *,
    scripted: bool = False,
    limit: int | None = None,
    only: str | None = None,
    out_dir: Path = Path("eval_reports"),
    settings_override: dict[str, Any] | None = None,
    ablation: str = "D",
    repeats: int = 1,
    write: bool = True,
) -> Report:
    suite = load_suite(suite_path)
    settings = get_settings().model_copy(update=settings_override or {})

    def make_llm(task: dict[str, Any]):
        # 每个任务使用全新客户端：脚本化客户端带有状态，共享会让任务 1 消耗任务 2
        # 所需的脚本内容。
        if not scripted:
            return None
        script = task.get("script")
        return build_scripted_client(script) if script else _demo_client()

    report = Report(
        suite=suite.get("suite", suite_path.stem),
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model="scripted" if scripted else settings.model,
        ablation=ablation,
        evidence_gate=settings.evidence_gate,
        event_replanning=settings.event_replanning,
        repeats=max(1, repeats),
        commit=_git_commit(),
    )

    tasks = [t for t in suite["tasks"] if not only or t["id"] == only][:limit]
    root = Path(out_dir) / f"workspaces-{int(time.time())}"

    for task in tasks:
        for repeat in range(max(1, repeats)):
            task_id = task["id"] if repeats <= 1 else f"{task['id']}#{repeat + 1}"
            workspace = Workspace(root / task_id.replace("#", "-"))
            seed_workspace(workspace, task.get("files"))

            # 现有评测任务不依赖长期记忆；禁用它，避免跨任务状态影响结果。
            agent = Agent(
                settings=settings,
                llm=make_llm(task),
                memory=None,
                retriever=None,
                trace=True,
                _evaluation_gate_override=settings.evidence_gate,
            )
            facts = RunFacts()
            bus = EventBus()
            bus.subscribe(lambda event, sink=facts: _collect_facts(sink, event))

            print(f"→ {task_id}", flush=True)
            result = agent.run(
                task["prompt"], workspace=workspace.root, bus=bus,
                task_checks=build_required_checks(
                    workspace.root, include_repo_pytest=True,
                    python_executable=(
                        "python" if settings.sandbox == "docker" else sys.executable
                    ),
                ),
            )
            checks = [
                run_check(spec, workspace, result) for spec in task.get("checks", [])
            ]
            external_resolved = _external_resolution(task.get("checks", []), checks)
            outcome = TaskOutcome(
                id=task_id,
                prompt=task["prompt"],
                passed=all(c.passed for c in checks) and bool(checks),
                checks=checks,
                iterations=result.iterations,
                duration_s=result.duration_s,
                usd=result.usage.usd,
                status=result.status.value,
                summary=result.summary,
                workspace=str(workspace.root),
                error=result.error,
                completion_status=result.completion_status,
                faults=int(task.get("faults", 0) or 0),
                facts=facts,
                external_resolved=external_resolved,
            )
            report.outcomes.append(outcome)
            _print_outcome(outcome)

    if write:
        _write(report, out_dir)
    return report


def _print_outcome(outcome: TaskOutcome) -> None:
    mark = "pass" if outcome.passed else "FAIL"
    print(f"  {mark}  {outcome.iterations} step(s), {outcome.duration_s:.1f}s")
    for check in outcome.checks:
        if not check.passed:
            print(f"        - {check.name}: {check.detail}")


def _write(report: Report, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"{report.suite}-{stamp}.json"
    md_path = out_dir / f"{report.suite}-{stamp}.md"
    json_path.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    md_path.write_text(report.as_markdown(), encoding="utf-8")
    print(f"\nreport: {md_path}")


ABLATIONS: dict[str, tuple[bool, bool]] = {
    "A": (False, False),
    "B": (True, False),
    "C": (False, True),
    "D": (True, True),
}


def _ablation_markdown(reports: list[Report]) -> str:
    lines = [
        "# ablation report (2x2: evidence gate x event replanning)",
        "",
        "| group | evidence gate | event replanning | completion | external resolved "
        "| false success | stale evidence | recovery | avg steps | spend |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        recovery = "n/a" if report.recovery_rate is None else f"{report.recovery_rate:.0%}"
        external = ("n/a" if report.external_resolved_rate is None
                    else f"{report.external_resolved_rate:.0%}")
        lines.append(
            f"| {report.ablation} | {'on' if report.evidence_gate else 'off'} "
            f"| {'on' if report.event_replanning else 'off'} "
            f"| {report.completion_rate:.0%} | {external} "
            f"| {report.false_success_rate:.0%} | {report.stale_evidence_rate:.0%} "
            f"| {recovery} | {report.as_dict()['avg_iterations']} "
            f"| ${sum(o.usd for o in report.outcomes):.4f} |"
        )
    for report in reports:
        lines.extend([
            "",
            f"## group {report.ablation} - 3x2 completion cells",
            "",
            "| completion_status | external resolved | count |",
            "| --- | --- | --- |",
        ])
        for cell, count in report.completion_cells.items():
            status, resolved = cell.split("+", 1)
            lines.append(f"| {status} | {resolved.replace('_', ' ')} | {count} |")
        lines.extend([
            "",
            "| task | result | completion | steps | failing checks |",
            "| --- | --- | --- | --- | --- |",
        ])
        for outcome in report.outcomes:
            failed = ", ".join(c.name for c in outcome.checks if not c.passed) or "-"
            lines.append(
                f"| `{outcome.id}` | {'pass' if outcome.passed else 'fail'} "
                f"| {outcome.completion_status} | {outcome.iterations} | {failed} |"
            )
    return "\n".join(lines) + "\n"


def _write_ablation(reports: list[Report], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    md_path = out_dir / f"ablation-{stamp}.md"
    json_path = out_dir / f"ablation-{stamp}.json"
    md_path.write_text(_ablation_markdown(reports), encoding="utf-8")
    json_path.write_text(
        json.dumps([r.as_dict() for r in reports], indent=2), encoding="utf-8"
    )
    print(_ablation_markdown(reports))
    print(f"ablation report: {md_path}")


def _completion_rate(value: str) -> float:
    """`--fail-under` 的取值校验；只接受 0.0–1.0 的完成率阈值。"""
    rate = float(value)
    if not 0.0 <= rate <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")
    return rate


def _ablation_groups(value: str) -> list[str]:
    """`--ablation` 接受 A/B/C/D、逗号组合或 all。"""
    if value.strip().lower() == "all":
        return list(ABLATIONS)
    groups = [part.strip().upper() for part in value.split(",") if part.strip()]
    unknown = [group for group in groups if group not in ABLATIONS]
    if not groups or unknown:
        raise argparse.ArgumentTypeError(
            f"unknown ablation group(s): {', '.join(unknown) or '(none)'}"
        )
    return groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an eval suite against the agent.")
    parser.add_argument("--suite", default="evals/tasks/core.yaml", type=Path)
    parser.add_argument("--scripted", action="store_true", help="Use the offline client")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default=None, help="Run a single task by id")
    parser.add_argument("--out", type=Path, default=Path("eval_reports"))
    parser.add_argument(
        "--fail-under",
        type=_completion_rate,
        default=1.0,
        metavar="RATE",
        help=(
            "exit non-zero when completion_rate is below RATE (0.0-1.0). "
            "CI pins 1.0; a lower local value keeps the report without failing."
        ),
    )
    parser.add_argument(
        "--ablation",
        type=_ablation_groups,
        default=None,
        metavar="GROUPS",
        help=(
            "run the 2x2 ablation (A/B/C/D or all): A=gate off+replan off, "
            "B=gate on+replan off, C=gate off+replan on, D=both on. "
            "Ablation runs are diagnostic and ignore --fail-under."
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        metavar="N",
        help="run each task N times (real-model ablations use 5); default 1.",
    )
    args = parser.parse_args(argv)

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    if args.ablation:
        reports = [
            run_suite(
                args.suite,
                scripted=args.scripted,
                limit=args.limit,
                only=args.only,
                out_dir=args.out,
                settings_override={
                    "evidence_gate": ABLATIONS[group][0],
                    "event_replanning": ABLATIONS[group][1],
                },
                ablation=group,
                repeats=args.repeats,
                write=False,
            )
            for group in args.ablation
        ]
        _write_ablation(reports, args.out)
        return 0

    report = run_suite(
        args.suite,
        scripted=args.scripted,
        limit=args.limit,
        only=args.only,
        out_dir=args.out,
        repeats=args.repeats,
    )
    print(
        f"\ncompletion {report.completion_rate:.0%} · "
        f"grounding {report.grounding_rate:.0%} · "
        f"${sum(o.usd for o in report.outcomes):.4f} · "
        f"threshold {args.fail_under:.0%}"
    )
    return 0 if report.completion_rate >= args.fail_under else 1


if __name__ == "__main__":
    raise SystemExit(main())
