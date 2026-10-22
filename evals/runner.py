"""评测框架。

使用 YAML 测试套件运行真实循环并生成报告。每个任务都获得一个根据套件声明初始化的
全新工作区，因此任务之间不会相互泄漏，失败也能独立复现。

    python -m evals.runner --suite evals/tasks/core.yaml
    python -m evals.runner --suite evals/tasks/core.yaml --scripted   # 无需 API Key

核心指标是完成率，即所有检查都通过的任务比例。任何更宽松的指标都容易被主观解释。
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from agent.config import get_settings
from agent.llm.base import LLMResponse
from agent.loop import Agent
from agent.tools.sandbox import Workspace
from agent.types import ToolCall
from evals.graders import CheckResult, run_check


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
            "summary": self.summary,
            "workspace": self.workspace,
            "error": self.error,
        }


@dataclass
class Report:
    suite: str
    started_at: str
    model: str
    outcomes: list[TaskOutcome] = field(default_factory=list)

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

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "started_at": self.started_at,
            "model": self.model,
            "tasks": len(self.outcomes),
            "completion_rate": self.completion_rate,
            "grounding_rate": self.grounding_rate,
            "avg_iterations": round(
                statistics.fmean([o.iterations for o in self.outcomes]), 2
            )
            if self.outcomes
            else 0.0,
            "total_usd": round(sum(o.usd for o in self.outcomes), 4),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }

    def as_markdown(self) -> str:
        lines = [
            f"# eval report - {self.suite}",
            "",
            f"- model: `{self.model}`",
            f"- run at: {self.started_at}",
            f"- completion rate: **{self.completion_rate:.0%}** "
            f"({sum(1 for o in self.outcomes if o.passed)}/{len(self.outcomes)})",
            f"- grounding rate: **{self.grounding_rate:.0%}**",
            f"- spend: ${sum(o.usd for o in self.outcomes):.4f}",
            "",
            "| task | result | steps | time | failing checks |",
            "| --- | --- | --- | --- | --- |",
        ]
        for o in self.outcomes:
            failed = ", ".join(c.name for c in o.checks if not c.passed) or "-"
            lines.append(
                f"| `{o.id}` | {'pass' if o.passed else 'fail'} | {o.iterations} | "
                f"{o.duration_s:.1f}s | {failed} |"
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
) -> Report:
    suite = load_suite(suite_path)
    settings = get_settings()

    def make_llm(task: dict[str, Any]):
        # 每个任务使用全新客户端：脚本化客户端带有状态，共享会让任务 1 消耗任务 2
        # 所需的脚本内容。
        if not scripted:
            return None
        script = task.get("script")
        return build_scripted_client(script) if script else _demo_client()

    from agent.memory.embeddings import HashingEmbedder
    from agent.memory.store import InMemoryStore

    report = Report(
        suite=suite.get("suite", suite_path.stem),
        started_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model="scripted" if scripted else settings.model,
    )

    tasks = [t for t in suite["tasks"] if not only or t["id"] == only][:limit]
    root = Path(out_dir) / f"workspaces-{int(time.time())}"

    for task in tasks:
        task_id = task["id"]
        workspace = Workspace(root / task_id)
        seed_workspace(workspace, task.get("files"))

        # 每个任务使用独立记忆，避免一次运行指导下一次运行，否则测试套件会高估 Agent。
        agent = Agent(
            settings=settings,
            llm=make_llm(task),
            memory=InMemoryStore(HashingEmbedder(256)),
            retriever=None,
            trace=True,
        )

        print(f"→ {task_id}", flush=True)
        result = agent.run(task["prompt"], workspace=workspace.root)
        checks = [run_check(spec, workspace, result) for spec in task.get("checks", [])]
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
        )
        report.outcomes.append(outcome)
        _print_outcome(outcome)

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


def _completion_rate(value: str) -> float:
    """`--fail-under` 的取值校验；只接受 0.0–1.0 的完成率阈值。"""
    rate = float(value)
    if not 0.0 <= rate <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")
    return rate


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
    args = parser.parse_args(argv)

    report = run_suite(
        args.suite, scripted=args.scripted, limit=args.limit, only=args.only, out_dir=args.out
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
