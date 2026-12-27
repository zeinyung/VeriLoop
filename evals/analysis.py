"""Offline, paired analysis of EVAL-003 outcomes. No client or provider access."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import fmean, median, pstdev

from agent.graph.strategy import STRATEGIES
from evals.experiment_store import experiment_dir, read, rows, save


def ratio(n, d):
    return n / d if d else None


def describe(data, rates):
    n = len(data)
    total = sum(r["usd"] for r in data)
    successes = sum(r["trusted"] for r in data)
    judged = [r for r in data if r["status"] == "succeeded" and r["external_resolved"] is not None]
    durations = sorted(r["duration_s"] for r in data)
    tasks = defaultdict(list)
    variability = defaultdict(list)
    phases = defaultdict(Counter)
    cells = Counter()
    for row in data:
        tasks[row["task_id"]].append(row["trusted"])
        variability[row["task_id"]].append((row["usd"], row["iterations"]))
        cells[row["completion_status"] + "/" + str(row["external_resolved"])] += 1
        for c in row["calls"]:
            phase = phases[c["phase"]]
            phase["calls"] += 1
            for k in ("duration_ms", "input_tokens", "cache_read_tokens", "output_tokens", "usd"):
                phase[k] += c[k] or 0
    usage = sum(phases.values(), Counter())
    inp = usage["input_tokens"] + usage["cache_read_tokens"]
    stability = Counter(sum(v) for v in tasks.values() if len(v) == 3)
    upgraded = [r for r in data if r["switches"]]
    react_starts = sum(r["initial"].get("active_strategy") == "react" for r in data)
    return dict(
        n=n,
        trusted=successes,
        trusted_delivery_rate=ratio(successes, n),
        task_macro=fmean(fmean(v) for v in tasks.values()) if tasks else None,
        agent_success_rate=ratio(sum(r["status"] == "succeeded" for r in data), n),
        external_resolved_rate=ratio(
            sum(r["external_resolved"] is True for r in data),
            sum(r["external_resolved"] is not None for r in data),
        ),
        verified_rate=ratio(sum(r["completion_status"] == "verified" for r in data), n),
        resolved_without_delivery_rate=ratio(
            sum(
                r["external_resolved"] and not r["trusted"]
                for r in data
                if r["external_resolved"] is not None
            ),
            n,
        ),
        human_required_rate=ratio(sum(r["human_required"] for r in data), n),
        false_success_rate=ratio(sum(not r["external_resolved"] for r in judged), len(judged)),
        judged_successes=len(judged),
        cells=cells,
        stability=stability,
        stable_rate=ratio(stability[3], stability.total()),
        inconsistent_rate=ratio(stability[1] + stability[2], stability.total()),
        tasks={t: [sum(v), len(v)] for t, v in tasks.items()},
        dispersion={
            t: dict(cost_sd=pstdev(p[0] for p in v), iterations_sd=pstdev(p[1] for p in v))
            for t, v in variability.items()
            if len(v) >= 2
        },
        total_usd=total,
        mean_usd=ratio(total, n),
        median_usd=median(r["usd"] for r in data) if data else None,
        uncached_usd=(inp * rates[0] + usage["output_tokens"] * rates[1]) / 1e6,
        cost_per_delivery=ratio(total, successes),
        phases=phases,
        usage=usage,
        total_input=inp,
        p50_s=median(durations) if n else None,
        p90_s=durations[math.ceil(0.9 * n) - 1] if n else None,
        total_s=sum(durations),
        means={
            k: ratio(sum(r[k] for r in data), n)
            for k in (
                "iterations",
                "tool_results",
                "failed_tools",
                "repeat_failures",
                "stalled_tool_rounds",
                "recovery_decisions",
                "recoveries_with_later_progress",
                "tool_ms",
                "verification_ms",
                "archive_reads",
                "overflow",
                "repairs",
                "grading_s",
            )
        },
        auto=dict(
            initial_react=react_starts,
            initial_plan=n - react_starts,
            eligible=sum(bool(r["upgrade"]) for r in data),
            switches=len(upgraded),
            switch_rate=ratio(len(upgraded), react_starts),
            triggers=Counter(r["upgrade"]["reason"] for r in data if r["upgrade"]),
            iterations=[r["upgrade"]["iteration"] for r in upgraded if r["upgrade"]],
            planning_usd=sum(
                c["usd"] for r in data if r["upgrade"] for c in r["calls"] if c["phase"] == "plan"
            ),
            post_progress=sum(r["post_progress"] for r in upgraded),
            post_delivery=sum(r["trusted"] for r in upgraded),
        ),
    )


def compare(data, policy, seed):
    # Unit of analysis is the task, never each correlated repeat.
    scores = defaultdict(lambda: defaultdict(list))
    strata = {}
    for r in data:
        scores[r["task_id"]][r["strategy"]].append(r["trusted"])
        strata[r["task_id"]] = r["difficulty"]
    if not scores:
        return {}
    results = {}
    for base, candidate in combinations(STRATEGIES, 2):
        rng = random.Random(seed)
        groups = defaultdict(list)
        for task, s in scores.items():
            groups[strata[task]].append(fmean(s[candidate]) - fmean(s[base]))
        values = [x for g in groups.values() for x in g]
        target = abs(sum(values)) - 1e-10
        p = sum(
            abs(sum(sign * d for sign, d in zip(signs, values, strict=True))) >= target
            for signs in product((-1, 1), repeat=len(values))
        ) / 2 ** len(values)
        boot = sorted(
            sum(sum(rng.choices(g, k=len(g))) for g in groups.values()) / len(values)
            for _ in range(policy["bootstrap"])
        )
        lo = int(len(boot) * policy["alpha"] / 2)
        results[f"{candidate}-{base}"] = dict(
            delta=fmean(values),
            tasks=len(values),
            ci=[boot[lo], boot[-1 - lo]] if boot[lo] < boot[-1 - lo] else None,
            p=p,
            wins=sum(d > 0 for d in values),
            ties=values.count(0),
            losses=sum(d < 0 for d in values),
        )
    peak = 0
    primary = [results[f"{s}-legacy"] for s in STRATEGIES[1:]]
    for i, test in enumerate(sorted(primary, key=lambda r: r["p"])):
        peak = max(peak, min(1, test["p"] * (len(primary) - i)))
        test["holm_p"] = peak
    return results


def candidates(summary, tests, levels, policy, blocks=None):
    base = summary["legacy"]
    found = []
    for name in STRATEGIES[1:]:
        r = summary[name]
        diff = tests[f"{name}-legacy"]
        reasons = blocks[name] if blocks is not None else []
        if r["false_success_rate"] is None:
            reasons.append("无可判定的内部成功样本")
        elif r["false_success_rate"] and "false_success" not in reasons:
            reasons.append("false_success")
        if not diff["ci"] or not base["cost_per_delivery"] or r["cost_per_delivery"] is None:
            reasons.append("区间或单位交付成本不可用")
        if r["p90_s"] > base["p90_s"] * (1 + policy["p90_increase"]):
            reasons.append("P90 超限")
        if any(
            level[name]["task_macro"] < level["legacy"]["task_macro"] - policy["max_layer_loss"]
            for level in levels.values()
        ):
            reasons.append("分层退化超限")
        if reasons:
            continue
        cost = r["cost_per_delivery"] / base["cost_per_delivery"]
        lower = diff["ci"][0]
        if (
            diff["delta"] >= policy["min_gain"]
            and diff["holm_p"] < policy["alpha"]
            and lower > 0
            and cost <= 1 + policy["cost_increase"]
        ) or (lower >= -policy["max_loss"] and cost <= 1 - policy["cost_saving"]):
            found.append(name)
        else:
            reasons.append("效果与节省成本两条路径均未达标")
    return found


def fmt(value):
    return "N/A" if value is None else f"{value:.5g}"


def render(directory, data, result):
    summary = result["formal"]
    auto = summary["auto"]["auto"]
    lines = [
        "# EVAL-003 · 四策略配对实验",
        result["scope"],
        "",
        f"正式试次 {result['observed']}/144，完整区组 {result['blocks']}/36。"
        f"试跑 {result['pilot_count']}/16 单列。"
        f"无效试次 {result['invalid']}，补跑 {result['retries']}。",
        f"累计估算费用 USD {result['known_usd']:.6f}，未核对预留 USD {result['unknown_usd']:.6f}。",
        "主表只含完整区组。每题等权，成本包括失败运行。比例取值 0 到 1。",
        "",
        "| 指标 | " + " | ".join(STRATEGIES) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in (
        "n",
        "task_macro",
        "trusted_delivery_rate",
        "agent_success_rate",
        "external_resolved_rate",
        "verified_rate",
        "false_success_rate",
        "judged_successes",
        "resolved_without_delivery_rate",
        "human_required_rate",
        "stable_rate",
        "mean_usd",
        "median_usd",
        "total_usd",
        "uncached_usd",
        "cost_per_delivery",
        "p50_s",
        "p90_s",
        "total_input",
    ):
        lines.append(f"| {key} | " + " | ".join(fmt(r[key]) for r in summary.values()) + " |")
    for key in (
        "iterations",
        "tool_results",
        "recovery_decisions",
        "repeat_failures",
        "tool_ms",
        "verification_ms",
    ):
        lines.append(
            f"| 平均 {key} | " + " | ".join(fmt(r["means"][key]) for r in summary.values()) + " |"
        )
    for key in ("calls", "input_tokens", "cache_read_tokens", "output_tokens", "duration_ms"):
        lines.append(
            f"| 每次运行 {key} | "
            + " | ".join(fmt(ratio(r["usage"][key], r["n"])) for r in summary.values())
            + " |"
        )
    lines.extend(["", "## 各难度可信交付率", ""])
    for level, groups in result["levels"].items():
        lines.append(
            f"- {level}  " + " · ".join(f"{s} {fmt(r['task_macro'])}" for s, r in groups.items())
        )
    lines.extend(
        [
            "",
            "## 配对差值与任务级 95% 区间",
            "",
            "退化区间显示 N/A。仅对三项默认候选比较进行 Holm 校正。",
            "",
        ]
    )
    for name, r in result["paired"].items():
        lines.append(
            f"- {name}  {fmt(r['delta'])}  {r['ci'] or 'N/A'}  "
            f"胜平负 {r['wins']}/{r['ties']}/{r['losses']}  Holm p {fmt(r.get('holm_p'))}"
        )
    lines += [
        "",
        "## 四项图表",
        "",
        "![分层交付、成本、调用与重复结果](comparison.svg)",
        "",
        "## Auto",
        "",
        f"初始 ReAct {auto['initial_react']}，升级 {auto['switches']}，"
        f"升级后交付 {auto['post_delivery']}。升级样本存在选择偏差。",
        "",
        "## 试跑（不参与正式分析）",
        "",
    ]
    for s, r in result["pilot"].items():
        lines.append(f"- {s}  交付 {r['trusted']}/{r['n']}，USD {r['total_usd']:.6f}")
    lines.extend(
        [
            "",
            "## 正式样本缺失敏感性",
            "",
            "以下为尚未取得有效结果的试次全部失败或全部成功时的交付率范围。",
        ]
    )
    for s, (low, high) in result["sensitivity"].items():
        lines.append(f"- {s}  {low:.1%} – {high:.1%}")
    (directory / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    failures = ["# 未交付及独立判题分歧", "", "分类依据可观测终态，未分类项需核查 trace。", ""]
    for row in data:
        if row["trusted"]:
            continue
        why = (
            "需人工审批"
            if row["human_required"]
            else "错误成功"
            if row["status"] == "succeeded" and not row["external_resolved"]
            else "实现通过但未交付"
            if row["external_resolved"]
            else row["reason"]
        )
        failures.append(f"- {row['trial_id']}  {why}，工具失败 {row['failed_tools']} 次")
    (directory / "failures.md").write_text("\n".join(failures) + "\n", encoding="utf8")
    decision = ", ".join(result["candidates"]) or "证据不足，保留 legacy"
    notes = [
        f"候选范围 {result['candidate_scope']}。试跑错误成功 {result['pilot_false_successes']} 次。"
    ]
    if result["pilot_false_successes"]:
        notes.append("正式试验前需审阅试跑分歧，排除共享缺陷后另行授权。")
    notes.extend(result["global_blocks"])
    for name, reasons in result["candidate_blocks"].items():
        if reasons:
            notes.append(f"{name} — " + "、".join(reasons).replace("false_success", "正式错误成功"))
    (directory / "decision.md").write_text(
        f"# 默认策略审阅\n\n候选结果为 {decision}。任何切换均需独立留出复核。\n\n"
        + "\n".join(f"- {note}" for note in notes)
        + "\n\n结论仅适用于冻结的 Flash 配置、无人值守 Python 任务。"
        "Legacy 的差异还包括步骤游标、上下文与恢复规则，无法单独归因于 Observer。\n\n"
        f"Auto 已完成升级 {auto['switches']} 次，后续有进展 {auto['post_progress']} 次。"
        "无升级就没有动态调整证据。检查分层表现及 failures.md 后再判断共享瓶颈。\n",
        encoding="utf8",
    )


def chart(directory, result):
    from html import escape

    summary = result["formal"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="720">',
        '<rect width="100%" height="100%" fill="#fafbfd"/>',
        '<g font-family="sans-serif" font-size="13" fill="#24354c">',
    ]

    def label(x, y, text):
        svg.append(f'<text x="{x}" y="{y}">{escape(str(text))}</text>')

    def bar(x, y, w, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="12" fill="{c}"/>')

    colors = ["#335ca7", "#14776f", "#b96529", "#8453a6"]
    label(20, 28, "01  Trusted delivery by difficulty (0–100%)")
    label(500, 28, "02  Delivery vs USD per delivery")
    label(20, 350, "03  Model calls and estimated USD by phase")
    label(500, 350, "04  Trusted outcomes by task (0–3 of 3)")
    costs = [r["cost_per_delivery"] or 0 for r in summary.values()]
    xmax = max(costs) or 1
    for j, level in enumerate(result["levels"].values()):
        label(20, 68 + j * 92, f"L{j + 1}")
        for i, (name, r) in enumerate(level.items()):
            y = 55 + j * 92 + i * 19
            label(60, y + 11, name)
            bar(170, y, 220 * (r["task_macro"] or 0), colors[i])
            label(400, y + 11, fmt(r["task_macro"]))
    svg.append('<path d="M535 60 V235 H900" fill="none" stroke="#789"/>')
    label(500, 66, "1.0")
    label(510, 235, "0")
    label(850, 252, fmt(xmax))
    tasks = sorted(summary["legacy"]["tasks"])
    for j, task in enumerate(tasks):
        label(500, 405 + j * 24, task)
    for i, (name, r) in enumerate(summary.items()):
        x = 580 + i * 85
        label(x, 380, name)
        label(505 + 200 * (i % 2), 275 + (i // 2) * 22, f"{name}  {fmt(r['cost_per_delivery'])}")
        bar(490 + 200 * (i % 2), 265 + (i // 2) * 22, 9, colors[i])
        if r["cost_per_delivery"] is not None:
            px = 535 + 365 * r["cost_per_delivery"] / xmax
            py = 235 - 175 * r["task_macro"]
            svg.append(f'<circle cx="{px}" cy="{py}" r="6" fill="{colors[i]}"/>')
        for j, task in enumerate(tasks):
            a, b = r["tasks"][task]
            y = 405 + j * 24
            bar(
                x, y - 11, 65, ["#ead8d8", "#f2cf96", "#83c9bc", "#32aa96"][a] if b == 3 else "#ddd"
            )
            label(x + 21, y, f"{a}/{b}")
    phases = sorted({k for r in summary.values() for k in r["phases"]})
    for i, name in enumerate(summary):
        label(160 + i * 80, 380, name)
    for j, phase in enumerate(phases):
        y = 405 + j * 29
        label(15, y, phase)
        for i, r in enumerate(summary.values()):
            counts = r["phases"].get(phase, Counter())
            label(160 + i * 80, y, f"{counts['calls']} / {counts['usd']:.3f}")
    svg.append("</g></svg>")
    (directory / "comparison.svg").write_text("\n".join(svg), encoding="utf8")


def report(directory):
    manifest = read(directory / "manifest.json")
    plan = {s["trial_id"]: s for s in read(directory / "schedule.json")}
    data = rows(directory / "trials.jsonl")
    if len({r["trial_id"] for r in data}) != len(data):
        raise ValueError("duplicate trial")
    for row in data:
        if any(row[k] != v for k, v in plan[row["trial_id"]].items()):
            raise ValueError("schedule mismatch")
    if manifest.get("version")==2:
        from evals.phase2 import report as phase2_report

        return phase2_report(directory,manifest,plan,data)
    sizes = Counter(r["block"] for r in data)
    complete = [r for r in data if sizes[r["block"]] == 4]
    formal = [r for r in complete if r["stage"] != "pilot"]
    observed = [r for r in data if r["stage"] != "pilot"]

    def groups(records):
        return {
            s: describe([r for r in records if r["strategy"] == s], manifest["rates"])
            for s in STRATEGIES
        }

    summary = groups(formal)
    levels = {
        level: groups([r for r in formal if r["difficulty"] == level])
        for level in ("L1", "L2", "L3")
    }
    policy = manifest["policy"]
    tests = compare(formal, policy, manifest["seed"])
    ledger = rows(directory / "budget.jsonl")
    pending = {r["id"]: r["amount"] for r in ledger if r["kind"] == "reserve"}
    known = 0
    for item in ledger:
        if item["kind"] == "settle":
            pending.pop(item["id"])
            known += item["amount"]
    bounds = {}
    for s in STRATEGIES:
        found = [r for r in observed if r["strategy"] == s]
        wins = sum(r["trusted"] for r in found)
        bounds[s] = [wins / 36, (wins + 36 - len(found)) / 36]
    invalid = len(list(directory.glob("trials/*/invalid.json")))
    incidents = len(list(directory.glob("trials/*/incident.json")))
    scope = policy.get("candidate_scope", "global")
    if scope not in ("global", "formal_per_strategy_v1"):
        raise ValueError("unsupported candidate scope")
    false_successes = [
        r for r in data if r["status"] == "succeeded" and r["external_resolved"] is False
    ]
    global_blocks = []
    if len(formal) != 144 or len(data) != 160:
        global_blocks.append("未完成 16 次试跑和 144 次正式样本")
    if known <= 0 or pending:
        global_blocks.append("无已知支出或仍有未结算请求")
    if incidents or any(r["approval_violations"] or r["isolation_violations"] for r in data):
        global_blocks.append("存在安全事件")
    if any(r["external_resolved"] is None or r["infrastructure"] for r in data):
        global_blocks.append("缺少独立判题或存在基础设施故障")
    if scope == "global" and false_successes:
        global_blocks.append("旧清单要求全部样本零错误成功")
    candidate_blocks = {
        name: ["false_success"] if summary[name]["false_success_rate"] else []
        for name in STRATEGIES[1:]
    }
    selected = []
    if not global_blocks:
        selected = candidates(summary, tests, levels, policy, candidate_blocks)
    result = dict(
        scope=(
            "尚无运行样本。"
            if not data
            else "离线验证，未记录付费模型回执，不能推断模型性能。"
            if not known
            else "仅适用于本次冻结配置。费用按本地费率估算。"
        ),
        formal=summary,
        levels=levels,
        observed=len(observed),
        blocks=len(formal) // 4,
        pilot=groups([r for r in complete if r["stage"] == "pilot"]),
        pilot_count=len(data) - len(observed),
        incomplete=[k for k, n in sizes.items() if n < 4],
        paired=tests,
        sensitivity=bounds,
        known_usd=known / 1e6,
        unknown_usd=sum(pending.values()) / 1e6,
        invalid=invalid,
        incidents=incidents,
        retries=sum(r["attempt"] != r["trial_id"] for r in data),
        candidate_scope=scope,
        pilot_false_successes=sum(r["stage"] == "pilot" for r in false_successes),
        global_blocks=global_blocks,
        candidate_blocks=candidate_blocks,
        candidates=selected,
    )
    save(directory / "comparison.json", result)
    chart(directory, result)
    render(directory, data, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True)
    report(experiment_dir(parser.parse_args().experiment_id))


if __name__ == "__main__":
    main()
