"""M6 去重与冲突裁决：只产 ADD / UPDATE / NO_OP / DEFER。

确定性与可解释优先：在合法 scope 内先做规范化文本比较，再做技术实体（文件、配置键、
标识符、版本号、命令）匹配，最后用 1000 条以内全量扫描兜底。**不调用模型**，因此
不会出现"模型自己决定覆盖哪条旧事实"的情况。

四条关系与四个动作严格对应：

| 关系 | 含义 | 动作 |
|---|---|---|
| `DUPLICATE` | 语义相同且无新增信息 | `NO_OP` |
| `SUPERSEDE` | 新证据明确替代旧事实 | `UPDATE` |
| `COEXIST` | 适用范围/条件不同，可同时成立 | `ADD`，或补充信息时 `UPDATE` |
| `CONFLICT` | 相互矛盾且证据不足以确定 | `DEFER` |

权威顺序：当前代码、配置和真实测试结果高于旧的项目事实记忆；时间较新本身不构成覆盖
依据。因此非用户明确陈述（工具观察、推断）与旧事实冲突时一律 `DEFER`。候选与模型
**不能**决定 scope、URI、时间、版本号或物理删除：这里返回的 `target_memory_id` /
`expected_version` 全部取自现存事实，DELETE 根本不在动作集合里。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from agent.memory.facts import FactCandidate, MemoryFact

Decision = Literal["ADD", "UPDATE", "NO_OP", "DEFER"]
Relation = Literal["DUPLICATE", "SUPERSEDE", "COEXIST", "CONFLICT"]

#: 技术实体：文件名、配置键、代码标识符、版本号与常见构建/测试命令。
_FILE = re.compile(r"[\w./\\-]+\.(?:py|md|json|toml|yaml|yml|cfg|ini|sql|sh|ps1|ts|js)\b", re.I)
_DOTTED = re.compile(r"\b[a-z][a-z0-9_]*(?:\.[a-z0-9_]+){1,}\b", re.I)
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", re.I)
_CAMEL = re.compile(r"\b[a-z]+[A-Z][A-Za-z0-9]*\b")
_VERSION = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b", re.I)
_TOOLS = re.compile(
    r"\b(?:pytest|unittest|nose|tox|nox|npm|pnpm|yarn|poetry|uv|pip|conda|make|cmake|"
    r"docker|podman|git|ruff|mypy|black|isort|eslint|prettier|jest|vitest)\b",
    re.I,
)
#: 适用条件词：出现且不相同，说明两条事实可以共存而不是互相替代。
_ENVIRONMENTS = re.compile(
    r"\b(?:windows|linux|macos|darwin|wsl|arm64|x86_64|amd64|python3?\.\d+|node\d*|"
    r"prod|production|staging|dev|debug|release|main|master|feature/[-\w]+|"
    r"branch|worktree|monorepo|ci|local)\b",
    re.I,
)
_COMMAND = re.compile(r"`[^`]{2,80}`")

#: 技术词别名簇：同一"位置"的不同实现共享一个虚拟实体，避免把"改用另一个工具"误判成
#: 两条无关事实。这是 M6 允许的"简单别名与中英文技术词扩展"，不是重建 subject。
_TOOL_CLUSTERS: dict[str, str] = {
    "pytest": "#test_runner",
    "unittest": "#test_runner",
    "nose": "#test_runner",
    "tox": "#test_runner",
    "nox": "#test_runner",
    "jest": "#test_runner",
    "vitest": "#test_runner",
    "pip": "#package_manager",
    "poetry": "#package_manager",
    "uv": "#package_manager",
    "conda": "#package_manager",
    "npm": "#package_manager",
    "pnpm": "#package_manager",
    "yarn": "#package_manager",
    "make": "#build",
    "cmake": "#build",
    "docker": "#container",
    "podman": "#container",
    "ruff": "#linter",
    "eslint": "#linter",
    "mypy": "#typecheck",
    "black": "#formatter",
    "isort": "#formatter",
    "prettier": "#formatter",
    "git": "#vcs",
}


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """一次候选与现有事实的裁决结果。"""

    action: Decision
    relation: Relation | None
    reason_code: str
    target_memory_id: str | None = None
    expected_version: int | None = None
    shared_entities: tuple[str, ...] = ()

    @property
    def writes(self) -> bool:
        return self.action in {"ADD", "UPDATE"}


class Reconciler:
    """在给定事实集合内裁决候选；不拥有事实，也不执行任何写操作。"""

    def decide(
        self,
        candidate: FactCandidate,
        *,
        current: Sequence[MemoryFact],
        source_kind: str = "tool_observation",
    ) -> Reconciliation:
        scope_facts = [fact for fact in current if fact.metadata.type == candidate.type]
        if not scope_facts:
            return Reconciliation("ADD", None, "no_same_type_fact")

        normalized = _normalize(candidate.content)
        candidate_tokens = _entities(candidate)
        candidate_env = _environments(candidate.description, candidate.content)

        exact = [
            fact for fact in scope_facts if _normalize(fact.content) == normalized
        ]
        if exact:
            winner = _prefer(exact)
            return Reconciliation(
                "NO_OP",
                "DUPLICATE",
                "identical_content",
                target_memory_id=winner.id,
                expected_version=winner.metadata.version,
                shared_entities=tuple(sorted(candidate_tokens)),
            )

        overlapping = [
            (fact, candidate_tokens & _entities(fact))
            for fact in scope_facts
            if candidate_tokens & _entities(fact)
        ]
        if not overlapping:
            return Reconciliation("ADD", None, "no_shared_entity")

        # 适用条件不同（不同环境/分支）优先于"有没有新信息"：两条都可以成立。
        coexist = [
            fact
            for fact, shared in overlapping
            if shared and _coexist(candidate_env, _environments(fact.description, fact.content))
        ]
        if coexist and len(coexist) == len(overlapping):
            return Reconciliation(
                "ADD",
                "COEXIST",
                "different_applicability",
                shared_entities=tuple(sorted(candidate_tokens)),
            )

        # 候选是旧事实的真子集：没有新增信息。
        subsets = [
            fact
            for fact, shared in overlapping
            if _entities(fact) >= candidate_tokens and shared
        ]
        if subsets:
            winner = _prefer(subsets)
            return Reconciliation(
                "NO_OP",
                "DUPLICATE",
                "no_new_information",
                target_memory_id=winner.id,
                expected_version=winner.metadata.version,
                shared_entities=tuple(sorted(candidate_tokens)),
            )

        supersets = [
            fact for fact, _ in overlapping if _entities(fact) <= candidate_tokens
        ]
        if len(supersets) == 1:
            # 补充信息表现为对已有事实的 UPDATE，而不是与它并存。
            fact = supersets[0]
            return Reconciliation(
                "UPDATE",
                "COEXIST",
                "supplements_existing_fact",
                target_memory_id=fact.id,
                expected_version=fact.metadata.version,
                shared_entities=tuple(sorted(candidate_tokens & _entities(fact))),
            )

        if len(overlapping) > 1:
            return Reconciliation(
                "DEFER",
                "CONFLICT",
                "ambiguous_multiple_matches",
                shared_entities=tuple(sorted(candidate_tokens)),
            )

        fact, shared = overlapping[0]
        if source_kind == "user_message":
            # 用户明确纠正旧事实：这是唯一允许自动覆盖的来源。
            return Reconciliation(
                "UPDATE",
                "SUPERSEDE",
                "explicit_user_correction",
                target_memory_id=fact.id,
                expected_version=fact.metadata.version,
                shared_entities=tuple(sorted(shared)),
            )
        return Reconciliation(
            "DEFER",
            "CONFLICT",
            "conflicting_evidence_needs_review",
            target_memory_id=fact.id,
            expected_version=fact.metadata.version,
            shared_entities=tuple(sorted(shared)),
        )


def _prefer(facts: Sequence[MemoryFact]) -> MemoryFact:
    """多条等价事实时优先 active，再优先版本高者；仍不唯一则取 ID 最小保持确定性。"""
    return sorted(
        facts,
        key=lambda fact: (
            0 if fact.metadata.status == "active" else 1,
            -fact.metadata.version,
            fact.id,
        ),
    )[0]


def _coexist(candidate_env: set[str], fact_env: set[str]) -> bool:
    """双方都写了适用条件且条件不同 → 可共存。"""
    if not candidate_env or not fact_env:
        return False
    return candidate_env != fact_env


def _normalize(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def _entities(candidate: FactCandidate | MemoryFact) -> set[str]:
    if isinstance(candidate, FactCandidate):
        text = f"{candidate.description}\n{candidate.content}\n{candidate.how_to_apply or ''}"
    else:
        text = f"{candidate.description}\n{candidate.content}\n{candidate.how_to_apply or ''}"
    return _extract_entities(text)


def _extract_entities(text: str) -> set[str]:
    entities: set[str] = set()
    for pattern in (_FILE, _DOTTED, _SNAKE, _CAMEL, _VERSION, _TOOLS, _COMMAND):
        for match in pattern.findall(text):
            token = match.strip("`").strip().lower()
            if len(token) < 3:
                continue
            entities.add(token)
            cluster = _TOOL_CLUSTERS.get(token)
            if cluster is not None:
                entities.add(cluster)
    return entities


def _environments(*texts: str) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        for match in _ENVIRONMENTS.findall(text):
            tokens.add(match.lower())
    return tokens


def pairwise_conflicts(
    items: Sequence[tuple[str, str, str]], *, limit: int = 8
) -> tuple[tuple[str, str, str], ...]:
    """`(id, type, text)` 列表中同 type、共享技术实体但内容不同 → 冲突配对。

    召回期只产出信号，绝不修改事实状态。条目过多时直接返回空（不做 O(n²) 扫描）。
    """
    if len(items) < 2 or len(items) > limit:
        return ()
    found: list[tuple[str, str, str]] = []
    for index, (left_id, left_type, left_text) in enumerate(items):
        for right_id, right_type, right_text in items[index + 1 :]:
            if left_type != right_type:
                continue
            if _normalize(left_text) == _normalize(right_text):
                continue
            if not (_extract_entities(left_text) & _extract_entities(right_text)):
                continue
            found.append((left_id, right_id, "shared_entity_divergent_content"))
    return tuple(found)
