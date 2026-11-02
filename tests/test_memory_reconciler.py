"""M6 裁决的确定性测试：四类关系、四个动作，且永不产生物理删除。"""

from __future__ import annotations

import pytest

from agent.memory.facts import FactCandidate, MemoryFact, build_fact
from agent.memory.reconciler import Decision, Reconciler, Reconciliation


def _fact(
    content: str,
    *,
    index: int = 1,
    fact_type: str = "project",
    description: str = "项目约定",
    version: int = 1,
    status: str = "active",
) -> MemoryFact:
    return build_fact(
        memory_id=f"mem_{index:032x}",
        description=description,
        content=content,
        fact_type=fact_type,  # type: ignore[arg-type]
        scope_id_value="proj_" + "a" * 26,
        version=version,
        status=status,  # type: ignore[arg-type]
        source_kind="tool_observation",
        source_ref="run_1/tool:call-1",
    )


def _candidate(
    content: str,
    *,
    fact_type: str = "project",
    description: str = "项目约定",
    why: str | None = None,
) -> FactCandidate:
    return FactCandidate.model_validate(
        {
            "type": fact_type,
            "description": description,
            "content": content,
            "why": why,
            "how_to_apply": None,
            "evidence_refs": ["tool:call-1"],
        }
    )


@pytest.fixture
def reconciler() -> Reconciler:
    return Reconciler()


def test_no_same_type_fact_is_add(reconciler: Reconciler) -> None:
    result = reconciler.decide(_candidate("本项目使用 pytest -q。"), current=[])

    assert result.action == "ADD"
    assert result.relation is None
    assert result.reason_code == "no_same_type_fact"


def test_identical_content_is_duplicate_noop(reconciler: Reconciler) -> None:
    fact = _fact("本项目统一使用 pytest 运行单元测试。")
    result = reconciler.decide(
        _candidate("  本项目统一使用 pytest 运行单元测试。  "), current=[fact]
    )

    assert result.action == "NO_OP"
    assert result.relation == "DUPLICATE"
    assert result.target_memory_id == fact.id


def test_candidate_subset_has_no_new_information(reconciler: Reconciler) -> None:
    fact = _fact("在 Windows 上运行 pytest 需要先设置 PYTHONPATH。")
    result = reconciler.decide(_candidate("运行 pytest。"), current=[fact])

    assert result.action == "NO_OP"
    assert result.reason_code == "no_new_information"


def test_candidate_superset_updates_existing_fact(reconciler: Reconciler) -> None:
    fact = _fact("运行 pytest。", version=2)
    result = reconciler.decide(
        _candidate("运行 pytest -q 并把报告写到 out/junit.xml。"), current=[fact]
    )

    assert result.action == "UPDATE"
    assert result.relation == "COEXIST"
    assert result.target_memory_id == fact.id
    assert result.expected_version == 2


def test_explicit_user_correction_supersedes(reconciler: Reconciler) -> None:
    fact = _fact("本项目使用 pytest 运行测试。")
    result = reconciler.decide(
        _candidate("本项目改用 unittest 运行测试。"),
        current=[fact],
        source_kind="user_message",
    )

    assert result.action == "UPDATE"
    assert result.relation == "SUPERSEDE"
    assert result.reason_code == "explicit_user_correction"


def test_tool_observed_conflict_defers(reconciler: Reconciler) -> None:
    """工具观察与旧项目事实冲突时不能覆盖：当前证据优先但需人工判定。"""
    fact = _fact("CI 上用 pytest 跑测试。")
    result = reconciler.decide(
        _candidate("CI 上用 unittest 跑测试。"),
        current=[fact],
        source_kind="tool_observation",
    )

    assert result.action == "DEFER"
    assert result.relation == "CONFLICT"
    assert result.target_memory_id == fact.id


def test_different_environments_coexist(reconciler: Reconciler) -> None:
    fact = _fact(
        "在 Windows 上运行 pytest 需要 MSVC 工具链。", description="Windows 构建环境"
    )
    result = reconciler.decide(
        _candidate(
            "在 Linux 上运行 pytest 需要 gcc 工具链。", description="Linux 构建环境"
        ),
        current=[fact],
    )

    assert result.action == "ADD"
    assert result.relation == "COEXIST"
    assert result.reason_code == "different_applicability"


def test_multiple_matches_defer(reconciler: Reconciler) -> None:
    left = _fact("pytest 配置在 pyproject.toml。", index=1)
    right = _fact("pytest 配置在 setup.cfg。", index=2, version=2)
    result = reconciler.decide(
        _candidate("pytest 配置在 tox.ini。"), current=[left, right]
    )

    assert result.action == "DEFER"
    assert result.reason_code == "ambiguous_multiple_matches"


def test_other_type_is_not_a_match(reconciler: Reconciler) -> None:
    fact = _fact("本项目使用 pytest。", fact_type="user")
    result = reconciler.decide(_candidate("本项目使用 pytest。"), current=[fact])

    assert result.action == "ADD"


def test_needs_review_facts_still_participate(reconciler: Reconciler) -> None:
    fact = _fact("本项目使用 pytest。", status="needs_review")
    result = reconciler.decide(
        _candidate("本项目使用 pytest。"), current=[fact]
    )

    assert result.action == "NO_OP"
    assert result.target_memory_id == fact.id


def test_actions_never_include_physical_delete() -> None:
    assert set(Decision.__args__) == {"ADD", "UPDATE", "NO_OP", "DEFER"}  # type: ignore[attr-defined]
    assert "DELETE" not in set(Reconciliation.__dataclass_fields__)
