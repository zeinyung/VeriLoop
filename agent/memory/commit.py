"""Single admission path for facts that may become active long-term memory.

Explicit user writes may skip candidate approval, but they do not skip reconciliation,
scope serialization, version checks, idempotency, or OpenViking verification.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.memory.facts import FactCandidate
from agent.memory.openviking_backend import (
    FactProposal,
    FactScope,
    MemoryOpResult,
    OpenVikingMemoryBackend,
)
from agent.memory.reconciler import Reconciler, Reconciliation


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Reconciliation decision plus the durable operation outcome."""

    reconciliation: Reconciliation
    operation: MemoryOpResult


class MemoryCommitService:
    """Reconcile and persist under one scope-wide admission critical section."""

    def __init__(
        self,
        backend: OpenVikingMemoryBackend,
        *,
        reconciler: Reconciler | None = None,
    ) -> None:
        self.backend = backend
        self.reconciler = reconciler or Reconciler()

    def commit(
        self,
        candidate: FactCandidate,
        proposal: FactProposal,
        *,
        scope: FactScope,
        operation_id: str,
    ) -> CommitResult:
        """Serialize list/reconcile/write so two candidates cannot both decide ADD."""
        with self.backend.admission_scope(scope):
            current = self.backend.list_facts(
                scope=scope, statuses=["active", "needs_review"], limit=1000
            )
            decision = self.reconciler.decide(
                candidate,
                current=current,
                source_kind=proposal.source_kind,
            )
            if decision.action == "DEFER":
                return CommitResult(
                    decision,
                    MemoryOpResult(
                        status="conflict",
                        operation_id=operation_id,
                        memory_id=decision.target_memory_id,
                        version=decision.expected_version,
                        scope_id=scope.scope_id,
                        error_code=decision.reason_code,
                        detail="conflicting or ambiguous fact requires review",
                    ),
                )
            if decision.action == "UPDATE" and decision.target_memory_id:
                operation = self.backend.revise_fact(
                    decision.target_memory_id,
                    expected_version=decision.expected_version or 1,
                    proposal=proposal,
                    scope=scope,
                    operation_id=operation_id,
                )
                return CommitResult(decision, operation)
            if decision.action == "NO_OP" and decision.target_memory_id:
                # A normalized duplicate or strict subset may intentionally differ from the
                # stored Markdown body. Do not route it through ADD replay, whose contract
                # requires byte-equivalent content at the target URI.
                operation = MemoryOpResult(
                    status="done",
                    operation_id=operation_id,
                    memory_id=decision.target_memory_id,
                    version=decision.expected_version,
                    scope_id=scope.scope_id,
                    detail="duplicate fact; existing version retained",
                    index_ready=True,
                )
                return CommitResult(decision, operation)
            operation = self.backend.remember_fact(
                proposal,
                scope=scope,
                operation_id=operation_id,
            )
            return CommitResult(decision, operation)
