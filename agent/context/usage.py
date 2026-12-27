"""Durable billing floor for model nodes, independent of graph checkpoint success."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from agent.errors import ConfigError
from agent.types import Usage


class UsageLedger:
    def __init__(self, root: Path, run_id: str, baseline: Usage) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id):
            raise ConfigError("invalid usage ledger run identity")
        self.path = root.resolve() / "context" / run_id / "usage.jsonl"
        if self.path.resolve() != self.path:
            raise ConfigError("usage ledger must not be linked")
        self.total = Usage()
        self.receipts: list[Usage] = []
        self.compaction_attempts: set[str] = set()
        self.starts: dict[str, int] = {}
        self.pending: str | None = None
        if self.path.exists():
            lines = self.path.read_text("utf-8").splitlines()
            try:
                header = json.loads(lines[0])
                if header.get("version") != 1 or header.get("run_id") != run_id:
                    raise ValueError("unknown usage ledger format")
                self.total = Usage.model_validate(header["baseline"])
                for line in lines[1:]:
                    record = json.loads(line)
                    if "started" in record:
                        scope = record["started"]
                        if self.pending:
                            raise ValueError("overlapping attempts")
                        self.starts[scope] = self.starts.get(scope, 0) + 1
                        self.pending = f"{scope}/{self.starts[scope]}"
                        continue
                    if self.pending != record.get("settled"):
                        raise ValueError("mismatched billing receipt")
                    self.pending = None
                    receipt = Usage.model_validate(record["usage"])
                    self.total += receipt
                    self.receipts.append(receipt)
                    if record.get("attempt"):
                        self.compaction_attempts.add(record["attempt"])
                if self.pending:
                    raise ConfigError("unknown charge for pending call; reconcile before resuming")
            except (ValueError, KeyError, IndexError) as exc:
                raise ConfigError(
                    "usage ledger incomplete; reconcile before resuming paid calls"
                ) from exc
        else:
            self.total = baseline.model_copy()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._append({"version": 1, "run_id": run_id, "baseline": baseline.model_dump()})

    def _append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def begin(self, scope: str, limit: int) -> str:
        n = self.starts.get(scope, 0) + 1
        if self.pending or n > limit:
            raise ConfigError("unsettled or exhausted model attempts")
        self._append({"started": scope})
        self.starts[scope] = n
        self.pending = f"{scope}/{n}"
        return self.pending

    def record(self, phase: str, usage: Usage, attempt: str | None = None) -> None:
        self._append(
            {
                "phase": phase,
                "usage": usage.model_dump(),
                "attempt": attempt,
                "settled": self.pending,
            }
        )
        self.pending = None
        self.total += usage
        self.receipts.append(usage)
        if attempt:
            self.compaction_attempts.add(attempt)

    def reconcile(self, checkpoint: Usage, receipt_count: int) -> Usage:
        if not 0 <= receipt_count <= len(self.receipts):
            raise ConfigError("checkpoint billing cursor does not match usage ledger")
        total = checkpoint.model_copy()
        for receipt in self.receipts[receipt_count:]:
            total += receipt
        return total
