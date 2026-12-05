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
        if self.path.exists():
            lines = self.path.read_text("utf-8").splitlines()
            try:
                header = json.loads(lines[0])
                if header.get("version") != 1 or header.get("run_id") != run_id:
                    raise ValueError("unknown usage ledger format")
                self.total = Usage.model_validate(header["baseline"])
                for line in lines[1:]:
                    record = json.loads(line)
                    receipt = Usage.model_validate(record["usage"])
                    self.total += receipt
                    self.receipts.append(receipt)
                    if record.get("attempt"):
                        self.compaction_attempts.add(record["attempt"])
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

    def record(self, phase: str, usage: Usage, attempt: str | None = None) -> None:
        self._append({"phase": phase, "usage": usage.model_dump(), "attempt": attempt})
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
