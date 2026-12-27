"""Experiment files and single-writer request and active-time ledger for EVAL-003."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

from agent.errors import LLMError
from agent.types import Usage

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "eval_reports"


def save(path, value):
    tmp = path.with_suffix(f".{uuid4().hex[:10]}.tmp")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def experiment_dir(identifier):
    if not re.fullmatch("[a-f0-9]{12}", identifier):
        raise ValueError("invalid experiment id")
    directory = REPORTS / f"eval-003-{identifier}"
    if directory.resolve() != directory:
        raise ValueError("linked report path")
    return directory


class StopExperiment(LLMError):
    """Requires a new invocation after review. Never retried by the scheduler."""


class TrialLimit(LLMError):
    """Trial exhausted its allowance. A scored outcome, not an infrastructure retry."""


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def reconcile(path: Path, request_id: str, billed_usd: float):
    """Offline only. Preserve the reservation and the source of the correction."""
    if not math.isfinite(billed_usd) or billed_usd < 0:
        raise ValueError("invalid provider charge")
    journal = rows(path)
    pending = [r for r in journal if r["kind"] in ("reserve", "settle")]
    if not pending or pending[-1]["kind"] != "reserve" or pending[-1]["id"] != request_id:
        raise StopExperiment("not the outstanding request")
    append(
        path,
        dict(
            kind="settle",
            id=request_id,
            trial=pending[-1]["trial"],
            amount=math.ceil(billed_usd * 1_000_000),
            source="bill_review",
        ),
    )


class Budget:
    """All amounts in microdollars. Only one request can be outstanding."""

    def __init__(self, path: Path, usd: float, seconds: int, rates: tuple, per_trial: float):
        self.path = path
        self.rates = rates
        self.limit = math.floor(usd * 1_000_000)
        self.per_trial = math.floor(per_trial * 1_000_000)
        self.spent = Counter()
        self.pending = None
        self.trial = ""
        self.stopped = ""
        self.limited = False
        elapsed = 0.0
        opened = None
        for row in rows(path):
            kind = row["kind"]
            if kind == "start":
                if opened is not None:
                    raise StopExperiment("unclosed session")
                opened = row["at"]
            elif kind == "end":
                elapsed += row["seconds"]
                opened = None
            elif kind == "reserve" and self.pending is None:
                self.pending = row
            elif kind == "settle" and self.pending and self.pending["id"] == row["id"]:
                if row["amount"] < 0 or row["trial"] != self.pending["trial"]:
                    raise StopExperiment("invalid settlement")
                self.spent[self.pending["trial"]] += row["amount"]
                self.pending = None
            else:
                raise StopExperiment("invalid budget journal")
        if self.pending:
            raise StopExperiment("unreconciled request: hold reservation, verify usage first")
        if opened is not None:
            # Charge downtime after an unclean shutdown rather than grant more time.
            gap = time.time() - opened
            if gap < 0:
                raise StopExperiment("clock moved backwards")
            append(path, dict(kind="end", seconds=gap))
            elapsed += gap
        self.remaining = seconds - elapsed

    def __enter__(self):
        self.start = time.monotonic()
        self.deadline = self.start + self.remaining
        append(self.path, dict(kind="start", at=time.time()))
        return self

    def __exit__(self, *exc):
        append(self.path, dict(kind="end", seconds=time.monotonic() - self.start))

    def check(self, required=0):
        if self.stopped or self.pending:
            raise StopExperiment(self.stopped or "unknown request cost")
        if self.deadline <= time.monotonic():
            self.stopped = "time limit"
        elif self.spent.total() + required > self.limit:
            self.stopped = "stage budget"
        if self.stopped:
            raise StopExperiment(self.stopped)

    def begin(self, trial: str, slots: int):
        if self.spent[trial] > self.per_trial:
            raise StopExperiment("trial allowance exceeded")
        self.check(slots * self.per_trial - self.spent[trial])
        self.trial = trial
        self.limited = False

    def reserve(self, inputs: int, outputs: int) -> float:
        self.check()
        amount = math.ceil(inputs * self.rates[0] + outputs * self.rates[1])
        if not self.trial or amount <= 0:
            raise StopExperiment("missing trial or price")
        if self.spent[self.trial] + amount > self.per_trial:
            self.limited = True
            raise TrialLimit("request exceeds per-run budget")
        self.check(amount)
        self.pending = dict(kind="reserve", id=uuid4().hex, trial=self.trial, amount=amount)
        append(self.path, self.pending)
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            self._finish(0)
            self.check()
        return min(60.0, remaining)

    def _finish(self, amount, **details):
        append(
            self.path,
            dict(kind="settle", id=self.pending["id"], trial=self.trial, amount=amount, **details),
        )
        self.spent[self.trial] += amount
        self.pending = None

    def settle(self, usage: Usage):
        counts = (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens)
        if not self.pending or min(counts) < 0 or counts[0] + counts[2] == 0:
            raise StopExperiment("usage missing or invalid")
        amount = math.ceil(sum(n * p for n, p in zip(counts, self.rates, strict=True)))
        reserved = self.pending["amount"]
        self._finish(amount, tokens=counts)
        if amount > reserved:
            self.stopped = "usage exceeded conservative reservation"
            raise StopExperiment(self.stopped)
