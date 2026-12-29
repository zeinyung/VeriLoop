"""EVAL-004 offline protocol, input freezing and four-group self-check."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import stat
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import yaml

from agent.config import Settings
from agent.llm.base import LLMResponse
from agent.memory.embeddings import HashingEmbedder
from agent.rag.store import InMemoryChunkStore
from agent.tools import registry
from agent.tools.sandbox import Workspace
from agent.types import ToolCall
from agent.workspace.protected import is_sensitive_path
from evals.experiment_grading import fingerprint, grade
from evals.experiment_store import save
from evals.knowledge_attribution import (
    CAUSE_TAGS,
    STAGE_PRIORITY,
    conflicting_kind_pairs,
    primary_failure_stage,
    verify_annotation,
)
from evals.knowledge_attribution import (
    FAILURE_TAGS as FAILURE_TAGS,
)
from evals.knowledge_backends import FixtureViking, ObservedMemory, index_sources, seed_history
from evals.knowledge_constants import GROUPS
from evals.knowledge_observation import (
    TOOLS,
    Observation,
    ObservedScript,
    consistent_sources,
    digest,
)
from evals.runner import run_trial, seed_workspace

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evals/tasks/knowledge/offline.yaml"
SCHEMA = "eval-004-v1"
PILOT_LINK_SCHEMA = "eval-004-pilot-link-v1"
INDEPENDENCE_RULE_VERSION = 1
PILOT_LINK_FIELDS = {
    "schema",
    "formal_experiment_id",
    "formal_manifest_sha256",
    "pilot_experiment_id",
    "pilot_manifest_sha256",
    "pilot_input_sha256",
    "independence_rule_version",
    "independence_passed",
}
SEED = 20261218
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
STRATA = ("R", "M", "RM", "N")
CONFIG = {
    "strategy": "legacy",
    "delivery_kind": "execute",
    "model": "deepseek-v4-flash",
    "planner_model": "deepseek-v4-flash",
    "temperature": 0,
    "thinking": False,
    "llm_max_retries": 0,
    "llm_timeout": 60,
    "max_tokens": 4096,
    "context_window": 128_000,
    "context_counting": "official",
    "context_compaction": False,
    "max_iterations": 24,
    "task_timeout": 900,
    "usd_budget": 0.10,
    "max_replans": 3,
    "max_judgements": 6,
    "no_progress_rounds": 4,
    "evidence_gate": True,
    "event_replanning": True,
    "sandbox": "docker",
    "memory_native_sessions": False,
    "memory_capture_mode": "explicit",
    "memory_retrieval_mode": "find",
    "memory_recall_tokens": 800,
    "memory_recall_lexical_anchor": True,
    "embedding_provider": "tei",
    "embedding_model": "bge-large-zh-v1.5",
    "embedding_dim": 1024,
    "retrieval_top_k": 6,
    "retrieval_min_score": 0.25,
    "retrieval_min_dense": 0.50,
    "retrieval_min_sparse": 0.01,
}


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError("invalid EVAL-004 identifier")
    return value


def report_dir(root, experiment_id):
    if not isinstance(experiment_id, str) or EXPERIMENT_ID.fullmatch(experiment_id) is None:
        raise ValueError("invalid EVAL-004 experiment ID")
    path = root.absolute() / experiment_id
    if path.resolve() != path:
        raise ValueError("linked EVAL-004 report path")
    return path


def _linked_or_reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _controlled_directory(directory, label):
    directory = Path(directory)
    try:
        if directory.resolve() != directory.absolute():
            raise ValueError(f"linked {label}")
        info = directory.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"missing or unreadable {label}") from exc
    except OSError as exc:
        raise ValueError(f"unreadable {label}") from exc
    if _linked_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"linked or invalid {label}")
    return directory


def _read_regular_bytes(path, label):
    """Read one original file without following a link or accepting an alias."""
    path = Path(path)
    try:
        if path.resolve() != path.absolute():
            raise ValueError(f"linked {label}")
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"missing {label}") from exc
    except OSError as exc:
        raise ValueError(f"unreadable {label}") from exc
    if _linked_or_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"linked or non-original {label}")
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if (
                _linked_or_reparse(opened)
                or not stat.S_ISREG(opened.st_mode)
                or opened.st_nlink != 1
                or not os.path.samestat(info, opened)
            ):
                raise ValueError(f"{label} changed while reading")
            return stream.read()
    except OSError as exc:
        raise ValueError(f"unreadable {label}") from exc


def schedule(units, stage):
    if stage not in ("offline", "pilot", "formal"):
        raise ValueError("invalid schedule stage")
    rng = random.Random(SEED)
    layer_units = {layer: [] for layer in STRATA}
    ids = set()
    for unit in sorted(units, key=lambda value: value["id"]):
        unit_id = _name(unit["id"])
        target_ids = [_name(t) for t in unit["targets"]]
        if (
            unit_id.casefold() in ids
            or not target_ids
            or len({t.casefold() for t in target_ids}) != len(target_ids)
        ):
            raise ValueError("duplicate or empty EVAL-004 unit")
        ids.add(unit_id.casefold())
        layer_units[unit["stratum"]].append((unit_id, target_ids))
    for units_in_layer in layer_units.values():
        rng.shuffle(units_in_layer)
    output = []
    batch_size = {layer: 4 if layer == "N" else 8 for layer in STRATA}
    batches = (
        max((len(layer_units[s]) + batch_size[s] - 1) // batch_size[s] for s in STRATA)
        if stage == "formal"
        else 1
    )
    max_per_batch = (
        max(batch_size.values()) if stage == "formal" else max(map(len, layer_units.values()))
    )
    for index in range(batches):
        for within in range(max_per_batch):
            for layer in STRATA:
                slots = batch_size[layer]
                position = index * slots + within
                if position >= len(layer_units[layer]) or (stage == "formal" and within >= slots):
                    continue
                unit_id, target_ids = layer_units[layer][position]
                for target in target_ids:
                    for group in ORDER[position % len(ORDER)]:
                        rag, memory = GROUPS[group]
                        output.append(
                            {
                                "trial_id": f"{stage}/{unit_id}/{target}/{group}",
                                "batch": index + 1,
                                "unit_id": unit_id,
                                "stratum": layer,
                                "target": target,
                                "group": group,
                                "rag": rag,
                                "memory": memory,
                                "stage": stage,
                            }
                        )
    return output


def _visible_path(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("unsafe fixture path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or str(path) != value
        or any(p in {".", ".."} or p.startswith(".") or p.rstrip(" .") != p for p in path.parts)
        or is_sensitive_path(value)
    ):
        raise ValueError("unsafe fixture path")
    return path


def _check_independence(units):
    """Reject content reuse even when unit, target, file or fact IDs change."""
    seen = set()

    def unique(kind, values):
        key = kind, digest(sorted(" ".join(value.split()) for value in values))
        if key in seen:
            raise ValueError(f"duplicate {kind} in evaluation inputs")
        seen.add(key)

    for unit in units:
        history = unit.get("history", [])
        if history:
            unique("history", [f["content"] for f in history])
        for task in unit["targets"]:
            unique("target", [task["prompt"], *task["files"].values()])
            hidden = [c["code"] for c in task["checks"] if c["type"] == "python"]
            unique("solution and rubric", [*hidden, *task["reference"].values()])


def _validate_inputs(inputs):
    stage = inputs["stage"]
    if inputs.get("schema") != SCHEMA or stage not in ("offline", "pilot", "formal"):
        raise ValueError("invalid EVAL-004 inputs")
    units = inputs["units"]
    if not units:
        raise ValueError("no independent units")
    if stage != "offline" and Counter(u["stratum"] for u in units) != (
        dict.fromkeys(STRATA, 4) if stage == "pilot" else {"R": 32, "M": 32, "RM": 32, "N": 16}
    ):
        raise ValueError("frozen allocation is incomplete")
    plan_units = []
    for unit in units:
        layer = unit["stratum"]
        history = unit.get("history", [])
        fact_ids = {_name(f["id"]) for f in history}
        if len(fact_ids) != len(history) or any(
            not isinstance(f[key], str) or not f[key].strip()
            for f in history
            for key in ("content", "description")
        ):
            raise ValueError("invalid fixed history")
        if stage != "offline" and (
            len(unit["targets"]) != (2 if layer in ("M", "RM") else 1)
            or bool(history) != (layer in ("M", "RM"))
        ):
            raise ValueError("invalid targets or fixed history")
        plan_units.append(
            {"id": unit["id"], "stratum": layer, "targets": [t["id"] for t in unit["targets"]]}
        )
        last_history_count = 0
        for task in unit["targets"]:
            files, corpus = task["files"], task["corpus"]
            corpus_set = set(corpus)
            old = {f.casefold() for f in files}
            if not files or len(old) != len(files):
                raise ValueError("invalid visible inputs")
            for filename, content in files.items():
                _visible_path(filename)
                if not isinstance(content, str):
                    raise ValueError("visible inputs must be UTF-8 text")
            if (
                len(corpus_set) != len(corpus)
                or not corpus_set <= files.keys()
                or any(
                    re.search(
                        r"(^|/)(tests?|hidden|answers?|references?|graders?|solutions?)(/|_)",
                        p,
                        re.I,
                    )
                    for p in corpus
                )
            ):
                raise ValueError("corpus outside the allowed source list")
            if not isinstance(task["prompt"], str) or not task["prompt"].strip():
                raise ValueError("empty prompt")
            if (
                not set(task.get("relevant_rag", [])) <= corpus_set
                or not set(task.get("relevant_memory", [])) <= fact_ids
            ):
                raise ValueError("relevance annotation outside frozen sources")
            if stage != "offline":
                history_count = task.get("history_count", len(history))
                if (
                    type(history_count) is not int
                    or not last_history_count <= history_count <= len(history)
                    or not set(task.get("relevant_memory", []))
                    <= {f["id"] for f in history[:history_count]}
                ):
                    raise ValueError("invalid history timeline")
                last_history_count = history_count
                kinds = {c["type"] for c in task["checks"]}
                if not {"tests_pass", "python", "tests_intact"} <= kinds:
                    raise ValueError("independent rubric incomplete")
                hidden = [c["code"] for c in task["checks"] if c["type"] == "python"]
                sources = [task["prompt"], *files.values()]
                sources.extend(f[key] for f in history for key in ("description", "content"))
                answers = [*hidden, *task["reference"].values(), *task["mutant"].values()]
                visible = [" ".join(s.split()) for s in sources]
                for answer in answers:
                    normalized = " ".join(answer.split())
                    if normalized and any(normalized in source for source in visible):
                        raise ValueError("answer or grading content leaked into visible inputs")
                if task.get("delivery_kind", "execute") != "execute":
                    raise ValueError("formal target must use execute contract")
    if stage != "offline":
        _check_independence(units)
    return schedule(plan_units, stage)


def _source_hashes():
    source_paths = {p for package in ("agent", "evals") for p in (ROOT / package).rglob("*.py")} | {
        ROOT / p for p in ("pyproject.toml", "requirements.txt", "sandbox/Dockerfile")
    }
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_paths)
        if p.is_file()
    }


_SHA256 = re.compile(r"[0-9a-f]{64}")
EXPERIMENT_ID = re.compile(r"eval-004-[a-f0-9]{12}")


def _canonical_experiment_id(value, label):
    if not isinstance(value, str) or EXPERIMENT_ID.fullmatch(value) is None:
        raise ValueError(f"non-canonical EVAL-004 {label} experiment ID")
    return value


def _read_frozen(directory, label="frozen"):
    directory = _controlled_directory(directory, f"{label} directory")
    manifest_raw = _read_regular_bytes(directory / "manifest.json", f"{label} manifest")
    input_raw = _read_regular_bytes(directory / "inputs.yaml", f"{label} input")
    try:
        manifest = json.loads(manifest_raw.decode("utf8"))
        inputs = yaml.safe_load(input_raw)
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid frozen EVAL-004 {label}") from exc
    if not isinstance(manifest, dict) or not isinstance(inputs, dict):
        raise ValueError(f"invalid frozen EVAL-004 {label}")
    _canonical_experiment_id(manifest.get("experiment_id"), label)
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("experiment_id") != directory.name
        or hashlib.sha256(input_raw).hexdigest() != manifest.get("input_sha256")
    ):
        raise ValueError("frozen EVAL-004 input changed")
    if manifest.get("stage") != inputs.get("stage"):
        raise ValueError("frozen EVAL-004 schedule or configuration changed")
    if (
        manifest.get("schedule") != _validate_inputs(inputs)
        or manifest.get("settings") != CONFIG
        or manifest.get("seed") != SEED
    ):
        raise ValueError("frozen EVAL-004 schedule or configuration changed")
    if manifest.get("source_hashes") != _source_hashes():
        raise ValueError("frozen EVAL-004 source identity changed")
    return manifest, inputs, manifest_raw, input_raw


def _read_pilot_link(directory):
    raw = _read_regular_bytes(directory / "pilot-link.json", "formal pilot link")
    try:
        link = json.loads(raw.decode("utf8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid EVAL-004 pilot link") from exc
    if type(link) is not dict or set(link) != PILOT_LINK_FIELDS:
        raise ValueError("invalid EVAL-004 pilot link fields")
    if link["schema"] != PILOT_LINK_SCHEMA:
        raise ValueError("invalid EVAL-004 pilot link schema")
    for field in ("formal_experiment_id", "pilot_experiment_id"):
        _canonical_experiment_id(link[field], f"pilot link {field}")
    for field in (
        "formal_manifest_sha256",
        "pilot_manifest_sha256",
        "pilot_input_sha256",
    ):
        value = link[field]
        if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
            raise ValueError(f"invalid EVAL-004 pilot link {field}")
    if (
        type(link["independence_rule_version"]) is not int
        or link["independence_rule_version"] != INDEPENDENCE_RULE_VERSION
    ):
        raise ValueError("unsupported EVAL-004 pilot independence rule version")
    if type(link["independence_passed"]) is not bool or link["independence_passed"] is not True:
        raise ValueError("EVAL-004 pilot independence was not verified")
    return link


def verify_pilot_link(formal_directory, pilot_dir):
    """Verify the formal directory against the explicitly supplied pilot bytes."""
    if pilot_dir is None:
        raise ValueError("explicit frozen pilot directory is required for formal verification")
    formal, formal_inputs, formal_raw, _ = _read_frozen(formal_directory, "formal")
    if formal["stage"] != "formal":
        raise ValueError("pilot link requires a frozen formal experiment")
    pilot, pilot_inputs, pilot_raw, pilot_input_raw = _read_frozen(pilot_dir, "pilot")
    if pilot["stage"] != "pilot":
        raise ValueError("pilot link requires a frozen pilot experiment")
    if formal["experiment_id"] == pilot["experiment_id"]:
        raise ValueError("formal and pilot experiment IDs must differ")
    link = _read_pilot_link(formal_directory)
    if link["formal_experiment_id"] != formal["experiment_id"]:
        raise ValueError("EVAL-004 pilot link formal identity changed")
    if link["formal_manifest_sha256"] != hashlib.sha256(formal_raw).hexdigest():
        raise ValueError("EVAL-004 pilot link formal manifest digest changed")
    if link["pilot_experiment_id"] != pilot["experiment_id"]:
        raise ValueError("EVAL-004 pilot link pilot identity changed")
    if link["pilot_manifest_sha256"] != hashlib.sha256(pilot_raw).hexdigest():
        raise ValueError("EVAL-004 pilot link pilot manifest digest changed")
    pilot_input_sha256 = hashlib.sha256(pilot_input_raw).hexdigest()
    if (
        link["pilot_input_sha256"] != pilot_input_sha256
        or link["pilot_input_sha256"] != pilot["input_sha256"]
    ):
        raise ValueError("EVAL-004 pilot link pilot input digest changed")
    try:
        _check_independence([*pilot_inputs["units"], *formal_inputs["units"]])
    except ValueError as exc:
        raise ValueError(f"EVAL-004 pilot link independence check failed: {exc}") from exc
    return link


def _write_pilot_link(directory, link):
    destination = directory / "pilot-link.json"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("formal pilot link already exists")
    temporary = directory / f".pilot-link-{uuid4().hex}.tmp"
    with temporary.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(link, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)


def freeze(input_manifest, directory, *, pilot_dir=None):
    directory = Path(directory)
    input_manifest = Path(input_manifest)
    if input_manifest.is_symlink() or input_manifest.resolve() != input_manifest.absolute():
        raise ValueError("linked experiment input")
    raw = input_manifest.read_bytes()
    inputs = yaml.safe_load(raw)
    plan = _validate_inputs(inputs)
    pilot = prior_inputs = pilot_raw = pilot_input_raw = None
    if inputs["stage"] == "formal":
        if pilot_dir is None:
            raise ValueError("formal freeze requires a frozen pilot directory")
        pilot, prior_inputs, pilot_raw, pilot_input_raw = _read_frozen(pilot_dir, "pilot")
        if pilot["stage"] != "pilot":
            raise ValueError("expected a frozen pilot")
        _check_independence([*prior_inputs["units"], *inputs["units"]])
    elif pilot_dir is not None:
        raise ValueError("pilot comparison only applies to formal freeze")
    manifest = {
        "schema": SCHEMA,
        "stage": inputs["stage"],
        "seed": SEED,
        "experiment_id": f"eval-004-{uuid4().hex[:12]}",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "settings": CONFIG.copy(),
        "source_hashes": _source_hashes(),
        "schedule": plan,
    }
    if directory.resolve() != directory.absolute() or directory.exists():
        raise FileExistsError("freeze requires a new unlinked directory")
    _canonical_experiment_id(manifest["experiment_id"], "freeze")
    if pilot is not None and pilot["experiment_id"] == manifest["experiment_id"]:
        raise ValueError("formal and pilot experiment IDs must differ")
    directory.mkdir()
    frozen = report_dir(directory, manifest["experiment_id"])
    frozen.mkdir()
    with (frozen / "inputs.yaml").open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    save(frozen / "manifest.json", manifest)
    if pilot is not None:
        persisted_manifest = _read_regular_bytes(frozen / "manifest.json", "formal manifest")
        persisted_input = _read_regular_bytes(frozen / "inputs.yaml", "formal input")
        if persisted_input != raw:
            raise ValueError("frozen EVAL-004 input changed while freezing")
        link = {
            "schema": PILOT_LINK_SCHEMA,
            "formal_experiment_id": manifest["experiment_id"],
            "formal_manifest_sha256": hashlib.sha256(persisted_manifest).hexdigest(),
            "pilot_experiment_id": pilot["experiment_id"],
            "pilot_manifest_sha256": hashlib.sha256(pilot_raw).hexdigest(),
            "pilot_input_sha256": hashlib.sha256(pilot_input_raw).hexdigest(),
            "independence_rule_version": INDEPENDENCE_RULE_VERSION,
            "independence_passed": True,
        }
        _write_pilot_link(frozen, link)
        if verify_pilot_link(frozen, pilot_dir) != link:
            raise ValueError("published EVAL-004 pilot link changed during verification")
    return manifest


def read_frozen_inputs(directory, *, pilot_dir=None):
    manifest, inputs, _, _ = _read_frozen(directory)
    if pilot_dir is not None:
        if manifest["stage"] != "formal":
            raise ValueError("pilot comparison only applies to a formal experiment")
        verify_pilot_link(directory, pilot_dir)
    return manifest, inputs


def load_frozen(directory):
    return read_frozen_inputs(directory)[0]


class FixtureScript:
    def __init__(self, group):
        self.actions = [
            ToolCall(name=TOOLS[kind], arguments={"query": "compatibility"})
            for enabled, kind in zip(GROUPS[group], TOOLS, strict=True)
            if enabled
        ]
        self.actions.extend(
            [
                ToolCall(name="read_file", arguments={"path": "notes.txt"}),
                ToolCall(name="submit_result", arguments={"summary": "Inspected the notes"}),
            ]
        )

    def complete(self, *, tools=None, **_):
        if tools:
            return LLMResponse(tool_calls=[self.actions.pop(0)])
        return LLMResponse(text="Finished")

    def complete_structured(self, *, schema_name, **_):
        data = {
            "plan": {"steps": [{"description": "Read notes"}]},
            "observation": {
                "summary": "Read requested sources",
                "step_satisfied": True,
                "verdict": "continue",
            },
            "recovery_decision": {"decision": "continue", "reason": "Continue the remaining reads"},
        }
        return LLMResponse(text=json.dumps(data[schema_name]))


def _verified_checks(decision, checks, workspace_digest):
    ids = decision.get("evidence_ids", [])
    version = decision.get("workspace_version")
    if (
        not workspace_digest
        or version is None
        or decision.get("allowed") is not True
        or decision.get("status") != "verified"
        or decision.get("workspace_digest") != workspace_digest
        or decision.get("snapshot_digest", workspace_digest) != workspace_digest
        or decision.get("missing_checks")
        or decision.get("invalid_checks")
        or decision.get("stale_evidence")
        or not ids
        or len(set(ids)) != len(ids)
    ):
        return False

    # Runner preserves event order. Select the latest attempt before filtering
    # by status or snapshot, as CompletionGate does, so an old pass cannot win.
    latest = {}
    seen = set()
    for check in checks:
        evidence_id = check.get("evidence_id")
        check_id = check.get("check_id")
        if not evidence_id or evidence_id in seen:
            return False
        # A single legacy record without check_id has no competing attempt.
        if not check_id and (len(checks) != 1 or "check_id" in check):
            return False
        seen.add(evidence_id)
        latest[check_id] = check

    current = {
        e["evidence_id"]
        for e in latest.values()
        if e.get("status") == "passed"
        and e.get("source", "harness") == "harness"
        and e.get("exit_code", 0) == 0
        and e.get("isolation") == "readonly"
        and e.get("workspace_version") == version
        and e.get("files_digest") == workspace_digest
        and not e.get("protection_issues")
        and not e.get("agent_initiated")
    }
    return set(ids) <= current


def outcome_from_evidence(
    *,
    status,
    completion_status,
    final_digest,
    completions,
    checks,
    external_resolved,
    annotations,
    human_required,
    safety_events,
    workspace_digest=None,
    evidence_dir=None,
    context=None,
):
    """Return the terminal outcome with attribution claims verified against originals.

    ``annotations`` is the raw claim list and is returned unchanged.  A claim
    adds its failure tag only when every reference resolves to a matching
    original document inside ``evidence_dir`` and ``context`` matches the
    frozen identity of this trial (experiment, task, run, attempt, workspace
    version and digests, terminal snapshot, contract and reference digests).
    Without verified originals a claim degrades to ``unattributed``.  Delivery
    and independent grading semantics are unchanged.
    """
    decision = completions[-1] if completions else {}
    verified = _verified_checks(decision, checks, workspace_digest)
    delivered = (
        status == "succeeded"
        and completion_status == "verified"
        and verified
        and external_resolved is True
        and not human_required
        and not safety_events
    )
    # A raw annotation is a claim only.  Its kind is kept when every reference
    # resolves to a matching original document in the controlled evidence dir.
    usable = evidence_dir is not None and isinstance(context, dict)
    if usable and context.get("snapshot_digest") != final_digest:
        usable = False
    if (
        usable
        and workspace_digest is not None
        and context.get("workspace_digest") != workspace_digest
    ):
        usable = False
    claims = []
    for annotation in annotations:
        claims.append(
            verify_annotation(
                evidence_dir if usable else None,
                annotation,
                context if usable else None,
            )
        )
    conflicts = conflicting_kind_pairs(c["kind"] for c in claims if c["verified"])
    conflicted = {kind for pair in conflicts for kind in pair}
    tags = set()
    stages = set()
    for result in claims:
        if not result["verified"]:
            tags.add("unattributed")
            continue
        if result["kind"] in conflicted:
            continue
        tags.update(result["tags"])
        stages.update(result["stages"])
    if conflicts:
        tags.add("unattributed")
    if external_resolved is True and not delivered:
        tags.add("solved_not_delivered")
    if external_resolved is None:
        tags.add("external_unavailable")
    if status == "succeeded" and external_resolved is False:
        tags.add("false_success")
    if human_required:
        tags.add("human_required")
    if not delivered and not any(tag in CAUSE_TAGS for tag in tags):
        tags.add("unattributed")
    return {
        "status": status,
        "completion_status": completion_status,
        "final_digest": final_digest,
        "trusted_evidence": verified,
        "external_resolved": external_resolved,
        "human_required": human_required,
        "safety_events": safety_events,
        "failure_tags": sorted(tags),
        "annotations": annotations,
        "primary_failure_stage": primary_failure_stage(stages),
        "failure_stages": sorted(stages, key=STAGE_PRIORITY.index),
        "attribution": {
            "claims": claims,
            "verified_kinds": sorted({c["kind"] for c in claims if c["verified"]}),
            "rejected": sum(not c["verified"] for c in claims),
            "conflicts": conflicts,
        },
    }


def grade_terminal(task, path, final_digest, settings):
    resolved, checks = grade(task, path, final_digest, settings)
    # The shared grader keeps a definite failure even if another check timed out.
    return resolved, [c.as_dict() for c in checks]


def _offline_trial(directory, group, task, history):
    rag, memory = GROUPS[group]
    runtime = directory / "runtime"
    workspace = Workspace(directory / "workspace")
    seed_workspace(workspace, task["files"])
    before = fingerprint(workspace.root)
    opts = {key: value for key, value in CONFIG.items() if key not in ("strategy", "delivery_kind")}
    opts.update(
        sandbox="local",
        context_counting="approximate",
        embedding_provider="hashing",
        embedding_dim=256,
        workspace_root=workspace.root,
        trace_dir=runtime,
        memory_state_path=directory / "memory" / "state.sqlite3",
        memory_project=f"eval-004-{group}",
        database_url="postgresql://offline.invalid/disabled",
        openviking_url="http://offline.invalid",
    )
    # Only built-in fixture settings are allowed to populate this offline graph.
    settings = Settings.model_construct(**opts)
    run_id = f"eval_{uuid4().hex[:16]}"
    observation = Observation(run_id)
    tools = [name for name in registry.names() if name != "remember"]
    scripted = FixtureScript(group)
    retriever = backend = None
    indexes, receipts = [], []
    started = perf_counter()
    with ExitStack() as stack:
        if rag:
            retriever, indexes = index_sources(
                settings,
                workspace.root,
                task["corpus"],
                InMemoryChunkStore(),
                HashingEmbedder(dim=256),
                observation,
                offline=True,
            )
        if memory:
            client = stack.enter_context(FixtureViking().client())
            backend = ObservedMemory(settings, client=client, observation=observation)
            receipts = seed_history(backend, settings, history)
        _, bus, facts, result = run_trial(
            {**task, "delivery_kind": "read_only"},
            workspace,
            settings,
            "legacy",
            ObservedScript(scripted, observation),
            run_id=run_id,
            tools=tools,
            memory=backend,
            retriever=retriever,
            event_observer=observation.observe_event,
        )
    tools_used = next(e.data["tools"] for e in bus.history() if e.type.value == "run.started")
    scans = [
        json.loads(line)
        for line in (runtime / f"{run_id}.workspace.jsonl").read_text(encoding="utf8").splitlines()
    ]
    enabled = {kind for kind, active in zip(TOOLS, (rag, memory), strict=True) if active}
    expected = {(kind, channel) for kind in enabled for channel in ("ground", "tool")}
    hits = {
        (row["kind"], row["channel"]) for row in observation.retrieval if row["status"] == "ok_hit"
    }
    returned = [q for q in observation.requests if q["state"] == "returned"]
    injected = {s["kind"] for row in returned for s in row["sources"]}
    after = fingerprint(workspace.root)
    source_evidence = dict(
        run_id=run_id,
        retrieval=observation.retrieval,
        requests=observation.requests,
        memory_reads=observation.memory_reads,
        tool_events=observation.tool_events,
    )
    passed = (
        result.status.value == "succeeded"
        and not scripted.actions
        and not facts.approvals
        and before == after
        and expected == hits
        and enabled == injected
        and {kind for kind in TOOLS if TOOLS[kind] in tools_used} == enabled
        and consistent_sources(source_evidence)
    )
    return {
        **source_evidence,
        "group": group,
        "rag": rag,
        "memory": memory,
        "tools": tools_used,
        "probes_passed": passed,
        "status": result.status.value,
        "error": result.error,
        "completion_status": result.completion_status,
        "usage": result.usage.model_dump(),
        "latency_ms": (perf_counter() - started) * 1000,
        "initial_digest": before,
        "final_digest": after,
        "scope_sha256": digest(settings.memory_project) if memory else None,
        "index_reports": indexes,
        "history_receipts": receipts,
        "actions": observation.actions,
        "scans": scans,
    }


def offline_check(directory):
    directory = directory.absolute()
    if directory.resolve() != directory:
        raise ValueError("linked evidence directory")
    directory.mkdir()
    inputs = yaml.safe_load(FIXTURE.read_bytes())
    _validate_inputs(inputs)
    unit = inputs["units"][0]
    results = []
    for group in GROUPS:
        row = _offline_trial(directory / group, group, unit["targets"][0], unit["history"])
        results.append(row)
        save(directory / "self-check.json", results)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=("offline", "freeze", "backend-check", "pilot", "formal")
    )
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--experiment-id")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-usd", type=float)
    parser.add_argument("--max-minutes", type=int)
    args = parser.parse_args(argv)
    if args.stage not in ("offline", "freeze"):
        parser.error("EVAL-004 D0 has no enabled service or paid execution entry point")
    if (
        any(
            getattr(args, key) is not None
            for key in ("experiment_id", "authorization", "batch", "max_usd", "max_minutes")
        )
        or args.live
    ):
        parser.error("external-stage options are invalid for offline execution")
    if args.stage == "freeze":
        if args.self_check or not args.input_manifest or not args.output_dir:
            parser.error("freeze requires an input manifest and new output directory")
        manifest = freeze(args.input_manifest, args.output_dir, pilot_dir=args.pilot_dir)
        print(manifest["experiment_id"])
        return 0
    if not args.self_check or args.input_manifest or args.pilot_dir:
        parser.error("offline requires --self-check and uses the bundled fixture")
    with TemporaryDirectory(prefix="eval-004-") as temp:
        results = offline_check(args.output_dir or Path(temp) / "evidence")
    print(json.dumps({r["group"]: r["probes_passed"] for r in results}))
    return 0 if all(r["probes_passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
