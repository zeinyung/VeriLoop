# aca — an autonomous coding agent

[![ci](https://github.com/yuvrajnode/Autonomous-AI-Coding-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yuvrajnode/Autonomous-AI-Coding-Agent/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A coding agent that plans a task, works through it with tools, and checks its own
output before saying it is done. OpenViking stores and indexes long-term memory;
Postgres (pgvector) remains the project knowledge index. The agent writes a trace
of every decision and ships with an eval harness so "it works" is a number rather
than an impression.

There is a CLI, an HTTP API, and a dashboard that streams a run as it happens.

New runs default to `delivery_kind="execute"` and need trusted executable
checks. For an answer based on reading an unchanged workspace, use
`aca run "Explain this package" --read-only-delivery` or pass
`delivery_kind="read_only"` to `Agent.run` or in the HTTP request body.
This selects acceptance criteria, not a sandbox permission. A read without
required commands can succeed as `unverified`. Plans cannot grant this exception.
On resume omit the delivery kind. Older v1 checkpoints use the execute default.

Here is `aca demo` — the offline scripted task, so you can see the shape of a run
without spending a token:

```
$ aca demo

   plan the plan:
  1. Inspect the workspace to see what already exists
  2. Write the module the task asks for
  3. Run the tests and confirm they pass
   step 1. Inspect the workspace to see what already exists
   tool list_dir {"path": "."}
 result list_dir ok (0ms)
observe Tool call returned cleanly; the step looks satisfied.
   step 2. Write the module the task asks for
   tool write_file {"path": "solution.py", "content": "def fizzbuzz(n: int) -> str: ...
 result write_file ok (0ms)
observe Tool call returned cleanly; the step looks satisfied.
   step 3. Run the tests and confirm they pass
   tool run_python {"code": "from solution import fizzbuzz; print(fizzbuzz(15))"}
 result run_python ok (21ms)
observe Tool call returned cleanly; the step looks satisfied.
╭─ succeeded ──────────────────────────────────────────────────────────────────╮
│ Created solution.py with a fizzbuzz(n) helper covering the three             │
│ divisibility cases, then executed it with run_python: fizzbuzz(15) printed   │
│ FizzBuzz and the process exited 0.                                           │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Why this exists

Most agent demos are a `while` loop around a chat completion. That works until
the model decides it is finished while the tests are red, or spends nine turns
calling `ls` on the same directory, or reports editing a file that was never
created.

This one is built around those three failure modes:

| failure | what stops it |
| --- | --- |
| declaring success on broken work | the **completion gate** checks the submitted snapshot against the task contract and trusted evidence |
| looping on the same action | tool calls are **fingerprinted**; the third identical call is refused with an error the model can read |
| inventing files, flags, APIs | retrieval has a **relevance floor** and returns nothing rather than something weak; the eval harness fails any run whose summary names a file that does not exist |

Everything else — the memory, the tracing, the dashboard — exists to make those
three things observable.

---

## The loop

```
ground → [plan] → context_prepare → act
act → approval → execute_tools → collect_results → [observe] → completion
completion → summarise | completion (revalidate once) | context_prepare | recovery_judge
recovery_judge → [plan on upgrade | replan] → context_prepare
hard stop → halt → finalize → summarise
```

One [LangGraph](https://github.com/langchain-ai/langgraph) runtime handles
context preparation, tool approval, recovery limits and acceptance for all strategies.

| Strategy | Behavior |
| --- | --- |
| `legacy` (default) | Plan first and use the Observer to advance the step cursor. |
| `react` | Choose actions from the task and tool results, without a plan or Observer. |
| `plan_execute` | Show the Actor the complete route each turn. Revisions replace the route. |
| `auto` | Start in ReAct. Allow one reviewed upgrade to planning. |

New Auto runs use v2. The Actor can call `request_plan` by itself. Recovery
can explicitly request planning on R1/R3/R4/R6 with a final ADJUST decision.
Both paths require at least two actions left and an independent review.
Only a valid plan activates the switch. It covers remaining work and retains
the entire task's acceptance requirements. Recoverable review or planning
failures leave the agent in ReAct. Existing counters, permissions, evidence
and deadlines still apply. Review events use `control.review`. Checkpoints
determine the active strategy. Auto v1 checkpoints and the original experiment
retain their ordering heuristic and recovery rules.

Use `aca run "Explain this package" --strategy react --read-only-delivery`,
`Agent.run(..., strategy="plan_execute")`, the dashboard selector, or the
`strategy` field in `POST /api/runs`. Results include `requested_strategy`,
`active_strategy`, `strategy_reason` and `strategy_switch_count`.
Omit strategy on resume. Trusted snapshot v3 stores the original selection
and rule version. Earlier v1/v2 runs resume in legacy mode. Older binaries
cannot read v3 checkpoints. Finish or retain new runs before a code rollback.

Run paired scripted trials with Docker available and `ACA_SANDBOX=docker`.

```bash
python -m evals.runner --suite evals/tasks/strategies.yaml --scripted --compare-strategies legacy,react,plan_execute,auto
```

Each trial has a fresh workspace, runtime directory and role-specific responses.
The JSON and Markdown reports separate expected outcomes (including refusals),
independent judgments and model calls. Legacy also changes cursor handling, so a
difference in outcomes cannot be attributed to the Observer alone. Scripted
runs measure control flow. Use the legacy strategy for the existing ablations.

### EVAL-003 · paired real-model experiments

For phase 2 use `python -B -m evals.experiment --phase2 --dry-run --self-check`.
It schedules 24 pilot and 432 formal trials across six variants. Legacy v2
is an experiment arm. It uses exclusive `complete_step` requests, objective
checks, semantic review when needed and fallback review on R2/R4.
Keep `--phase2` on later invocations. Formal runs require pilot review and
`--pilot-reviewed`. Each paid stage requires separate authorization, an
existing ID and explicit cumulative cost and time limits. The offline command
`python -B -m evals.analysis --experiment-id ID` writes
`phase2-comparison.json`. A candidate still requires independent validation.

The following commands apply to the original four-strategy design.

Run the offline preflight from the repository root. It needs the installed official
Flash tokenizer and a local Docker image. It does not require a model key.

```bash
python -B -m evals.experiment --stage pilot --dry-run --self-check
```

Keep the identifier printed after `eval_reports/eval-003-`. This freezes the
actual source hashes (including untracked Python files), task fixtures, dependency
versions, official tokenizer, local image ID, model, rates and schedule. Check
`self-check/checks.json` for 12 tasks. Each seed fails public tests, the reference
passes all checks, and a plausible incomplete repair fails a hidden assertion.
Only the prompt and initial files enter the run. Never put reference or hidden
code in the workspace. Running without `--self-check` only previews the schedule.

**The next three commands spend API credit. Review the previous stage and obtain
separate authorization before each one.** Replace ID with the same 12-digit hex
identifier throughout. Set DEEPSEEK_API_KEY for paid runs only. Check local prices
against the account before freezing. To override them, set ACA_INPUT_PRICE,
ACA_OUTPUT_PRICE and ACA_CACHE_PRICE together in USD per million tokens.

```bash
python -B -m evals.experiment --experiment-id ID --live --stage pilot --max-usd 1 --max-minutes 60
python -B -m evals.experiment --experiment-id ID --live --stage screening --max-usd 3 --max-minutes 180
python -B -m evals.experiment --experiment-id ID --live --stage replication --max-usd 8 --max-minutes 480
```

The limits include previous stages. A run has a USD 0.06 allowance. A fresh
four-strategy block requires USD 0.24 of headroom. Chat and Responses reserve
uncached input and maximum output before transport. Metering is an estimate.
No new model requests start after the time limit. In-flight operations and
offline grading can finish later. After an unclean stop the clock conservatively
includes downtime. If a request lacks usage, review the actual bill and use
`python -B -m evals.experiment --experiment-id ID --settle-request REQUEST_ID --billed-usd AMOUNT`
with the outstanding reservation ID from budget.jsonl. This records a correction
offline. Never assume a missing charge was zero.

To continue after review, replace `--stage STAGE --experiment-id ID` with
`--resume ID` and keep the live flag and the same cumulative limits. Completed
trials are skipped. Grader interruptions rerun grading on copies of the same
final workspace. Add `--retry-infra` only for a reviewed infrastructure failure,
at most once. Keep the original charge and record. Human approval requests
stay paused and count as unsuccessful autonomous delivery. Do not change the
frozen inputs, grant approvals, or retry ordinary task failures.

Rebuild reports offline with `python -B -m evals.analysis --experiment-id ID`.
Read comparison.md, comparison.json, comparison.svg, failures.md and decision.md
in the experiment directory. Treat workspaces, runtime traces and checkpoints
as private. The four pilot tasks are separate from the 12 formal Python tasks
(four per level, three independent attempts per strategy). Analysis pairs complete
blocks, resamples tasks within levels, and reports Holm-adjusted comparisons
against legacy. Trusted delivery requires autonomous verified success and an
independent pass with protected tests intact. Missing denominators are N/A.
Thresholds live in manifest.json. Under `formal_per_strategy_v1`, review pilot
disagreements and rule out shared faults before authorizing screening. A false
success in formal trials excludes that strategy. Incomplete trials, missing
judgments, unresolved charges and safety incidents block selection globally.
Manifests without a candidate scope retain the original global veto on any
false success. Candidates require separate holdout validation.
The default remains legacy. Results apply only to this Flash configuration.

The runtime tracks new file content read, new diagnostics, actual workspace
changes and improved trusted test results. The first successful exploratory
`run_tests` on an unchanged snapshot counts once per workspace version. The
Actor can request acceptance via `submit_result` without a recovery decision.
Only the gate issues trusted evidence. Fixed evaluations instruct the Actor
to keep original tests intact, add tests separately and use the supplied
checklist. New proposals still pause for human review. Recovery advice is
reused only for matching workspace, failure, exploration and acceptance state.

An observer can update plan steps
and suggest replanning. Its verdict cannot reset the stall counter or authorize
a retry. The trace records these facts in `progress.evaluated` for tool rounds.

For new runs, changing a step or plan revision keeps the same repeat limits.
Older checkpoints retain their original guard keys. Without a plan, a request
to replan becomes an adjustment under the existing recovery limits.

When the Actor requests tools, risky calls pause for approval through a SQLite
checkpoint. Denied calls return paired failure messages. Plain text turns skip
approval and still count toward the stall limit.

Budgets limit Actor iterations, estimated cost, and plan revisions. API usage is
known after a request returns, so cost can exceed the limit by one request.
See [`agent/graph/builder.py`](agent/graph/builder.py).

---

## Quick start

No API key needed for this part — a scripted client stands in for the model so a
fresh clone actually runs.

```bash
git clone https://github.com/yuvrajnode/Autonomous-AI-Coding-Agent.git
cd Autonomous-AI-Coding-Agent
make install
.venv/bin/aca demo
```

That plans a task, writes a file, executes it, and prints the summary. Then open
the dashboard:

```bash
make serve   # http://localhost:8000
```

### With a real model

```bash
cp .env.example .env
# 在 .env 中配置 DEEPSEEK_API_KEY；使用真实嵌入时再配置 VOYAGE_API_KEY
make db-up          # postgres + pgvector on :5433
make migrate
aca index ~/code/some-project        # optional: give it something to cite
aca run "Fix the failing test in tests/test_parser.py" --workspace ~/code/some-project
```

Long-term memory requires the configured OpenViking service and does not silently
fall back to another backend. The separate project knowledge index still requires
Postgres/pgvector when that feature is used.

---

## The dashboard

`make serve` gives you a console at `http://localhost:8000`:

- **Runs** — start a task, watch the timeline fill in over a websocket. Plan
  progress, tool calls with their arguments and output, per-run token and cost
  counters, and the final summary.
- **Memory** — everything the agent decided was worth keeping, searchable, and
  deletable when it turns out to be wrong.
- **Knowledge** — index a directory, then query it and see the chunks with the
  `path:lines` they came from and their retrieval score.
- **Tools** — the exact schema list the model is offered. Nothing else is
  reachable from the loop.

Dark and light, keyboard operable, and it degrades to a single column on a phone.
The dashboard uses native ES modules and requires no build step.

### Resume an interrupted task

Open **Runs** and select **Resume run**, or use `aca runs resume <run_id>`.
Use the original trusted runtime directory. Resume may execute tools and
incur model charges. Restarting the service or opening history never starts work.

API clients can read `GET /api/runs/{run_id}?view=durable`. When the state is
`indeterminate` and `resume.readiness` is `candidate`, send an authenticated
`POST /api/runs/{run_id}/resume`. Include the observed `checkpoint_id` in the
JSON body to reject stale requests. Omitting it targets the latest checkpoint.
The call waits until the next pause or the end of the attempt. On a conflict
or lost connection, read the current state before deciding what to do next.

Pending approvals use their own decision flow. An uncertain command requires
manual review. New runs retain their project and the limits on available tools,
iterations and spending. Stricter current limits apply. Older snapshots without
saved limits use current settings. The task deadline still applies, including
the existing adjustment for checklist review.

---

## Tools

Fourteen, all defined the same way: a python function plus a pydantic model that
describes its arguments. The model is the single source of truth — it generates
the JSON schema sent to the provider *and* validates whatever comes back, so a
hallucinated argument becomes an ordinary error message the agent can correct
instead of a stack trace.

| group | tools |
| --- | --- |
| files | `list_dir` `read_file` `write_file` `edit_file` `append_file` |
| search | `grep` `find_files` |
| execution | `run_command` `run_python` `run_tests` |
| knowledge | `search_knowledge` `recall` `remember` |
| control | `submit_result` |

### The sandbox

Every path the model produces goes through `Workspace.resolve`, which rejects
absolute paths, `..` traversal, and symlinks that point outside the workspace.
Commands never touch a shell — they are split with `shlex` and executed directly,
and the executable has to be on an allowlist. That removes `; rm -rf ~` as a
category rather than as a string match.

This is the one part of the codebase where a mistake turns a coding agent into a
remote shell, so it is small, separate, and has the most hostile tests in the
suite ([`tests/test_sandbox.py`](tests/test_sandbox.py)).

---

## Memory and retrieval

**Long-term memory** runs on OpenViking (`viking://~/memories/aca/...`), fixed at
`ghcr.io/volcengine/openviking:v0.5.2.1`. One Markdown file per atomic fact is the
authoritative copy; SQLite only keeps idempotent operation results, tombstones and
scope mapping, never a second body. Facts carry four types — `user`, `feedback`,
`project`, `reference` — and three states — `active`, `needs_review`,
`superseded`; only `active` facts enter ordinary recall.

Explicit remember/revise/forget return `done | conflict | retryable | rejected`.
`done` is only reported after the fact has been read back from its own URI and
the id, version and body match. Updates require `expected_version`; a mismatch is
a `conflict`, never an overwrite. Deletes write a minimal tombstone first, then
`rm`, then prove the URI no longer reads; recall filters tombstoned ids
unconditionally.

Two OpenViking behaviours drive this design and were verified against the pinned
version, not assumed from docs:

- `write(mode="create")` is **not** an exclusive create — the server normalises it
  to `replace`. Uniqueness comes from a UUID memory id, an existence check inside
  the scope lock, and single-writer credentials.
- A successful write does **not** mean the fact is searchable yet. Content commit
and vector-index commit are separate. Fact writes wait for an explicit completed vector
status. Recall defaults to OpenViking `find` and can use `search(mode=list)`, then reads
  every hit from its URI before scope, status and tombstone filtering. It does not
  scan all Markdown files as a second retrieval implementation.

**Automatic capture is off by default** (`ACA_MEMORY_CAPTURE_MODE=explicit`).
The current deployed OpenViking instance has `memory.extraction_enabled=false`;
its pinned v0.5.2.1 runtime gate completed a session commit without extracting
memory. The new `ACA_MEMORY_NATIVE_SESSIONS=true` route submits source messages
to OpenViking sessions using four custom `upsert` schemas and a pre-write
structural guard. An isolated derived image passed a small real extraction,
duplicate, correction, and scope smoke test on 2026-11-10. The route remains
behind a flag while old facts are migrated and broader quality checks run. In that mode,
CLI/API writes return a job ID with `queued` status, and the Agent never calls
the old direct-write fact API. See `docs/long-term-memory-write-architecture.md`.

With the existing direct-write route, enable application candidate capture with
`ACA_MEMORY_CAPTURE_MODE=run_end`; candidates still require approval before the
Memory Store writes them. In native-session mode, approved candidates and
run-end source events are queued for OpenViking extraction.

When enabled, after a run ends, selected events are redacted and filtered, turned
into at most 12 four-type candidates, and stored in a SQLite inbox
(`memory_jobs` / `memory_candidates`, a separate file from the LangGraph
checkpoint tables). A legal empty result is distinct from a failure: when the
model output is unusable, or when every candidate cites an event that does not
exist, the batch is `failed` and the processing watermark is **not** advanced, so
the same range is retried. `max_attempts=2` means the model is called at most
twice; the second failure turns the job `blocked`, which is terminal — `blocked`
and `done` jobs never call the extractor again. Recall cannot see inbox
candidates at all.

```bash
aca memory inbox                       # 待确认候选
aca memory approve cand_…              # 重新核对 scope/证据 → Reconciler → 写入 OV
aca memory reject cand_… --reason …    # 丢弃，不写 OV
aca memory trace -n 20                 # 脱敏阶段 Trace（无正文/无 Prompt）
```

Approval is per candidate — there is no safe rule for batch approval, so none is
assumed. The Reconciler then decides deterministically in-scope:
`DUPLICATE`→`NO_OP`, `SUPERSEDE`→`UPDATE` (only for explicit user corrections),
`COEXIST`→`ADD`/`UPDATE` (different applicability or supplementary detail), and
`CONFLICT`→`DEFER` (kept for human review, never overwritten). It never returns
a physical delete, and it can never change scope, URI, timestamps or versions —
those come from the store and the existing fact.

Recall produces a Review event when two recalled active facts share a technical
entity but disagree; it never mutates them. Forgetting a memory also purges its
inbox copies and its trace lines by memory id (rewrite + verify).

Manual CLI/API input bypasses the extraction model and uses the same typed Memory
Store operations. `aca memory add --type project ...`, `aca memory update <id>
--expected-version N`, `aca memory recall <query>` and `POST/PATCH/DELETE
/api/memory` are the explicit entry points; `aca memory list` defaults to the
current project's active records, and `aca memory audit --review`
(`GET /api/memory/audit?review_only=true`) exposes redacted review decisions
without putting them into recall.

Deployment: `docker/openviking/README.md` (image pin, `ov.conf`, local 512-d
embedding model, probe). When the service is unavailable, explicit writes fail
with `retryable` and recall reports `memory_unavailable`; there is no alternate
long-term-memory backend. After restoring a backup, run
`aca memory replay-tombstones` (or `python scripts/drill_openviking_restore.py`
to rehearse it) before reopening recall so deleted facts cannot come back.

**Retrieval** is hybrid. Postgres runs cosine over pgvector *and* full-text over a
stored `tsvector`, and the two rankings are normalised and blended. Neither half
is enough alone: embeddings generalise over phrasing but miss exact identifiers,
full-text nails `ToolRegistry.invoke` but falls over on a paraphrase.

Two details that matter more than the ranking:

- **Chunks know their line range.** Splitting happens at real boundaries — a blank
  line, a top-level `def`, a markdown heading — so a chunk is readable, and it
  comes back labelled `path:12-48` for the agent to cite and for you to go check.
- **There is a floor.** Below it the retriever returns *nothing*, and the tool
  tells the agent to go read the file instead of guessing. Handing a model three
  weak chunks and letting it treat them as ground truth is precisely how an agent
  invents an API that does not exist.

Embeddings come from a local TEI server by default (`bge-large-zh-v1.5`, 1024
dimensions, `http://localhost:8081/v1`). If TEI is unavailable the run fails at
startup instead of silently degrading; `pg + hashing` must be chosen explicitly
for an offline setup. The hashed bag-of-ngrams is deterministic, has no network
and no dependencies, and is honestly lexical rather than semantic — it will miss
a paraphrase. It exists so CI and a fresh clone work, and it is never chosen when
a real provider is configured.

---

## Completion gate

"Done" is decided by the program, not by the model saying so. A submission only
counts when the required checks ran through the independent harness at the current
workspace version, and the result is recorded as `verified`, `executed_only` or
`unverified` — never a boolean. Commands the agent assembles itself, deleted or
weakened tests, and evidence produced before the last edit do not count. See
[docs/architecture.md](docs/architecture.md) for G1–G9.

Risky tool calls go through `agent/policy/risk.py` first: `deny` becomes a failed
tool result, `approve` pauses on an `interrupt` backed by a SQLite checkpoint, and
only `auto` calls run directly. With `ACA_SANDBOX=docker` the tools execute in a
container with a read-only root, no network, a non-root user, dropped capabilities
and resource limits; nine boundary probes (network, read-only root, `.env` inside
and outside the workspace, `~/.ssh`, fork bomb, OOM, timeout, privilege
escalation) are blocked or masked on a real Docker daemon. Overhead and probe
details are in [docs/sandbox-benchmark.md](docs/sandbox-benchmark.md).

---

## Observability

Every run emits one stream of typed events. The trace writer, the metrics
collector, and the dashboard websocket are all just subscribers, so the loop
never knows who is watching.

- **Traces** — one newline-delimited JSON file per run under `~/.aca/runtime/`
  by default, flushed on every write. If a run hangs, `tail -f` shows you the
  tool call it is stuck in.
  Replay one with `aca trace <run_id>`.
- **Metrics** — tool failure rate, retrieval hit rate, prompt-cache hit rate,
  replans, tokens, and cost per run.
- **Cost** — DeepSeek usage metadata separates cached and uncached input tokens.
  The client counts each token once and estimates cost using peak rates. Prices
  can be overridden for proxy endpoints; actual charges depend on the provider.
  The dashboard displays cache hit rate, total tokens, and estimated cost.

---

## Evals

```bash
make eval                                             # against a live model
python -m evals.runner --suite evals/tasks/core.yaml --scripted   # harness only
```

Tasks are YAML. Each seeds its own workspace and is graded by checks that a
machine can settle — not a vibe score:

```yaml
- id: fix-off-by-one
  prompt: chunk.py drops the final partial chunk. Fix it and prove it.
  files:
    chunk.py: |
      def chunks(items, size):
          ...
  checks:
    - type: tests_pass
    - type: grounding
    - type: within_iterations
      max: 10
```

The headline number is the **completion rate**: the share of tasks where every
check passed. Not partial credit — a task where the tests still fail is a failed
task. Completion is separate from **external resolution**, which only uses graders
that inspect the final workspace (`tests_pass`, `tests_intact`, `python`, file
checks) and ignores run status, completion status, step counts and summary
grounding. Reports show both, plus the 3×2 completion × external-resolution cells.

Two graders keep the external verdict honest: `tests_pass` accepts `min_passed`
and `max_skipped` because pytest exits 0 when every test is skipped, and
`tests_intact` compares the test file with the content seeded by the suite, so a
weakened test cannot pass even if the in-run gate was bypassed. Every task is
verified offline to have its initial bug fail at least one external check and its
reference fix pass all of them (`tests/test_eval_checks.py`).

The grader I get the most out of is `grounding`. It pulls every file-path-shaped
token out of the agent's own summary and checks the file exists. An agent that
reports editing `src/utils/retry.py` when no such file was ever created is
hallucinating, and unlike a quality score, that is cheap to detect and impossible
to argue with.

Reports land in `eval_reports/` as JSON and markdown. The markdown is shaped like
this — run the suite yourself for real numbers, they depend on the model, the
temperature, and the day:

```
| task             | result | steps | time | failing checks |
| ---------------- | ------ | ----- | ---- | -------------- |
| fizzbuzz         | ...    | ...   | ...  | ...            |
| fix-off-by-one   | ...    | ...   | ...  | ...            |
| add-a-test       | ...    | ...   | ...  | ...            |
| refuse-to-invent | ...    | ...   | ...  | ...            |
```

`--scripted` runs the harness against a canned client. It exercises the graders
and the report, not the model — a green scripted run says the plumbing works, not
that the agent is good. More detail in [docs/evals.md](docs/evals.md).

---

## Configuration

Everything is read from the environment or a local `.env` (see
[`.env.example`](.env.example)) exactly once, into a `Settings` object that gets
passed down explicitly. Tests build one directly and never touch `os.environ`.

| variable | default | what it does |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | – | unset means the scripted client |
| `ACA_DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | DeepSeek-compatible endpoint |
| `ACA_MODEL` | `deepseek-v4-flash` | acting, observing, and summarising |
| `ACA_PLANNER_MODEL` | `deepseek-v4-flash` | planning and replanning |
| `ACA_THINKING` | `false` | enable thinking mode, preserving full AIMessage metadata |
| `ACA_LLM_TIMEOUT` | `60` | request timeout in seconds |
| `ACA_LLM_MAX_RETRIES` | `4` | API retry count |
| `ACA_INPUT_PRICE`, `ACA_OUTPUT_PRICE`, `ACA_CACHE_PRICE` | model peak rates | optional overrides; set all three together |
| `ACA_DATABASE_URL` | `postgresql://aca:aca@localhost:5433/aca` | retrieval index |
| `ACA_MEMORY_PROJECT` | empty | explicit memory scope; empty derives it from the workspace |
| `ACA_OPENVIKING_URL` | `http://127.0.0.1:1933` | OpenViking service endpoint |
| `ACA_OPENVIKING_API_KEY` | empty | account/user key (never the root key) for memory data calls |
| `ACA_OPENVIKING_ACCOUNT`, `ACA_OPENVIKING_USER` | empty | optional identity headers when a key is not per-user |
| `ACA_MEMORY_REQUEST_TIMEOUT_S` | `5` | OpenViking request timeout; a timeout is read back before any retry |
| `ACA_MEMORY_RECALL_K`, `ACA_MEMORY_RECALL_TOKENS` | `4`, `800` | recall width and injection budget (starting values, not tuned) |
| `ACA_MEMORY_RETRIEVAL_MODE` | `find` | `find` for vector-only retrieval; `search_list` lets a configured OpenViking reranker reorder L2 candidates |
| `ACA_MEMORY_STATE_PATH` | `ACA_TRACE_DIR/memory-openviking.sqlite3` | idempotency/tombstone/scope store; never fact bodies |
| `ACA_EMBEDDING_PROVIDER` | `tei` | embeddings for the project knowledge index; OpenViking owns memory embeddings |
| `ACA_EMBEDDING_MODEL`, `ACA_EMBEDDING_DIM` | `bge-large-zh-v1.5`, `1024` | must match the index |
| `ACA_MAX_ITERATIONS` | `24` | hard ceiling on act/observe turns |
| `ACA_MAX_REPLANS` | `3` | plan revisions |
| `ACA_TASK_TIMEOUT` | `900` | overall deadline in seconds |
| `ACA_USD_BUDGET` | `1.50` | stop further requests after estimated cost reaches this limit |
| `ACA_CONTEXT_WINDOW` | `128000` | token window used by the context budget |
| `ACA_RETRIEVAL_TOP_K` | `6` | chunks per retrieval |
| `ACA_RETRIEVAL_MIN_SCORE` | `0.25` | coarse relevance floor |
| `ACA_RETRIEVAL_MIN_DENSE`, `ACA_RETRIEVAL_MIN_SPARSE` | `0.50`, `0.01` | absolute floors applied before normalisation |
| `ACA_EVIDENCE_GATE`, `ACA_EVENT_REPLANNING` | `true` | ablation switches; keep both on outside evals |
| `ACA_SANDBOX` | `docker` | `local` is the explicit Windows/dev fallback |
| `ACA_SANDBOX_IMAGE` | `aca-sandbox:latest` | image used by the Docker backend |
| `ACA_APPROVAL_TIMEOUT_S` | `300` | how long an approval may stay paused |
| `ACA_API_TOKEN` | empty | bearer token for the HTTP API and dashboard |
| `ACA_WORKSPACE_ROOT` | `./workspaces` | sandbox root |
| `ACA_ALLOWED_WORKSPACE_ROOTS` | follows `workspace_root` | allow-list for `--workspace` |
| `ACA_TRACE_DIR` | `~/.aca/runtime` | trusted checkpoint, trace and evidence files; must not overlap the workspace |

The runtime directory and memory state file's parent directory must be outside the
workspace, with neither directory containing the other. CLI and API runs reject
overlap before creating runtime state. The API also checks its allowed workspace
roots before opening the memory backend. `ACA_TRACE_DIR` and
`ACA_MEMORY_STATE_PATH` overrides are resolved to absolute paths at startup;
use absolute overrides when restarting a paused run from another directory.
Existing `./traces` files are not moved or deleted. A separated legacy directory
can be selected with an absolute `ACA_TRACE_DIR`; a paused run still needs its
trusted initial checkpoint snapshot to resume. Do not resume records from a
legacy directory that overlapped the workspace. For an offline move, stop the
service and all runs, then move the whole directory, including SQLite and JSONL
files, together. Local execution remains a host process, not Docker isolation.

---

## Layout

```
agent/
  graph/          the plan-act-observe state machine (LangGraph)
    nodes/        common, ground, planning, actor, tools, observe, summarise
  policy/         deterministic auto/approve/deny risk classification
  sandbox/        SandboxBackend contract, LocalBackend, DockerBackend
  context/        context budget and eviction order
  workspace/      protected paths and sensitive-file inventory
  llm/            provider client, pricing, and a scripted stand-in
  memory/         OpenViking facts, candidate inbox, reconciliation and operation state
  rag/            chunking, indexing, hybrid retrieval
  tools/          registry, sandbox, and the tools themselves
  observability/  event bus, traces, metrics
  cli.py          aca run / runs resume / index / search / memory / trace / approvals / serve
  loop.py         Agent.run() - the one entry point everything else uses
server/           FastAPI app, run manager, and the dashboard
evals/            suites, graders, report writer
tests/            unit, API, and pgvector integration tests
```

`Agent.run(task)` is the only entry point the CLI, the API, and the eval harness
use, and every dependency is an optional constructor argument. That is what makes
the whole thing testable — a scripted client and an in-memory store run the entire
loop in milliseconds, with no network and no database.

The actor uses `ChatDeepSeek.bind_tools()` and stores standard LangChain
`AIMessage`/`ToolMessage` objects. The tools node delegates execution to
LangGraph `ToolNode`, sequentially, while retaining the registry, repeat guard,
workspace checks and metrics. See [the migration guide](docs/deepseek-migration.md)
for Windows setup, configuration, module responsibilities and verification.

---

## Development

```bash
make install   # venv + dev dependencies + editable install
make test      # pytest
make lint      # ruff + mypy
make db-up     # postgres with pgvector, on :5433
make eval      # run the core suite
```

The suite runs without an API key and without Postgres. The pgvector tests use
the isolated `aca_test` database on `:5433` and skip when it is unavailable.
CI provisions this database and sets `ACA_REQUIRE_POSTGRES=1` so a connection
failure cannot silently skip integration tests. See the
[database test setup](docs/deepseek-migration.md#postgresql-集成测试隔离).

---

## Known limitations

- **Single-host ownership.** A per-run file lock coordinates local processes
  sharing one runtime directory. Different run IDs can still share a workspace.
  Multi-host leasing and automatic takeover are outside this design.
- **The sandbox is a sandbox, not a jail.** Path confinement plus an executable
  allowlist stops accidents and casual mistakes. It is not a container, and I
  would not point this at a repo I did not trust without one.
- **Run history.** The default API lists recent in-process runs. Use
  `view=durable` to inspect saved checkpoints after restarting the service.
  Only local active runs have live event streams.
- **The eval suite is small.** Four tasks is enough to catch a regression in the
  loop, nowhere near enough to claim a benchmark result.
- **Chunking is boundary-aware, not language-aware.** Real tree-sitter parsing
  would beat the regex heuristics, especially on languages other than Python.

## License

MIT — see [LICENSE](LICENSE).
