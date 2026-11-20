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
| declaring success on broken work | a **separate observer call** that only sees the step and the raw tool output, and grades it on evidence |
| looping on the same action | tool calls are **fingerprinted**; the third identical call is refused with an error the model can read |
| inventing files, flags, APIs | retrieval has a **relevance floor** and returns nothing rather than something weak; the eval harness fails any run whose summary names a file that does not exist |

Everything else — the memory, the tracing, the dashboard — exists to make those
three things observable.

---

## The loop

```
ground → plan → act → approval → execute_tools → collect_results → observe
                ↑                                                 │
                ├─────────────────────────────────────────────────┤ continue
                └──── replan ←────────────────────────────────────┤ revise
                                                                  └→ summarise → done
budget reached → halt → summarise
```

Built on [LangGraph](https://github.com/langchain-ai/langgraph). Every edge out of
`act` and `observe` runs through a router, and the routers are the only place that
decides to stop — so there is always exactly one answer to "why did this run end".

`approval` only runs when the Actor asks for tools: risky calls (`approve` level)
pause through `interrupt` and a SQLite checkpoint, are executed by `execute_tools`
only after consent, and `deny` level calls become failed tool results. Plain text
turns skip the approval node.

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
No build step — it is one HTML file, one stylesheet, one ES module.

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
  cli.py          aca run / index / search / memory / trace / approvals / serve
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

- **One workspace, one process.** Runs are threads in a single process. Fine for
  a handful at a time, wrong for anything shared — there is no queue, no
  persistence of in-flight runs, and a restart loses them.
- **The sandbox is a sandbox, not a jail.** Path confinement plus an executable
  allowlist stops accidents and casual mistakes. It is not a container, and I
  would not point this at a repo I did not trust without one.
- **Run history is in memory.** The `runs` table exists in the schema; the API
  still serves history from a bounded in-process deque. Restarting the server
  loses the list, though the traces on disk survive.
- **The eval suite is small.** Four tasks is enough to catch a regression in the
  loop, nowhere near enough to claim a benchmark result.
- **Chunking is boundary-aware, not language-aware.** Real tree-sitter parsing
  would beat the regex heuristics, especially on languages other than Python.

## License

MIT — see [LICENSE](LICENSE).
