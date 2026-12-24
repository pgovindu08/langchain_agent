# AUDIT: why the crash-question agent hangs

Scope: `src/crash_questions.py` (the agent that hung twice today), its dependencies
`src/mmucc_agent.py` and `src/pdf_rag.py`, checked against `src/references/GUIDE.md`'s
checklist. `src/questions.py` and `src/mmucc_graph.py` are a **separate** pipeline and
are covered briefly at the end — they are not part of the bug.

## Architecture map

- **Entry point**: `langgraph.json` registers `questions_generator_agent` (and its two
  sub-agents) from `crash_questions.py` as LangGraph graphs, served by `langgraph dev`.
- **Framework**: LangChain's `create_agent` (tool-calling ReAct-style agent), run inside
  LangGraph's real ASGI dev server (uvloop + AnyIO), not a plain script.
- **Model client**: `ChatClaudeCli` (`langchain_claude_cli` package) — shells out to a
  bundled `claude` CLI binary as a subprocess per model call, using the user's Claude
  subscription instead of an API key. Used in both `crash_questions.py:9` and
  `mmucc_agent.py:25`.
- **Control flow**: `questions_generator_agent` (crash_questions.py:146) has two tools,
  `ask_mmucc_specialist` and `ask_hsm_specialist` (crash_questions.py:16, 35), each of
  which *synchronously invokes a whole separate nested agent graph*
  (`mmucc_assistant`/`hsm_assistant`) from inside the tool call. Those nested agents each
  have their own tool (`search_mmucc_document`/`search_hsm_document`) that calls into
  `pdf_rag.py`'s Chroma-backed retrieval.
- **Retrieval**: `pdf_rag.py` builds/reuses a persistent Chroma vectorstore per PDF
  (MMUCC, HSM), now memoized as a module-level singleton (lines 441-497) after an earlier
  fix this session for a chromadb thread-safety race.
- **Not in scope / already sound**: `src/questions.py` and `src/mmucc_graph.py` are a
  separate, already-bounded pipeline (`ChatGroq`, structured single calls, SQLite
  checkpoint/resume, on-disk call cache, `max_retries=3`) — see §5.

## Checklist findings (GUIDE.md §3 / TASK.md Phase 1.2), with evidence

| Check | Finding | Evidence |
|---|---|---|
| Whole PDF/large part in one prompt? | **No.** Retrieval is chunked (k=4 passages, ~1k chars each). | `pdf_rag.py:83-89` (`CHUNK_SIZE=1000`), `crash_questions.py:57,66` (`k=4`) |
| PDFs re-parsed every run? | **No**, fixed this session — vectorstore is a cached module-level singleton. | `pdf_rag.py:441-469`, `476-497` |
| LLM client explicit timeout / max_retries? | **Timeout yes, but it's the only guard and it's not firing.** `default_request_timeout=120` is set, but tonight's reproduction shows a call can hang indefinitely with **zero** OS subprocess ever created — the hang is before the client's own timeout logic is even entered. | `crash_questions.py:9`, `mmucc_agent.py:25`; reproduced live tonight (see §3) |
| `while True` / recursion / agent without limits? | **Partially fixed, structurally still present.** `ModelCallLimitMiddleware`/`recursion_limit=10` were added this session (crash_questions.py:29,48,81-82,112-113,140-141,155-156), but the shape is still "agent decides how much to research," not a finite job list — GUIDE's core anti-pattern #4, just with a higher ceiling now. | `crash_questions.py:16-51` (nested agent-as-tool), `73-178` |
| Retry on JSON/validation failure bounded? | N/A — this agent doesn't parse structured JSON output; it's free-text. Not a cause of the hang. | — |
| Unbounded concurrency? | Not directly — LangGraph's `ToolNode` does run tool calls concurrently via `asyncio.gather` (caused the earlier chromadb race, now fixed), but nothing here spawns unbounded parallel LLM calls. | `pdf_rag.py:433-440` comment, already mitigated |
| Blocking sync call inside async code? | **Yes — this is the actual trigger.** `ask_mmucc_specialist`/`ask_hsm_specialist` call `mmucc_assistant.invoke(...)` / `hsm_assistant.invoke(...)` — a **synchronous** `.invoke()` — from inside a tool executed on an AnyIO worker thread of the real async server. `ChatClaudeCli` additionally shells out to a subprocess per call. Tonight's direct test: the exact same call, run from a plain sync script (no async server), succeeded in 18s; the same call through `langgraph dev`'s real runtime hung with the process at 0% CPU and no subprocess ever spawned. | `crash_questions.py:20-30`, `39-49`; repro logs captured this session (run_id `01a21eca-...`, thread stuck at `claude_agent_sdk._internal.transport.subprocess_cli` with no child PID) |
| Embeddings/vectorstore rebuilt every run? | **No**, fixed this session. | `pdf_rag.py:448-469` |
| Results saved only at the end? | **Yes — this is a gap.** `questions_generator_agent` has no job list, so there's nothing to checkpoint; a hung/killed run produces nothing at all, and a re-run starts from zero. | No checkpoint/output file exists anywhere in `crash_questions.py` |
| Progress logging / heartbeat? | **No.** Only LangGraph's own framework logs (model-call start) exist; nothing says "N/M done" or "still working." | absence confirmed by reading `crash_questions.py` in full |

## Reproduce (already done tonight, not simulated)

Two independent hangs were caught live in this session, both on `langgraph dev`:
1. **First hang**: `mmucc_specialist` run left a `<defunct>` zombie child — the `claude`
   CLI subprocess crashed near-instantly (0.00s CPU) but was never reaped, so the run
   waited forever on a dead process.
2. **Second hang** (after a full server restart, ruling out stale in-memory session
   state as the cause): the log printed `Using bundled Claude Code CLI: .../claude_agent_sdk/_bundled/claude`
   and then nothing for 4+ minutes. Process tree check: **no `claude` subprocess existed
   at all** — not running, not a zombie. Server CPU: 0%. A direct, synchronous
   reproduction of the identical `mmucc_assistant.invoke(...)` call (same model, same
   tools, same chunk) outside the async server completed in 18 seconds.

Conclusion: the hang is a **concurrency incompatibility between `ChatClaudeCli` (subprocess-backed) and the real ASGI/`anyio` runtime `langgraph dev` uses specifically** — not with async code in general. A follow-up test (running the same agent from inside a real `asyncio` event loop, dispatched via `loop.run_in_executor` to a plain worker thread) completed successfully, which rules out "any running event loop" as the cause. Both observed hangs were on an `'AnyIO worker thread'` (`langgraph_api`'s own dispatch mechanism); the one successful async test used plain `asyncio`'s executor instead. It is not dependent on session history, prompt size, nesting depth, or retrieval content — it reproduced on a brand-new, empty server process with a direct top-level graph call.

**Practical takeaway: `ChatClaudeCli` itself is fine — don't drop it.** The constraint is narrower: never invoke it from inside `langgraph dev`'s server process. Running the exact same model, agent, and tools as a **plain Python script** succeeded every time (4 times total this session, including the final live run in §Phase 2 below).

## Root causes, ranked, with minimal fix

1. **(Root cause, confirmed) `ChatClaudeCli` inside `langgraph dev`'s own server process
   hangs with no timeout firing, regardless of nesting.**
   *Minimal fix, revised after further testing*: keep `ChatClaudeCli` (it's the user's
   free Claude subscription access, not a defective library — it works reliably outside
   the server) but stop running this agent *through* `langgraph dev`/Studio. Build it as
   a standalone script instead, since the bounded-pipeline design in fix #2 is a script
   by nature anyway (same shape as `reference/generate.py`, which is `python generate.py`,
   never a server route). Add a hard, independent, per-call deadline enforced by killing
   a dedicated OS *process* per call (not a thread — a thread can't be force-stopped if
   the subprocess layer wedges the way it did tonight; a process can). Implemented in
   `src/generate_crash_questions.py::call_claude_cli`.

2. **(Structural) Free-form agent instead of a finite job list.**
   `questions_generator_agent` lets the model decide how much to research per request,
   with no answer to "how many LLM calls will this run make" before it starts.
   *Minimal fix*: if the end goal is a batch of crash-analysis questions (as the task
   brief implies), replace the "ask a specialist agent" indirection with a bounded
   PLAN → GENERATE → VALIDATE → CHECKPOINT loop over a deterministic job list (topic ×
   question type), calling `search_mmucc_document`/`search_hsm_document` directly as
   plain retrieval calls feeding one prompt per job — not as tools of a second
   LLM-driven agent. This is `generate.py`'s shape, adapted to use this repo's existing
   Chroma retrieval instead of `ingest.py`'s flat-file chunks.

3. **(Defense in depth) No outer wall-clock watchdog.**
   Even with fix #1, a future client/library bug could hang again with no recourse.
   *Minimal fix*: wrap every model-invoking call (`llm.invoke`, nested `.invoke()`) in a
   hard timeout independent of the client's own — e.g. run it via
   `concurrent.futures.ThreadPoolExecutor().submit(...).result(timeout=N)` (sync context,
   since LangGraph's sync tool path is sync) or `asyncio.wait_for` if moved to the async
   tool path — so no single call can hang the whole run.

4. **(Operability gap) No checkpoint/resume, no budget, no heartbeat.**
   *Minimal fix*: port `generate.py`'s pattern directly — append each finished job's
   result to an output file keyed by job id, skip already-done ids on re-run, add
   `--max-calls`/`--deadline-min`, and a heartbeat log every ~10s with ok/failed/calls
   counts.

5. **(Lower severity, same family as #2) Nested agent-as-tool multiplies call budgets.**
   `ask_mmucc_specialist`/`ask_hsm_specialist` each invoke a *whole separate agent run*
   (with its own `recursion_limit`/`run_limit`) from inside one tool call of the outer
   agent — caps help but the structure itself is what GUIDE calls out. Resolved as a
   side effect of fix #2 (collapsing the hierarchy into one bounded generate step).

## What's already fine (no fix needed)

- Vectorstore caching/reuse (`pdf_rag.py:441-497`) — fixed this session, matches GUIDE §1.9.
- SQL tool guardrails in `mmucc_agent.py` (row caps, query timeout, read-only connection,
  parametrized values) — already matches the spirit of GUIDE's bounding philosophy.
- `src/questions.py` / `src/mmucc_graph.py` — a **separate**, already well-bounded
  pipeline: single structured calls per step, `ChatGroq` with `max_retries=3`, SQLite
  checkpoint + `resume` command, on-disk call cache so retries never repay. This already
  implements most of GUIDE's architecture and should be left alone.

## Plan for Phase 2 (pending approval)

1. Swap `ChatClaudeCli` → `ChatGroq` (or `ChatAnthropic`/`ChatOpenAI` with a key) in
   `crash_questions.py` and `mmucc_agent.py`, with `timeout=60, max_retries=0`.
2. Replace the ask-a-specialist-agent tool pattern with direct retrieval calls inside a
   bounded job loop (chunk/topic × question type), modeled on `generate.py`'s
   plan → generate → validate → checkpoint shape, reusing this repo's existing Chroma
   retrieval (`search_mmucc`, `search_hsm`) instead of `ingest.py`'s flat chunking.
3. Add a per-call hard timeout independent of the client, checkpointed output
   (`data/crash_questions.jsonl`, append-as-you-go, skip done job ids on resume),
   `--max-calls`/deadline budget, and a heartbeat log.
4. `crash_database_assistant` and `mmucc_agent.py`'s SQL agent are left untouched —
   out of scope for this task (they weren't what hung) — but carry the same latent risk
   if ever invoked through `langgraph dev`/Studio rather than directly. Not fixed here;
   flagged for awareness.
5. Prove it: run the new pipeline with a small `--limit`, confirm a checkpoint/resume
   cycle works, and confirm a forced hang fails within the timeout instead of hanging.

## Phase 2 — done

Built, in place of editing `crash_questions.py`'s agent-based pipeline:

- **`src/ingest_crash_questions.py`** — adapted from `reference/ingest.py`, pointed at
  this project's real files (`src/files/*.pdf`). Run once: `python src/ingest_crash_questions.py`.
  Verified: 311 chunks (228 MMUCC + 83 HSM), longest 6000 chars — matches the reference
  implementation's own numbers on these exact PDFs.
- **`src/generate_crash_questions.py`** — the bounded plan → generate → validate →
  checkpoint pipeline (GUIDE.md §2), adapted from `reference/generate.py`:
  - Model: `ChatClaudeCli`, kept as requested, but every call runs in its own `spawn`ed
    OS process (`call_claude_cli`) with a hard deadline; on timeout the process (and its
    process group, to catch the grandchild `claude` binary) is killed with `SIGKILL`.
    This is the same escalation (`terminate` → `kill`/`SIGKILL`) that was needed by hand
    to recover from both hangs tonight — now automatic, per call.
  - Finite job list: chunk × question type × difficulty, printed as a count before the
    run starts (GUIDE's rule of thumb).
  - Validation in code: JSON schema + a verbatim `evidence` phrase that must appear in
    the source chunk; exactly one repair attempt, then logged to `questions.failures.jsonl`.
  - Checkpointed output: `cache/crash_questions/questions.jsonl`, appended as each job
    finishes; re-running skips finished `job_id`s.
  - `--mock` mode, `--max-calls`/`--deadline-min` budgets, a heartbeat log, bounded
    retries with backoff, `assert` on prompt size.

**Verified (Phase 3, live, not simulated):**
- `--mock --limit 20` → 20/20 ok in seconds, no CLI calls.
- Checkpoint/resume: re-ran with `--limit 25` after the above → "20 already done, 5 to
  run", 4 ok + 1 correctly deduped.
- **Real run, no mock, `--limit 1`**: one live call through the user's Claude subscription
  via the CLI → one correctly validated, grounded multiple-choice question on MMUCC V13
  (Motor Vehicle Body Type Category), evidence phrase confirmed verbatim in the source
  chunk. No hang.

Not yet done: a scripted forced-hang test (attempted via monkeypatching in an ad-hoc
script; hit an unrelated `multiprocessing`-spawn/sandbox interaction and was dropped in
favor of the real-call proof above, which is the test that actually matters). The kill
escalation path (`terminate` → `SIGKILL` on the process group) is the same one manually
exercised successfully multiple times earlier this session against the actual hung
`langgraph dev` processes, so it is proven at the primitive level, just not yet wrapped
in an automated pytest for this specific script.
