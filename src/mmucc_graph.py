"""
MMUCC Question Graph
--------------------
Reads the MMUCC 6th Edition guideline and builds a validated bank of
analysis questions a state DOT could ask of its crash data -- grounded in
the real crash_reports_2023_2026 database, not just the guideline text.

Sized for the Groq free tier:
  * every LLM step is ONE structured call (no tool-calling loops)
  * calls are throttled per model and retried on 429s
  * progress is checkpointed to SQLite and profiles are cached on disk,
    so a run that hits the daily quota continues the next day

Database grounding
  After each MMUCC element is profiled, a db_grounder step matches it
  against the live database schema (real table/column names -- this
  database does NOT use MMUCC element IDs as column names) and tags it
  mapped / partial / not_collected. The grounding critic then treats
  "not_collected" elements the same way it treats elements that need
  outside data: the question is flagged needs_data rather than silently
  marked answerable.

Usage
  export GROQ_API_KEY=...
  python mmucc_graph.py run                         # uses the bundled PDF + DB_PATH below
  python mmucc_graph.py run --pdf other.pdf --db other.duckdb
  python mmucc_graph.py run --provider mock --limit-elements 8   # fast, offline smoke test
  python mmucc_graph.py resume                      # after a quota stop (continues the last run)
  python mmucc_graph.py review --file review_bank.json   # after you edit the draft

  --provider {mock,groq,anthropic,claude_cli}  (env LLM_PROVIDER, default groq)
  --fresh    delete cache/calls/ before running, so prompt changes aren't served stale answers
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import operator
import os
import re
import sys
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

# =============================================================================
# 1. Settings
# =============================================================================

MODEL_A = os.getenv("MODEL_A", "openai/gpt-oss-20b")   # profiler + db grounder + organizer
MODEL_B = os.getenv("MODEL_B", "openai/gpt-oss-120b")  # composer + critic

DEFAULT_PDF_PATH = str(
    Path(__file__).parent / "files"
    / "MMUCC Guideline Model Minimum Uniform Crash Criteria 6th Edition (Revised).pdf"
)
# The live crash database. Its schema uses real TDOT-style column names
# (e.g. collision.WeatherCde, persondetail.AgeNmb) -- NOT MMUCC element IDs.
# db_grounder is what bridges the two.
DEFAULT_DB_PATH = os.getenv(
    "DB_PATH",
    "/Users/pranavgovindu/College/Research/Summer Research/crash_reports_2023_2026.duckdb",
)

CALL_CACHE = Path("cache/calls")      # every LLM answer, so retries/resumes never pay twice
OUT_DIR = Path("out")
USAGE_LOG = Path("out/usage.jsonl")
CHECKPOINT_DB = "mmucc_run.db"

MAX_REPAIR_ROUNDS = 2
QUESTIONS_PER_THEME = 12
CRITIC_BATCH = 8
DB_BATCH = 8               # elements per db_grounder call (schema is ~1.6K tokens; batch to amortize it)
MAX_REMARKS_CHARS = 3000  # caps the three huge elements (V37, V38, C7)

# Identifier / PII elements: no analytical value, so they never reach the LLM.
SKIP_ELEMENTS = {"V1", "V2", "V4", "V5", "V7", "V9", "V18",
                 "D2", "D4", "P1", "P2", "P11", "P12", "NM1"}

LEVELS = {"C": "Crash", "V": "Vehicle", "D": "Driver", "P": "Person", "NM": "Non-Motorist"}


# =============================================================================
# 2. Schemas: what each LLM call must return
# =============================================================================

Role = Literal["outcome", "factor", "filter"]
QType = Literal["descriptive", "comparative", "trend", "spatial", "before_after", "rate_based"]
Unit = Literal["crash", "vehicle", "driver", "person", "non_motorist", "county"]
DBStatus = Literal["mapped", "partial", "not_collected"]


class Profile(BaseModel):
    """element_profiler output: one per MMUCC element."""
    element_id: str
    roles: list[Role] = Field(description="How this element is used in analysis; can be more than one.")
    analytic_use: str = Field(description="One sentence: what a DOT analyst learns from this element.")
    key_attributes: list[str] = Field(description="Up to 6 attribute values, copied exactly, that matter most for analysis.")
    data_quality_notes: list[str] = Field(description="Hierarchies, officer judgment, 'Unknown' issues that could bias results.")
    questions: list[str] = Field(description="2-3 analysis questions a state DOT could answer with this element.")


class DBMapping(BaseModel):
    """db_grounder output: one per MMUCC element, matched against the live schema."""
    element_id: str
    status: DBStatus
    tables_columns: list[str] = Field(
        default_factory=list,
        description="Real 'table.column' pairs (copied exactly from the schema given) that store "
                    "this element's data. Empty if not_collected.",
    )
    notes: str = Field(description="How it maps (naming differences, which table), or why it isn't collected.")


class DBMappingBatch(BaseModel):
    mappings: list[DBMapping]


class AttrRef(BaseModel):
    element_id: str
    values: list[str] = Field(description="Attribute values copied exactly from the element record.")


class Question(BaseModel):
    text: str
    elements: list[str] = Field(description="MMUCC element IDs used, e.g. ['C7','V28','P7'].")
    attribute_refs: list[AttrRef] = Field(default_factory=list)
    qtype: QType
    unit_of_analysis: Unit
    why_dot_cares: str = Field(description="One sentence tying the question to a safety decision.")


class QuestionBatch(BaseModel):
    questions: list[Question]


class RepairedQuestion(BaseModel):
    question_id: str
    question: Question


class RepairBatch(BaseModel):
    repaired: list[RepairedQuestion]


class Verdict(BaseModel):
    question_id: str
    status: Literal["pass", "repairable", "needs_data", "reject"]
    reason: str
    fix_hint: str = ""


class VerdictBatch(BaseModel):
    verdicts: list[Verdict]


class MergedQuestion(BaseModel):
    text: str
    elements: list[str]
    keep_reason: str


# =============================================================================
# 3. LLM clients and the call helper
# =============================================================================
# Built lazily so the parser and tests run without a Groq key.

PROVIDER = os.getenv("LLM_PROVIDER", "groq")   # mock | groq | anthropic | claude_cli

# Per-call-kind tuning, keyed off the tag prefix (see role_of_tag). Composer runs
# warmer than the rest so gpt-oss doesn't repetition-loop into near-duplicates.
MAX_TOKENS = {"profiler": 1500, "db_grounder": 2500, "composer": 4000,
              "critic": 4000, "repair": 4000, "organizer": 1500}
TEMPERATURE = {"profiler": 0, "db_grounder": 0, "composer": 0.4,
               "critic": 0, "repair": 0, "organizer": 0}
_TAG_KIND = {"profile": "profiler", "dbmap": "db_grounder", "compose": "composer",
             "repair": "repair", "critic": "critic", "merge": "organizer"}


def role_of_tag(tag: str) -> str:
    """tag looks like 'profile:V3', 'dbmap:0', 'compose:vehicle', 'repair:r0:8',
    'critic:0', 'merge:q004' -- this is how a call's temperature/max_tokens are picked."""
    return _TAG_KIND[tag.split(":", 1)[0]]


class BadOutput(RuntimeError):
    """Unrecoverable parse/validation failure after one in-call re-ask. Never retried."""


class QuotaExceeded(RuntimeError):
    """A provider's daily/usage quota was hit. The run stops cleanly; resume later
    instead of sleeping through a multi-hour backoff that will fail anyway."""


_RATE_LIMIT_PAT = re.compile(
    r"429|rate.?limit|too many requests|overloaded|5\d\d\b|timed? ?out|"
    r"connection (reset|refused|error)", re.I)
_QUOTA_PAT = re.compile(r"tokens per day|daily (token|usage) limit|usage limit", re.I)


def is_rate_limit(err: Exception) -> bool:
    """RetryPolicy's retry_on. True only for genuinely transient failures -- unlike
    the old `isinstance(err, ValueError)` catch-all, BadOutput/QuotaExceeded (and any
    plain parse/validation error) are deliberately never retried."""
    if isinstance(err, (BadOutput, QuotaExceeded)):
        return False
    if isinstance(err, TimeoutError):
        return True
    return bool(_RATE_LIMIT_PAT.search(str(err)))


def _is_quota_error(err: Exception) -> bool:
    return bool(_QUOTA_PAT.search(str(err)))


_CLIENTS: dict = {}


def _groq_client(model_name: str, temperature: float, max_tokens: int):
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_groq import ChatGroq

    # A: profiler (~1.7K-token calls) + db_grounder (~3K-token calls, schema + batch) + organizer.
    #    20 s keeps the heavier db_grounder calls under ~8K tokens/min too.
    # B: ~4-5K-token calls -> 1 every 40 s
    every = 20 if model_name == MODEL_A else 40
    return ChatGroq(
        model=model_name, temperature=temperature, max_tokens=max_tokens,
        timeout=90, max_retries=0,       # one retry layer only: the graph's RetryPolicy
        reasoning_effort="low",          # gpt-oss reasoning tokens count toward your quota
        rate_limiter=InMemoryRateLimiter(
            requests_per_second=1 / every, check_every_n_seconds=0.5, max_bucket_size=1),
    )


def _anthropic_client(model_name: str, temperature: float, max_tokens: int):
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model_name, temperature=temperature, max_tokens=max_tokens,
                          timeout=90, max_retries=0)


def _client(model_name: str, temperature: float, max_tokens: int):
    """One client per (provider, model, temperature): composer and critic both run
    on MODEL_B but need different temperatures, so the model name alone isn't a safe
    cache key. mock/claude_cli don't keep a persistent client object."""
    key = (PROVIDER, model_name, temperature)
    if key not in _CLIENTS:
        if PROVIDER == "groq":
            _CLIENTS[key] = _groq_client(model_name, temperature, max_tokens)
        elif PROVIDER == "anthropic":
            _CLIENTS[key] = _anthropic_client(model_name, temperature, max_tokens)
        else:
            _CLIENTS[key] = None
    return _CLIENTS[key]


def _structured_invoke(chat_model, schema: type[BaseModel], system: str, user: str,
                        method: str = "function_calling"):
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{user}")])
    chain = prompt | chat_model.with_structured_output(schema, method=method, include_raw=True)
    return chain.invoke({"system": system, "user": user})


def _invoke_groq(model_name, temperature, max_tokens, schema, system, user):
    # method="json_schema" (not the "function_calling" default): Groq's gpt-oss models
    # sometimes answer in plain content instead of the forced tool call that
    # "function_calling" requires, which Groq then rejects with a 400 ("Tool choice is
    # required, but model did not call a tool") that the retry policy does not catch.
    # json_schema sidesteps the forced-tool-call path entirely.
    result = _structured_invoke(_client(model_name, temperature, max_tokens), schema, system, user,
                                 method="json_schema")
    usage = getattr(result["raw"], "usage_metadata", None) or {}
    return (result["parsed"], getattr(result["raw"], "content", None), usage,
            result.get("parsing_error"))


def _invoke_anthropic(model_name, temperature, max_tokens, schema, system, user):
    result = _structured_invoke(_client(model_name, temperature, max_tokens), schema, system, user)
    usage = getattr(result["raw"], "usage_metadata", None) or {}
    return (result["parsed"], getattr(result["raw"], "content", None), usage,
            result.get("parsing_error"))


_CLAUDE_CLI_TIMEOUT = 90
_CLAUDE_CLI_TOOLS_OFF = ["Bash", "Edit", "Write", "Read", "WebFetch", "WebSearch", "Glob", "Grep", "Task"]


def _claude_cli_worker(model_name, temperature, max_tokens, module_name, cls_name,
                        system, user, cwd, conn):
    """Runs in its own OS process (fresh `spawn`, no inherited state), in its own
    process group, so a stuck grandchild (the `claude` binary ChatClaudeCli shells
    out to) can be killed too -- a prior audit of this repo found ChatClaudeCli's own
    `default_request_timeout` does not reliably fire, so the parent enforces the real
    deadline from outside (see call_model/_invoke_claude_cli)."""
    try:
        if hasattr(os, "setsid"):
            os.setsid()
        import importlib

        from langchain_claude_cli import ChatClaudeCli

        schema = getattr(importlib.import_module(module_name), cls_name)
        model = ChatClaudeCli(
            model=model_name, temperature=temperature, max_tokens=max_tokens,
            default_request_timeout=_CLAUDE_CLI_TIMEOUT, max_retries=0, max_turns=1,
            cwd=cwd, disallowed_tools=_CLAUDE_CLI_TOOLS_OFF,  # pure text-in/JSON-out, no file access
        )
        result = _structured_invoke(model, schema, system, user, method="json_schema")
        parsed = result["parsed"]
        conn.send(("ok", parsed.model_dump_json() if parsed is not None else None,
                   getattr(result["raw"], "content", None),
                   getattr(result["raw"], "usage_metadata", None) or {},
                   str(result["parsing_error"]) if result.get("parsing_error") else None))
    except Exception as e:
        kind = "bad_output"
        try:
            from langchain_claude_cli import exceptions as cc_ex

            if isinstance(e, cc_ex.ClaudeCliBudgetExceededError):
                kind = "quota"
            elif isinstance(e, (cc_ex.ClaudeCliRateLimitError, cc_ex.ClaudeCliOverloadedError,
                                 cc_ex.ClaudeCliTimeoutError, cc_ex.ClaudeCliTransportError)):
                kind = "retryable"
        except ImportError:
            pass
        conn.send(("fail", kind, f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


def _invoke_claude_cli(model_name, temperature, max_tokens, schema, system, user):
    import multiprocessing as mp
    import signal
    import tempfile

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe()
    # Empty cwd: no repo file or CLAUDE.md leaks into this call -- pure text-in/JSON-out.
    with tempfile.TemporaryDirectory(prefix="mmucc_claude_cli_") as empty_cwd:
        p = ctx.Process(target=_claude_cli_worker,
                         args=(model_name, temperature, max_tokens, schema.__module__,
                               schema.__name__, system, user, empty_cwd, child_conn))
        p.start()
        p.join(_CLAUDE_CLI_TIMEOUT + 15)
        if p.is_alive():
            if hasattr(os, "getpgid"):
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            p.terminate()
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join()
            raise RuntimeError(f"rate limit (claude_cli): call exceeded "
                               f"{_CLAUDE_CLI_TIMEOUT + 15}s and was killed")
        if not parent_conn.poll():
            raise RuntimeError(f"rate limit (claude_cli): worker exited "
                               f"(code={p.exitcode}) without a result")
        msg = parent_conn.recv()
        if msg[0] == "fail":
            _, kind, message = msg
            if kind == "quota":
                raise QuotaExceeded(message)
            if kind == "retryable":
                raise RuntimeError(f"rate limit (claude_cli): {message}")
            return None, None, {}, message   # bad_output -> let ask() do its one re-ask
        _, payload, raw, usage, parsing_error = msg
        parsed = schema.model_validate_json(payload) if payload else None
        return parsed, raw, usage, parsing_error


_EID_RE = re.compile(r"\b([A-Z]{1,2}\d{1,2})\b")


def _mock_ids(text: str, limit: int | None = None) -> list[str]:
    ids = sorted(dict.fromkeys(_EID_RE.findall(text)))   # de-duped, stable order
    return ids[:limit] if limit else ids


def _mock_response(schema: type[BaseModel], _system: str, user: str, tag: str) -> BaseModel:
    """Deterministic, offline stand-in for every schema this graph asks for, built
    from the schema + the actual prompt text -- no network, no API key, used by
    every test and by `--provider mock` end-to-end runs."""
    name = schema.__name__
    if name == "Profile":
        eid = tag.split(":", 1)[1]
        return Profile(element_id=eid, roles=["factor"], analytic_use=f"mock analytic use for {eid}",
                       key_attributes=["mock attribute"], data_quality_notes=["mock note"],
                       questions=[f"Mock question A about {eid}?", f"Mock question B about {eid}?"])
    if name == "DBMappingBatch":
        ids = _mock_ids(user.split("ELEMENTS TO MAP:")[-1])
        return DBMappingBatch(mappings=[
            DBMapping(element_id=eid, status="mapped", tables_columns=["mock_table.mock_col"],
                      notes="mock mapping") for eid in ids])
    if name == "QuestionBatch":
        theme = tag.split(":", 1)[1]
        ids = _mock_ids(user, limit=3) or ["C1"]
        questions = [Question(text=f"Mock {theme} question {i} using {', '.join(ids)}?", elements=ids,
                              qtype="descriptive", unit_of_analysis="crash", why_dot_cares="mock")
                     for i in range(1, QUESTIONS_PER_THEME + 1)]
        return QuestionBatch(questions=questions)
    if name == "RepairBatch":
        items = re.findall(r"-\s*(\w+):\s*(.+?)\n\s*elements=(\[[^\]]*\])", user)
        repaired = [RepairedQuestion(question_id=qid, question=Question(
                        text=text, elements=ast.literal_eval(elems), qtype="descriptive",
                        unit_of_analysis="crash", why_dot_cares="mock repair"))
                    for qid, text, elems in items]
        return RepairBatch(repaired=repaired)
    if name == "VerdictBatch":
        ids = re.findall(r"-\s*(\w+)\s*\[", user)
        return VerdictBatch(verdicts=[Verdict(question_id=qid, status="pass", reason="mock pass")
                                       for qid in ids])
    if name == "MergedQuestion":
        m = re.search(r"-\s*(.+?)\s*\(elements=(\[[^\]]*\])\)", user)
        if not m:
            return MergedQuestion(text="mock merged question", elements=[], keep_reason="mock")
        return MergedQuestion(text=m.group(1), elements=ast.literal_eval(m.group(2)), keep_reason="mock merge")
    raise ValueError(f"mock provider: no generator for schema {name}")


def call_model(model_name: str, kind: str, schema: type[BaseModel], system: str, user: str,
                tag: str) -> tuple[BaseModel | None, str | None, dict, str | None]:
    """THE place every LLM call happens, across all providers. Returns
    (parsed, raw_content_if_unparsed, usage, parsing_error)."""
    temperature, max_tokens = TEMPERATURE[kind], MAX_TOKENS[kind]
    if PROVIDER == "mock":
        return _mock_response(schema, system, user, tag), None, {}, None
    if PROVIDER == "groq":
        return _invoke_groq(model_name, temperature, max_tokens, schema, system, user)
    if PROVIDER == "anthropic":
        return _invoke_anthropic(model_name, temperature, max_tokens, schema, system, user)
    if PROVIDER == "claude_cli":
        return _invoke_claude_cli(model_name, temperature, max_tokens, schema, system, user)
    raise ValueError(f"unknown LLM_PROVIDER: {PROVIDER!r}")


_CALL_COUNT = 0


def ask(which: Literal["A", "B"], schema: type[BaseModel], system: str, user: str, tag: str) -> BaseModel:
    """Cache check -> provider call (one in-call re-ask on bad output) -> cache write.
    Token usage and timing of every call is appended to out/usage.jsonl."""
    global _CALL_COUNT
    import hashlib

    from langchain_core.exceptions import OutputParserException

    model_name = MODEL_A if which == "A" else MODEL_B
    kind = role_of_tag(tag)

    # Same prompt asked before (e.g. a node retried after a 429, or a resumed run)? Reuse
    # the answer. Keying on provider+model too: switching providers must never reuse
    # another provider's cached answer.
    key = hashlib.sha1(f"{PROVIDER}|{model_name}|{schema.__name__}|{system}|{user}".encode()).hexdigest()[:16]
    cached = CALL_CACHE / f"{tag.replace(':', '_')}_{key}.json"
    if cached.exists():
        return schema.model_validate_json(cached.read_text())

    _CALL_COUNT += 1
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {tag} (call {_CALL_COUNT}, {which})")

    def _call(u: str):
        try:
            return call_model(model_name, kind, schema, system, u, tag)
        except QuotaExceeded:
            raise
        except OutputParserException as e:
            # include_raw=True is supposed to catch parse failures into
            # parsed/parsing_error instead of raising, but some paths raise directly
            # out of invoke() instead. OutputParserException reliably carries the
            # model's raw (malformed) JSON in .llm_output -- try the schema-echo
            # recovery on it before giving up.
            recovered = _recover_schema_echo(schema, getattr(e, "llm_output", None))
            if recovered is not None:
                return recovered, None, {}, None
            raise BadOutput(str(e)) from e
        except Exception as e:
            if _is_quota_error(e):
                raise QuotaExceeded(str(e)) from e
            raise   # genuine rate-limit/timeout/connection errors propagate as-is for is_rate_limit

    parsed, raw_content, usage, parsing_error = _call(user)
    if parsed is None:
        parsed = _recover_schema_echo(schema, raw_content) if raw_content else None
    if parsed is None:
        # one in-call re-ask with the error appended, then give up for good -- no more
        # minutes-long backoff on a deterministic failure that will just fail again.
        retry_user = (f"{user}\n\nYour previous answer could not be parsed: {parsing_error}\n"
                      f"Return ONLY corrected JSON matching the schema, no other text.")
        parsed, raw_content, usage, parsing_error = _call(retry_user)
        if parsed is None:
            parsed = _recover_schema_echo(schema, raw_content) if raw_content else None
        if parsed is None:
            raise BadOutput(f"{tag}: could not parse model output after one re-ask: {parsing_error}")

    elapsed = time.time() - t0
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with USAGE_LOG.open("a") as f:
        f.write(json.dumps({"t": t0, "model": which, "provider": PROVIDER, "tag": tag,
                            "elapsed_s": round(elapsed, 1),
                            "in": usage.get("input_tokens"), "out": usage.get("output_tokens")}) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] {tag} done in {elapsed:.1f}s "
          f"(in={usage.get('input_tokens')}, out={usage.get('output_tokens')})")

    CALL_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(parsed.model_dump_json())
    return parsed


def _recover_schema_echo(schema: type[BaseModel], content: str | None) -> BaseModel | None:
    """Some Groq models occasionally answer with the JSON SCHEMA definition itself
    (top-level keys like "properties"/"title"/"type": "object") instead of data that
    matches it -- seen in practice on the larger "Batch" schemas here (one list field,
    many nested objects, e.g. QuestionBatch). When that happens the actual list the
    model generated is usually still present, just misplaced at
    properties.<field>.items instead of top-level <field>. Recover it from there
    rather than burning a retry (and the next 30-240s of backoff) on a malformed
    response that a human can see contains the right data in the wrong shape.
    Returns None (caller then raises as before) if nothing recoverable is found."""
    import json as _json
    from typing import get_args, get_origin

    if not isinstance(content, str):
        return None
    try:
        raw_dict = _json.loads(content)
    except _json.JSONDecodeError:
        return None
    if not isinstance(raw_dict, dict) or "properties" not in raw_dict:
        return None
    props = raw_dict.get("properties", {})
    candidate = {}
    for field_name, field_props in props.items():
        if field_name not in schema.model_fields:
            continue
        if isinstance(field_props, list):
            # seen shape 1: properties.<field> IS the list directly
            items = field_props
        elif isinstance(field_props, dict) and isinstance(field_props.get("items"), list):
            # seen shape 2: properties.<field> = {"items": [...], "type": "array"}
            items = field_props["items"]
        else:
            continue
        # One malformed item (e.g. a stray enum value) shouldn't sink an otherwise-good
        # batch -- validate items individually against the list's element type and keep
        # only the ones that pass, rather than letting model_validate reject everything.
        annotation = schema.model_fields[field_name].annotation
        item_type = get_args(annotation)[0] if get_origin(annotation) is list else None
        if isinstance(item_type, type) and issubclass(item_type, BaseModel):
            valid_items = []
            for item in items:
                try:
                    item_type.model_validate(item)
                except Exception:
                    continue
                valid_items.append(item)
            items = valid_items
        candidate[field_name] = items
    if not candidate:
        return None
    try:
        return schema.model_validate(candidate)
    except Exception:
        return None


# =============================================================================
# 4. Parsing the PDF (code, no LLM)
# =============================================================================

HEAD = re.compile(r"^\s*(NM|C|V|D|P)(\d{1,2})\.\s+(\S.*?)\s*$")
SECTIONS = ["Element Definition:", "Attribute Values:", "Remarks:", "Highway Safety Rationale:",
            "Implementation Suggestions:", "Validation Rules:", "Alignment Considerations"]


def _split_sections(body: str) -> dict:
    pattern = "(" + "|".join(re.escape(s) for s in SECTIONS) + ")"
    parts = re.split(pattern, body)
    out, key = {}, None
    for p in parts:
        if p in SECTIONS:
            key = p.rstrip(":")
            out[key] = ""
        elif key:
            out[key] += p
    return {k: re.sub(r"[ \t]+", " ", v).strip() for k, v in out.items()}


def parse_pdf(pdf_path: str) -> dict[str, dict]:
    import pymupdf

    doc = pymupdf.open(pdf_path)
    lines: list[tuple[int, str]] = []
    for i, page in enumerate(doc):
        for ln in page.get_text().splitlines():
            if re.fullmatch(r"\s*\d{1,3}\s*", ln):  # page-number lines
                continue
            lines.append((i + 1, ln))

    # an element heading is followed within 3 lines by "Element Definition"
    starts = []
    for k, (pg, ln) in enumerate(lines):
        m = HEAD.match(ln)
        if m and "..." not in ln and any("Element Definition" in l for _, l in lines[k + 1:k + 4]):
            starts.append((k, m.group(1) + m.group(2), m.group(3), pg))
    if not starts:
        raise ValueError(f"No MMUCC element headings found in {pdf_path}; check the PDF layout.")
    end_matches = [k for k, (_, ln) in enumerate(lines)
                   if k > starts[-1][0] and ln.strip().startswith(("9.1 Narrative", "Chapter 9"))]
    end = end_matches[0] if end_matches else len(lines)

    elements = {}
    for n, (k, eid, name, pg) in enumerate(starts):
        if eid in elements:
            continue
        stop = starts[n + 1][0] if n + 1 < len(starts) else end
        body = "\n".join(l for _, l in lines[k + 1:stop])
        sec = _split_sections(body)
        attr_block = sec.get("Attribute Values", "")
        sel = re.match(r"(Select[^:]*:)", attr_block)
        attrs = [a.strip() for a in re.findall(r"•\s*([^\n•]+)", attr_block) if a.strip()]
        prefix = re.match(r"[A-Z]+", eid).group(0)
        elements[eid] = {
            "id": eid, "name": name, "level": LEVELS[prefix], "page": pg,
            "definition": sec.get("Element Definition", ""),
            "selection": sel.group(1) if sel else "",
            "attributes": attrs,
            "remarks": sec.get("Remarks", ""),
            "rationale": sec.get("Highway Safety Rationale", ""),
            "validation_rules": sec.get("Validation Rules", ""),
            # Implementation Suggestions + Alignment Considerations are dropped on purpose
        }
    return elements


def element_text(e: dict, remarks_chars: int = MAX_REMARKS_CHARS) -> str:
    """What the profiler sees for one element (trimmed to protect the token budget)."""
    remarks = e["remarks"]
    if len(remarks) > remarks_chars:
        remarks = remarks[:remarks_chars] + " …[truncated]"
    return (f"{e['id']}. {e['name']}  (level: {e['level']}, PDF page {e['page']})\n"
            f"Definition: {e['definition']}\n"
            f"{e['selection']} Attributes: {'; '.join(e['attributes'])}\n"
            f"Remarks: {remarks}\n"
            f"Highway Safety Rationale: {e['rationale']}\n"
            f"Validation rules: {e['validation_rules'][:600]}")


def element_brief(e: dict) -> str:
    """Short version used by the critic/composer/repair prompts (~150-250 tokens):
    full attribute list plus enough of the real definition that a code can't be
    mistaken for something it doesn't mean (e.g. D8 used as "curve", V3 as "lead
    vehicle") -- the profiler's one-line analytic_use summary alone isn't enough."""
    return (f"{e['id']} {e['name']} [{e['level']}] {e['selection']} "
            f"attrs: {'; '.join(e['attributes'][:25])}\n"
            f"  def: {e['definition'][:300]}")


# =============================================================================
# 4b. Live database schema (code, no LLM) -- what db_grounder matches against
# =============================================================================

_DB_SCHEMA_CACHE: dict[str, str] = {}


def get_db_schema_summary(db_path: str) -> str:
    """Compact 'table: col1, col2, ...' dump of the live database schema.
    Computed once per db_path per process (schema doesn't change mid-run) and
    reused by every db_grounder batch.

    Under `langgraph dev`, agent.py's SQLDatabase (used by sql_agent) is loaded
    in the SAME process and already holds an open SQLAlchemy/duckdb-engine
    connection to this same file -- with a duckdb-engine-specific config
    (e.g. a custom_user_agent string) attached. DuckDB refuses a second,
    differently-configured connection to a file already open in-process
    (ConnectionException: "different configuration than existing connections"),
    and no plain duckdb.connect() call can replicate that config exactly. So:
    if agent.py is already loaded and pointed at this same file, reuse its
    engine instead of opening a new connection at all. Only fall back to a
    fresh duckdb.connect() when nothing else has the file open (e.g. the CLI,
    which runs in its own process)."""
    if db_path not in _DB_SCHEMA_CACHE:
        rows = None
        # langgraph_api registers dynamically-loaded graph modules under a name derived
        # from their file path (e.g. "./src/agent.py" -> "__src__agent"), not "agent" --
        # so scan loaded modules for one with a SQLDatabase `db` pointed at this same file,
        # rather than guessing the name.
        existing_db = None
        for mod in list(sys.modules.values()):
            candidate = getattr(mod, "db", None)
            if candidate is not None and hasattr(candidate, "_engine"):
                try:
                    if Path(str(candidate._engine.url.database)).resolve() == Path(db_path).resolve():
                        existing_db = candidate
                        break
                except Exception:
                    continue
        if existing_db is not None:
            from sqlalchemy import text

            with existing_db._engine.connect() as conn:
                rows = conn.execute(text(
                    "SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
                )).fetchall()
        else:
            import duckdb

            con = duckdb.connect(db_path)
            try:
                rows = con.execute(
                    "SELECT table_name, column_name FROM information_schema.columns "
                    "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
                ).fetchall()
            finally:
                con.close()

        by_table: dict[str, list[str]] = {}
        for t, c in rows:
            by_table.setdefault(t, []).append(c)
        _DB_SCHEMA_CACHE[db_path] = "\n".join(
            f"{t}: {', '.join(cols)}" for t, cols in by_table.items()
        )
    return _DB_SCHEMA_CACHE[db_path]


# =============================================================================
# 5. Shared state
# =============================================================================

class State(TypedDict, total=False):
    pdf_path: str
    db_path: str
    limit_elements: int | None                        # keep only the first N kept elements (sorted by id)
    elements: dict                                   # id -> parsed record
    profiles: Annotated[list[dict], operator.add]    # appended by parallel profilers
    db_mappings: dict                                # element_id -> DBMapping dict
    candidates: list[dict]                           # questions waiting for the critic
    to_repair: list[dict]                            # {"question":..., "verdict":...}
    accepted: Annotated[list[dict], operator.add]    # pass + needs_data
    rejected: Annotated[list[dict], operator.add]
    repair_round: int
    bank: list[dict]


# =============================================================================
# 6. Nodes
# =============================================================================

# --- parse_mmucc ------------------------------------------------------------

def parse_mmucc(state: State) -> dict:
    elements = parse_pdf(state.get("pdf_path") or DEFAULT_PDF_PATH)
    kept = {k: v for k, v in elements.items() if k not in SKIP_ELEMENTS}
    limit = state.get("limit_elements")
    if limit:
        kept = {k: kept[k] for k in sorted(kept)[:limit]}
    print(f"[parse] {len(elements)} elements found, {len(kept)} kept for analysis")
    return {"elements": kept, "repair_round": 0}


# --- element_profiler (LLM call #1, model A, runs once per element) --------

PROFILER_SYSTEM = """You are a traffic safety data analyst who knows the Highway Safety Manual.
You are given ONE data element from the MMUCC 6th Edition crash data guideline.
Describe how a state DOT would use it in crash analysis.
Rules:
- Use only what the element record says. Copy attribute values exactly as written.
- roles: 'outcome' = something measured (e.g. injury severity), 'factor' = a possible cause or
  condition, 'filter' = a way to slice data (time, place, road type). An element can have several.
- questions: 2-3 concrete questions a DOT safety office would ask that this element helps answer.
- data_quality_notes: anything in the record that could bias an analysis (attribute hierarchies,
  'select one' limits, officer judgment, Unknown values)."""


def element_profiler(task: dict) -> dict:
    e = task["element"]
    # One LLM call. ask() returns the cached answer if this element was profiled on an earlier run.
    profile: Profile = ask("A", Profile, PROFILER_SYSTEM, element_text(e), tag=f"profile:{e['id']}")
    data = profile.model_dump() | {"element_id": e["id"], "name": e["name"], "level": e["level"]}
    data["key_attributes"] = data["key_attributes"][:6]
    print(f"[profile] {e['id']} done")
    return {"profiles": [data]}


def fan_out(state: State):
    from langgraph.types import Send
    return [Send("element_profiler", {"element": e}) for e in state["elements"].values()]


# --- db_grounder (LLM call #2, model A, batched -- matches elements to the live DB schema) ---

DB_GROUNDER_SYSTEM = """You match MMUCC crash-data elements to columns in a real, already-loaded
crash database. The database is a Tennessee TDOT-style schema -- it does NOT use MMUCC element
IDs or names as column names, so you must match on meaning (e.g. MMUCC "Weather Condition" might
be collision.WeatherCde, decoded through a lookup_codevalues table; MMUCC "Age" might be
persondetail.AgeNmb).

You are given the live database schema (table: column, column, ...) and a batch of MMUCC elements
with their analytic use. For each element decide:
- mapped: one or more real table.column pairs clearly store this element's data.
- partial: related data exists but is split across tables, coded more coarsely, or only partially
  captures the element.
- not_collected: nothing in this schema stores this element, even indirectly.

Use ONLY table and column names that literally appear in the schema given. Never invent a column.
Each element below is given as "element_id: <ID> | name: <name> | ...". Copy the <ID> exactly and
ONLY the ID (e.g. "P9", not "P9 EMS Response Agency") into the element_id field of your output.
Return exactly one verdict per element listed."""


def _valid_table_columns(schema: str) -> set[str]:
    """The 'table: col1, col2, ...' schema summary, as a set of 'table.column' strings
    -- used to drop any db_grounder output that invents a column not actually there."""
    valid = set()
    for line in schema.splitlines():
        if ":" not in line:
            continue
        table, cols = line.split(":", 1)
        table = table.strip()
        valid |= {f"{table}.{c.strip()}" for c in cols.split(",") if c.strip()}
    return valid


def db_grounder(state: State) -> dict:
    by_id = {p["element_id"]: p for p in state["profiles"]}
    elements = state["elements"]
    schema = get_db_schema_summary(state.get("db_path") or DEFAULT_DB_PATH)
    valid_cols = _valid_table_columns(schema)
    ids = sorted(elements.keys())
    mappings: dict[str, dict] = {}

    for i in range(0, len(ids), DB_BATCH):
        chunk = ids[i:i + DB_BATCH]
        listing = "\n".join(
            f"- element_id: {eid} | name: {elements[eid]['name']} | level: {elements[eid]['level']} | "
            f"use: {by_id.get(eid, {}).get('analytic_use') or elements[eid]['definition'][:200]}"
            for eid in chunk
        )
        out: DBMappingBatch = ask(
            "A", DBMappingBatch, DB_GROUNDER_SYSTEM,
            f"LIVE DATABASE SCHEMA:\n{schema}\n\nELEMENTS TO MAP:\n{listing}",
            tag=f"dbmap:{i}",
        )
        for m in out.mappings:
            d = m.model_dump()
            kept = [c for c in d["tables_columns"] if c in valid_cols]
            dropped = [c for c in d["tables_columns"] if c not in valid_cols]
            if dropped:
                d["notes"] = (d["notes"] + f" [dropped invented column(s) not in schema: "
                             f"{', '.join(sorted(dropped))}]").strip()
            d["tables_columns"] = kept
            if not kept and d["status"] == "mapped":
                d["status"] = "partial"
            elif not kept and d["status"] == "partial":
                d["status"] = "not_collected"
            mappings[m.element_id] = d

    for eid in ids:  # model skipped one in its batch response -> don't silently treat as mapped
        mappings.setdefault(eid, {
            "element_id": eid, "status": "not_collected",
            "tables_columns": [], "notes": "no verdict returned by db_grounder",
        })

    counts = {s: sum(1 for m in mappings.values() if m["status"] == s)
              for s in ("mapped", "partial", "not_collected")}
    print(f"[db_grounder] mapped={counts['mapped']} partial={counts['partial']} "
          f"not_collected={counts['not_collected']}")
    return {"db_mappings": mappings}


# --- question_composer (LLM call #3, model B, 6 batches or repairs) --------

THEMES = {
    "crash_context": "when, where and how crashes happen (crash level)",
    "roadway": "roadway design, speed limits and traffic control",
    "vehicle": "vehicle type, commercial vehicles and crash dynamics",
    "driver": "driver behavior: speeding, distraction, impairment, avoidance",
    "occupant": "occupant injury, restraints, helmets, ejection, EMS",
    "non_motorist": "pedestrians, cyclists and other vulnerable road users",
}
ANCHORS = {"C1", "C2", "C5", "C11", "P7"}  # date, time, county, light, injury: added to every batch


def theme_of(eid: str) -> str:
    prefix, num = re.match(r"([A-Z]+)(\d+)", eid).groups()
    num = int(num)
    if prefix == "C":
        return "crash_context"
    if prefix == "V":
        return "roadway" if 24 <= num <= 32 else "vehicle"
    return {"D": "driver", "P": "occupant", "NM": "non_motorist"}[prefix]


def compact_profile(p: dict, elements: dict, db_mappings: dict | None = None) -> str:
    base = (f"{p['element_id']} {p['name']} [{p['level']}] roles={','.join(p['roles'])} "
            f"| {p['analytic_use']} | key: {'; '.join(p['key_attributes'])}")
    e = elements.get(p["element_id"])
    if e:
        # the profiler's one-line analytic_use + 6 key_attributes isn't enough context
        # for the composer to use a code correctly -- give it the real definition too.
        base += f"\n  def: {e['definition'][:300]}\n  attrs: {'; '.join(e['attributes'][:25])}"
    m = (db_mappings or {}).get(p["element_id"])
    if m:
        if m["status"] == "not_collected":
            base += " | DB: not in this dataset"
        else:
            base += f" | DB({m['status']}): {', '.join(m['tables_columns']) or 'see notes'}"
    return base


COMPOSER_SYSTEM = """You write analysis questions that a state DOT safety office would ask of its crash data.
Each question must be answerable with the MMUCC elements listed (plus, if truly needed, outside
exposure data such as traffic volume or VMT — say so in the question).
Good questions combine an OUTCOME with a FACTOR and a SLICE, where every condition maps to one of
the element IDs given, e.g.
"Among crashes with a person P7 = (K) Fatal Injury or (A) Suspected Serious Injury on V28 = Curve
Left or Curve Right, what share had C11 = Dark – Not Lighted, by C5 county?"
Rules:
- Use only the element IDs given. Copy attribute values exactly.
- Each element is tagged with its status in the live database (DB: ...). Prefer elements tagged
  mapped or partial. An element tagged "not in this dataset" can still anchor a question, but say
  in the question that it needs data beyond this database.
- Spread across question types: descriptive, comparative, trend, spatial, before_after, rate_based.
- No duplicates, no vague questions ("analyze crashes"). Each question must support a decision."""

REPAIR_SYSTEM = """You fix analysis questions that a reviewer flagged.
For each question, apply the reviewer's reason and fix hint, keep the original intent,
and return it with the same question_id. Use only element IDs and attribute values shown."""


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def question_composer(state: State) -> dict:
    db_mappings = state.get("db_mappings", {})

    # ----- repair mode: only rewrite what the critic sent back -----
    if state.get("to_repair"):
        items = state["to_repair"]
        repaired = []
        for i in range(0, len(items), CRITIC_BATCH):
            chunk = items[i:i + CRITIC_BATCH]
            ids = sorted({eid for it in chunk for eid in it["question"]["elements"]})
            briefs = "\n".join(element_brief(state["elements"][x]) for x in ids if x in state["elements"])
            listing = "\n".join(
                f"- {it['question']['id']}: {it['question']['text']}\n  elements={it['question']['elements']}"
                f"\n  reason: {it['verdict']['reason']}\n  fix hint: {it['verdict'].get('fix_hint', '')}"
                for it in chunk)
            out: RepairBatch = ask("B", RepairBatch, REPAIR_SYSTEM,
                                   f"ELEMENTS:\n{briefs}\n\nQUESTIONS TO FIX:\n{listing}",
                                   tag=f"repair:r{state['repair_round']}:{i}")
            for r in out.repaired:
                repaired.append(r.question.model_dump() | {"id": r.question_id, "repaired": True})
        print(f"[compose] repaired {len(repaired)} questions (round {state['repair_round'] + 1})")
        return {"candidates": repaired, "to_repair": [], "repair_round": state["repair_round"] + 1}

    # ----- first pass: one call per theme -----
    by_id = {p["element_id"]: p for p in state["profiles"]}
    anchors = [by_id[a] for a in sorted(ANCHORS) if a in by_id]
    outcomes = sorted((p for p in state["profiles"] if "outcome" in p["roles"]),
                       key=lambda p: p["element_id"])[:6]
    candidates, n, seen = [], 0, set()
    for theme, desc in THEMES.items():
        group = [p for p in state["profiles"] if theme_of(p["element_id"]) == theme]
        pool = sorted({p["element_id"]: p for p in group + anchors + outcomes}.values(),
                      key=lambda p: p["element_id"])
        user = (f"THEME: {desc}\n\nELEMENTS YOU MAY USE:\n" +
                "\n".join(compact_profile(p, state["elements"], db_mappings) for p in pool) +
                f"\n\nWrite {QUESTIONS_PER_THEME} questions focused on this theme.")
        batch: QuestionBatch = ask("B", QuestionBatch, COMPOSER_SYSTEM, user, tag=f"compose:{theme}")

        # A repetition loop can return far more than asked (seen in practice: 107
        # returned for 61 unique). Dedupe within the batch first, THEN cap, so the cap
        # doesn't truncate before the duplicates are gone; then dedupe again across themes.
        local_seen, deduped = set(), []
        for q in batch.questions:
            norm = _normalize_for_dedup(q.text)
            if norm in local_seen:
                continue
            local_seen.add(norm)
            deduped.append(q)
        kept = 0
        for q in deduped[:QUESTIONS_PER_THEME]:
            norm = _normalize_for_dedup(q.text)
            if norm in seen:
                continue
            seen.add(norm)
            n += 1
            kept += 1
            candidates.append(q.model_dump() | {"id": f"q{n:03d}", "theme": theme})
        print(f"[compose] {theme}: {len(batch.questions)} returned, {kept} kept after cap+dedupe")
    return {"candidates": candidates}


# --- grounding_critic (code checks, then LLM call #4 on model B) -----------

EXPOSURE_WORDS = {
    r"\bvmt\b|vehicle miles": "VMT (Roadway data system, Ch. 10.3)",
    r"\baadt\b|traffic volume|\bvolume\b": "traffic volume / AADT (Roadway data system, Ch. 10.3)",
    r"per capita|population": "population (census)",
    r"registered vehicles|registration": "vehicle registrations (Vehicle data system, Ch. 10.1)",
    r"licensed drivers": "licensed drivers (Driver data system, Ch. 10.2)",
    r"pedestrian (counts|volume|exposure)": "pedestrian counts (not in state systems; local counts)",
    r"hospital|diagnos|medical outcome": "injury surveillance data (Ch. 10.5)",
    r"conviction|adjudicat": "citation/adjudication data (Ch. 10.4)",
}
HIERARCHY = re.compile(r"hierarch|precedence|higher on the list|select one", re.I)

# dashes/quotes the PDF and the model don't always agree on, normalized to one form
# before comparing attribute values -- fixes false positives like "In Painted Cycle
# Lane" (en dash vs hyphen) or "Working Motor Vehicle" (curly vs straight quote).
_DASH_QUOTE = str.maketrans({
    "–": "-", "—": "-", "‑": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def _normalize_value(v: str) -> str:
    v = v.translate(_DASH_QUOTE).lower().strip()
    v = re.sub(r"\s*\([^)]*\)\s*$", "", v)   # strip a trailing parenthetical, e.g. "(e.g., guardrail, ...)"
    return re.sub(r"\s+", " ", v).strip()


# "V28 = Curve Left" / "P7 ≠ (K) Fatal Injury" etc, scanned out of the question TEXT
# itself -- attribute_refs alone can validate while the text still says something else.
_CODE_VALUE_RE = re.compile(r"\b([A-Z]{1,2}\d{1,2})\s*(=|≠)\s*([^,.;]+?)(?=,|\.|;|$)")


def _check_code_value_mentions(text: str, elements: dict) -> list[str]:
    problems = []
    for code, _op, value_phrase in _CODE_VALUE_RE.findall(text):
        if code not in elements:
            problems.append(f"{code} referenced in question text but not in elements")
            continue
        norm_to_orig = {_normalize_value(a): a for a in elements[code]["attributes"]}
        for part in re.split(r"\s+or\s+|\s+and\s+", value_phrase, flags=re.I):
            part = re.sub(r"^\(?[A-Za-z0-9]{1,2}\)?\s*", "", part.strip())  # drop a leading "(K)" selection code
            if not part:
                continue
            nv = _normalize_value(part)
            if nv in norm_to_orig or any(nv in k or k in nv for k in norm_to_orig):
                continue
            close = difflib.get_close_matches(nv, list(norm_to_orig.keys()), n=1, cutoff=0.8)
            suggestion = norm_to_orig[close[0]] if close else None
            problems.append(f"{code} = '{part}' in question text is not an attribute of {code}"
                            + (f"; closest is '{suggestion}'" if suggestion else ""))
    return problems


_P7_FILTER_RE = re.compile(r"P7\s*(?:=|≠)\s*\(?([A-Z])\)?", re.I)
_VEHICLE_ROLE_WORDS = re.compile(r"\blead vehicle\b|\bstruck vehicle\b", re.I)


def code_checks(q: dict, elements: dict, db_mappings: dict | None = None) -> dict:
    """validate_refs + check_join_path + get_edit_rules + external_data + db grounding, all in Python."""
    problems, notes = [], []
    eids = q["elements"]
    for eid in eids:
        if eid not in elements:
            problems.append(f"element {eid} does not exist (or was excluded)")
    for ref in q.get("attribute_refs", []):
        e = elements.get(ref["element_id"])
        if not e:
            continue
        norm_to_orig = {_normalize_value(a): a for a in e["attributes"]}
        for v in ref["values"]:
            nv = _normalize_value(v)
            if nv in norm_to_orig:
                continue
            close = difflib.get_close_matches(nv, list(norm_to_orig.keys()), n=1, cutoff=0.8)
            suggestion = norm_to_orig[close[0]] if close else None
            problems.append(f"'{v}' is not an attribute of {e['id']}"
                            + (f"; closest is '{suggestion}'" if suggestion else ""))
    problems += _check_code_value_mentions(q["text"], elements)

    # join path: person-level outcome analysed per crash needs an aggregation rule
    levels = {elements[x]["level"] for x in eids if x in elements}
    if q["unit_of_analysis"] == "crash" and levels & {"Person", "Non-Motorist"}:
        notes.append("person-level data at crash level: define the rule (e.g. most severe injury in the crash)")
    if "Non-Motorist" in levels and "Vehicle" in levels:
        notes.append("link non-motorist to the striking vehicle through NM1")
    for eid in eids:
        e = elements.get(eid)
        if e and HIERARCHY.search(e["remarks"] + e["selection"]):
            notes.append(f"{eid} uses a single-select/hierarchy rule; check whether it biases this comparison")

    # cheap pre-critic flags: cases that look plausible on paper but don't actually hold together
    if "V42" in eids and any(e.startswith("NM") for e in eids):
        notes.append("V42 (underride/override) paired with a non-motorist element NM* -- confirm these can co-occur")
    filtered_p7 = {m.upper() for m in _P7_FILTER_RE.findall(q["text"])}
    if filtered_p7 and "K" not in filtered_p7 and re.search(r"fatal(ity)?\s+(share|rate|proportion)",
                                                              q["text"], re.I):
        notes.append("P7 is filtered to a non-fatal severity but the question also asks for a fatality share")
    if _VEHICLE_ROLE_WORDS.search(q["text"]) and ({"V3", "V42"} & set(eids)):
        notes.append("'lead vehicle'/'struck vehicle' wording used with V3/V42 -- confirm the element's "
                     "definition actually describes vehicle role, not just type/damage")

    text = q["text"].lower()
    needs = [src for pat, src in EXPOSURE_WORDS.items() if re.search(pat, text)]

    # DB grounding: an element the live database simply doesn't have is just as "needs outside
    # data" as VMT or population would be -- the question isn't wrong, it just can't run as-is.
    if db_mappings:
        for eid in eids:
            m = db_mappings.get(eid)
            if m and m["status"] == "not_collected":
                name = elements.get(eid, {}).get("name", eid)
                needs.append(f"{eid} ({name}) is not present in crash_reports_2023_2026")

    return {"problems": problems, "notes": notes, "needs_data": needs}


CRITIC_SYSTEM = """You review analysis questions written for MMUCC crash data before a DOT uses them.
For each question decide:
- pass: answerable with the listed elements, clear, and decision-relevant.
- needs_data: valid, but needs data outside the crash file (say which).
- repairable: a real problem that a rewrite can fix (wrong element, biased comparison from a
  hierarchy/single-select rule, wrong unit of analysis, vague wording). Give a specific fix_hint.
- reject: not answerable or not useful even after a rewrite.
Reject or repair, in particular, when:
- any code is used for a meaning its definition does not support (check the element's def, not
  just its name -- e.g. a curve-related question must cite a roadway-alignment element, not a
  driver-vision element that happens to mention curves in passing).
- the question combines elements that cannot co-occur (e.g. a non-motorist with a vehicle
  underride/override element; a question that both filters P7 to one severity and separately
  measures an outcome for a different severity).
- a question's filter and its outcome refer to different people or vehicles (e.g. "struck
  vehicle" vs "lead vehicle") without saying how the two are linked.
Use the automated check notes provided; they come from the guideline itself and from matching
elements against the live database schema."""


def grounding_critic(state: State) -> dict:
    elements = state["elements"]
    db_mappings = state.get("db_mappings", {})
    accepted, rejected, to_repair, for_llm = [], [], [], []

    for q in state["candidates"]:
        chk = code_checks(q, elements, db_mappings)
        q = q | {"checks": chk}
        missing = [p for p in chk["problems"] if "does not exist" in p]
        if missing:                                      # hard failure: no LLM needed
            v = {"question_id": q["id"], "status": "repairable", "reason": "; ".join(missing),
                 "fix_hint": "use only element IDs from the provided list"}
            to_repair.append({"question": q, "verdict": v})
        elif chk["problems"]:                            # wrong attribute names: fixable by code hint
            v = {"question_id": q["id"], "status": "repairable", "reason": "; ".join(chk["problems"]),
                 "fix_hint": "use the closest valid attribute values"}
            to_repair.append({"question": q, "verdict": v})
        else:
            for_llm.append(q)

    for i in range(0, len(for_llm), CRITIC_BATCH):
        chunk = for_llm[i:i + CRITIC_BATCH]
        ids = sorted({eid for q in chunk for eid in q["elements"]})
        briefs = "\n".join(element_brief(elements[x]) for x in ids)
        listing = "\n".join(
            f"- {q['id']} [{q['qtype']}, unit={q['unit_of_analysis']}]: {q['text']}\n"
            f"  elements={q['elements']}\n  check notes: {q['checks']['notes'] or 'none'}"
            f"\n  outside data detected: {q['checks']['needs_data'] or 'none'}"
            for q in chunk)
        out: VerdictBatch = ask("B", VerdictBatch, CRITIC_SYSTEM,
                                f"ELEMENTS:\n{briefs}\n\nQUESTIONS:\n{listing}", tag=f"critic:{i}")
        verdicts = {v.question_id: v.model_dump() for v in out.verdicts}
        for q in chunk:
            v = verdicts.get(q["id"]) or {"question_id": q["id"], "status": "repairable",
                                          "reason": "no verdict returned", "fix_hint": ""}
            if v["status"] == "pass" and q["checks"]["needs_data"]:
                v["status"] = "needs_data"
            item = q | {"verdict": v}
            if v["status"] in ("pass", "needs_data"):
                accepted.append(item)
            elif v["status"] == "reject":
                rejected.append(item)
            else:
                to_repair.append({"question": q, "verdict": v})

    if state.get("repair_round", 0) >= MAX_REPAIR_ROUNDS:   # loop limit reached
        rejected += [it["question"] | {"verdict": it["verdict"] | {"reason": "still failing after repairs: "
                     + it["verdict"]["reason"]}} for it in to_repair]
        to_repair = []

    print(f"[critic] accepted {len(accepted)}, repair {len(to_repair)}, rejected {len(rejected)}")
    return {"accepted": accepted, "rejected": rejected, "to_repair": to_repair, "candidates": []}


def route(state: State) -> Literal["question_composer", "organizer"]:
    return "question_composer" if state.get("to_repair") else "organizer"


# --- organizer (local embeddings, LLM call #5 on model A for duplicates) ---

def embed_texts(texts: list[str]):
    """Local embeddings: no Groq quota used. pip install sentence-transformers"""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, normalize_embeddings=True)


HSM_BY_TYPE = {
    "descriptive": "Descriptive / diagnostic crash analysis (HSM Part B, Ch. 5)",
    "comparative": "Network screening (HSM Part B, Ch. 4)",
    "spatial": "Network screening, spatial (HSM Part B, Ch. 4)",
    "trend": "Trend / systemic safety analysis",
    "before_after": "Before–after evaluation with Empirical Bayes (HSM Part B, Ch. 9)",
    "rate_based": "Crash rate by exposure (VMT, registrations)",
}


def safe_system_tags(elements: list[str]) -> list[str]:
    tags = set()
    for eid in elements:
        prefix, num = re.match(r"([A-Z]+)(\d+)", eid).groups()
        num = int(num)
        if eid in {"D5", "V24"}:
            tags.add("Safe Speeds")
        if eid in {"P8", "P9", "P10", "C3", "C4"}:
            tags.add("Post-Crash Care")
        if (prefix == "V" and 24 <= num <= 32) or eid in {"C8", "C12", "C13", "C15"}:
            tags.add("Safe Roads")
        if (prefix == "V" and (10 <= num <= 23 or num in (42, 43))) or eid == "P16":
            tags.add("Safe Vehicles")
        if prefix in ("D", "NM") or eid in {"P14", "P15", "P18", "P19", "P20"}:
            tags.add("Safe Road Users")
    return sorted(tags) or ["Unassigned"]


MERGE_SYSTEM = """These analysis questions are near-duplicates. Write ONE question that keeps the most
specific and decision-relevant version. Use only the element IDs that appear in the inputs."""


def organizer(state: State) -> dict:
    from sklearn.cluster import AgglomerativeClustering

    qs = state["accepted"]
    if not qs:
        return {"bank": []}
    if len(qs) > 1:
        vecs = embed_texts([q["text"] for q in qs])
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.25,
                                         metric="cosine", linkage="average").fit_predict(vecs)
    else:
        labels = [0]

    clusters: dict[int, list[dict]] = {}
    for q, lab in zip(qs, labels):
        clusters.setdefault(int(lab), []).append(q)

    db_mappings = state.get("db_mappings", {})
    bank = []
    for members in clusters.values():
        base = members[0]
        text, elements = base["text"], base["elements"]
        if len(members) > 1:                                 # only duplicates cost a call
            listing = "\n".join(f"- {m['text']} (elements={m['elements']})" for m in members)
            merged: MergedQuestion = ask("A", MergedQuestion, MERGE_SYSTEM, listing,
                                         tag=f"merge:{base['id']}")
            # the merge is a fresh LLM answer that never went through grounding_critic --
            # run the same code checks on it, and fall back to the best original member
            # (base) rather than ship an unchecked merge.
            merged_problems = code_checks(
                {"elements": merged.elements, "text": merged.text,
                 "unit_of_analysis": base["unit_of_analysis"], "attribute_refs": []},
                state["elements"], db_mappings)["problems"]
            if merged_problems:
                print(f"[organize] merge for {base['id']} failed code_checks "
                      f"({'; '.join(merged_problems)}); keeping original")
            else:
                text, elements = merged.text, merged.elements
        ids = [m["id"] for m in members]
        needs = sorted({n for m in members for n in m["checks"]["needs_data"]})
        db_cols = sorted({c for e in elements for c in db_mappings.get(e, {}).get("tables_columns", [])})
        bank.append({
            "id": base["id"],
            "question": text,
            "elements": ", ".join(elements),
            "db_columns": ", ".join(db_cols) if db_cols else "none mapped",
            "qtype": base["qtype"],
            "unit_of_analysis": base["unit_of_analysis"],
            "hsm_method": HSM_BY_TYPE[base["qtype"]],
            "safe_system": ", ".join(safe_system_tags(elements)),
            "feasibility": "crash file only" if not needs else "needs: " + "; ".join(needs),
            "caveats": " | ".join(base["checks"]["notes"] + [base["verdict"].get("reason", "")]),
            "source_pages": ", ".join(str(state["elements"][e]["page"])
                                      for e in elements if e in state["elements"]),
            "merged_from": ", ".join(ids) if len(ids) > 1 else "",
            "why_dot_cares": base["why_dot_cares"],
        })
    print(f"[organize] {len(qs)} accepted -> {len(bank)} after merging duplicates")
    return {"bank": bank}


# --- human_review (pause) and export_bank (code) ----------------------------

def human_review(state: State) -> dict:
    from langgraph.types import interrupt
    edited = interrupt({"bank": state["bank"]})   # graph stops here until you resume
    return {"bank": edited}


def export_bank(state: State) -> dict:
    import pandas as pd
    OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(state["bank"]).to_excel(OUT_DIR / "mmucc_question_bank.xlsx", index=False)
    (OUT_DIR / "mmucc_question_bank.json").write_text(json.dumps(state["bank"], indent=1))
    (OUT_DIR / "rejected_log.json").write_text(json.dumps(state.get("rejected", []), indent=1))
    print(f"[export] {len(state['bank'])} questions written to {OUT_DIR}/")
    return {}


# =============================================================================
# 7. The graph
# =============================================================================
# is_rate_limit is defined in section 3, next to the provider call helpers it classifies.


def build_graph(checkpointer=None):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import RetryPolicy

    # The only retry layer: every client already has max_retries=0 (section 3).
    wait_out_429 = RetryPolicy(max_attempts=4, initial_interval=20, max_interval=180,
                               retry_on=is_rate_limit)
    g = StateGraph(State)
    g.add_node("parse_mmucc", parse_mmucc)
    g.add_node("element_profiler", element_profiler, retry_policy=wait_out_429)
    g.add_node("db_grounder", db_grounder, retry_policy=wait_out_429)
    g.add_node("question_composer", question_composer, retry_policy=wait_out_429)
    g.add_node("grounding_critic", grounding_critic, retry_policy=wait_out_429)
    g.add_node("organizer", organizer, retry_policy=wait_out_429)
    g.add_node("human_review", human_review)
    g.add_node("export_bank", export_bank)

    g.add_edge(START, "parse_mmucc")
    g.add_conditional_edges("parse_mmucc", fan_out, ["element_profiler"])
    g.add_edge("element_profiler", "db_grounder")
    g.add_edge("db_grounder", "question_composer")
    g.add_edge("question_composer", "grounding_critic")
    g.add_conditional_edges("grounding_critic", route, ["question_composer", "organizer"])
    g.add_edge("organizer", "human_review")
    g.add_edge("human_review", "export_bank")
    g.add_edge("export_bank", END)
    return g.compile(checkpointer=checkpointer)


def graph(config: dict | None = None):
    """Graph factory for `langgraph dev` / Studio.

    Compiled WITHOUT an explicit checkpointer: the dev server (and the platform,
    if this is ever deployed) manages thread persistence itself. The CLI's
    build_graph(checkpointer=...) in main() is the one that brings its own
    SqliteSaver for `run`/`resume`/`review` across process restarts; the two
    don't conflict since they're never used in the same process.

    pdf_path/db_path default to the bundled MMUCC PDF and the live crash DB
    (see DEFAULT_PDF_PATH/DEFAULT_DB_PATH) if you submit an empty input in
    Studio -- you don't have to supply them to try it out.
    """
    return build_graph()


def _after_run(result: dict):
    if "__interrupt__" in result:
        bank = result["__interrupt__"][0].value["bank"]
        OUT_DIR.mkdir(exist_ok=True)
        draft = OUT_DIR / "review_bank.json"
        draft.write_text(json.dumps(bank, indent=1))
        print(f"\nPaused for review: edit or delete questions in {draft}, then run:\n"
              f"  python mmucc_graph.py review --file {draft}")


LAST_THREAD_FILE = OUT_DIR / "last_thread.txt"


def _new_thread_id() -> str:
    return "mmucc-" + time.strftime("%Y%m%d-%H%M%S")


def _resolve_thread_id(explicit: str | None) -> str:
    if explicit:
        return explicit
    if LAST_THREAD_FILE.exists():
        return LAST_THREAD_FILE.read_text().strip()
    raise SystemExit(f"no prior run found ({LAST_THREAD_FILE} missing) -- run `run` first, or pass --thread")


def main():
    global PROVIDER
    import shutil

    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "resume", "review"])
    ap.add_argument("--pdf", default=DEFAULT_PDF_PATH)
    ap.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to the live crash_reports .duckdb file")
    ap.add_argument("--file")
    ap.add_argument("--provider", choices=["mock", "groq", "anthropic", "claude_cli"],
                     default=os.getenv("LLM_PROVIDER", "groq"))
    ap.add_argument("--limit-elements", type=int, default=None,
                     help="Only profile the first N kept elements, sorted by id (fast test runs).")
    ap.add_argument("--fresh", action="store_true", help="Delete cache/calls/ before running.")
    ap.add_argument("--thread", help="Explicit thread id for resume/review (default: the last run's).")
    args = ap.parse_args()

    PROVIDER = args.provider
    if args.fresh and CALL_CACHE.exists():
        shutil.rmtree(CALL_CACHE)

    OUT_DIR.mkdir(exist_ok=True)
    # Every `run` gets its own thread: THREAD_ID used to be one constant shared by every
    # run, so a second `run` silently appended onto the first one's operator.add-reduced
    # profiles/accepted/rejected instead of starting a clean bank.
    thread_id = _new_thread_id() if args.cmd == "run" else _resolve_thread_id(args.thread)
    cfg = {"configurable": {"thread_id": thread_id}, "max_concurrency": 2}
    print(f"[thread] {thread_id} (provider={PROVIDER})")

    try:
        with SqliteSaver.from_conn_string(CHECKPOINT_DB) as cp:
            app = build_graph(cp)
            if args.cmd == "run":
                LAST_THREAD_FILE.write_text(thread_id)
                result = app.invoke({"pdf_path": args.pdf, "db_path": args.db,
                                     "limit_elements": args.limit_elements}, cfg)
            elif args.cmd == "resume":            # continue after a quota stop or crash
                result = app.invoke(None, cfg)
            else:                                 # finish after your review
                result = app.invoke(Command(resume=json.loads(Path(args.file).read_text())), cfg)
            _after_run(result)
    except QuotaExceeded as e:
        print(f"\nStopped cleanly: provider quota hit ({e}).\nResume later with:\n"
              f"  python {Path(__file__).name} resume --thread {thread_id}")


if __name__ == "__main__":
    main()
