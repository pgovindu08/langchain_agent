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
  python mmucc_graph.py resume                      # after a quota stop
  python mmucc_graph.py review --file review_bank.json   # after you edit the draft
"""

from __future__ import annotations

import argparse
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
THREAD_ID = os.getenv("THREAD_ID", "mmucc-v1")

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

_CLIENTS: dict = {}


def llm(which: Literal["A", "B"]):
    """Throttled ChatGroq client. One client (and one rate limiter) per model."""
    if which not in _CLIENTS:
        from langchain_core.rate_limiters import InMemoryRateLimiter
        from langchain_groq import ChatGroq

        # A: profiler (~1.7K-token calls) + db_grounder (~3K-token calls, schema + batch) + organizer.
        #    20 s keeps the heavier db_grounder calls under ~8K tokens/min too.
        # B: ~4-5K-token calls -> 1 every 40 s
        every = 20 if which == "A" else 40
        _CLIENTS[which] = ChatGroq(
            model=MODEL_A if which == "A" else MODEL_B,
            temperature=0,
            max_retries=3,
            reasoning_effort="low",   # gpt-oss reasoning tokens count toward your quota
            rate_limiter=InMemoryRateLimiter(
                requests_per_second=1 / every, check_every_n_seconds=0.5, max_bucket_size=1),
        )
    return _CLIENTS[which]


def ask(which: Literal["A", "B"], schema: type[BaseModel], system: str, user: str, tag: str) -> BaseModel:
    """
    THE place every LLM call happens.
    prompt | ChatGroq.with_structured_output(schema) -> a validated Pydantic object.
    Token usage of every call is appended to out/usage.jsonl.
    """
    import hashlib
    from langchain_core.exceptions import OutputParserException
    from langchain_core.prompts import ChatPromptTemplate

    # Same prompt asked before (e.g. a node retried after a 429, or a resumed run)? Reuse the answer.
    key = hashlib.sha1(f"{which}|{schema.__name__}|{system}|{user}".encode()).hexdigest()[:16]
    cached = CALL_CACHE / f"{tag.replace(':', '_')}_{key}.json"
    if cached.exists():
        return schema.model_validate_json(cached.read_text())

    prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{user}")])
    # method="json_schema" (not the "function_calling" default): Groq's gpt-oss models sometimes
    # answer in plain content instead of the forced tool call that "function_calling" requires,
    # which Groq then rejects with a 400 ("Tool choice is required, but model did not call a
    # tool") that the graph's rate-limit retry policy does not catch. json_schema sidesteps the
    # forced-tool-call path entirely.
    chain = prompt | llm(which).with_structured_output(schema, method="json_schema", include_raw=True)

    try:
        result = chain.invoke({"system": system, "user": user})
    except OutputParserException as e:
        # include_raw=True is supposed to catch parse failures into
        # result["parsed"]/result["parsing_error"] instead of raising, but some paths
        # (seen here) raise directly out of invoke() instead. OutputParserException
        # reliably carries the model's raw (malformed) JSON in .llm_output, so try the
        # same schema-echo recovery on it before giving up. It's a ValueError subclass,
        # so if recovery fails too, re-raising still lets RetryPolicy retry as before.
        parsed = _recover_schema_echo(schema, e.llm_output)
        if parsed is None:
            raise
        CALL_CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(parsed.model_dump_json())
        return parsed

    usage = getattr(result["raw"], "usage_metadata", None) or {}
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with USAGE_LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "model": which, "tag": tag,
                            "in": usage.get("input_tokens"), "out": usage.get("output_tokens")}) + "\n")

    parsed = result["parsed"]
    if parsed is None:
        parsed = _recover_schema_echo(schema, getattr(result["raw"], "content", None))
    if parsed is None:  # bad JSON, unrecoverable -> raise so RetryPolicy tries again
        raise ValueError(f"{tag}: could not parse model output: {result['parsing_error']}")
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
    """Short version used by the critic (~100-150 tokens)."""
    return (f"{e['id']} {e['name']} [{e['level']}] {e['selection']} "
            f"attrs: {'; '.join(e['attributes'][:25])}")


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


def db_grounder(state: State) -> dict:
    by_id = {p["element_id"]: p for p in state["profiles"]}
    elements = state["elements"]
    schema = get_db_schema_summary(state.get("db_path") or DEFAULT_DB_PATH)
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
            mappings[m.element_id] = m.model_dump()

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


def compact_profile(p: dict, db_mappings: dict | None = None) -> str:
    base = (f"{p['element_id']} {p['name']} [{p['level']}] roles={','.join(p['roles'])} "
            f"| {p['analytic_use']} | key: {'; '.join(p['key_attributes'])}")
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
Good questions combine an OUTCOME with a FACTOR and a SLICE, e.g.
"Among fatal and serious-injury crashes at night on unlit roads, what share were run-off-road on curves, by county?"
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


def question_composer(state: State) -> dict:
    db_mappings = state.get("db_mappings", {})

    # ----- repair mode: only rewrite what the critic sent back -----
    if state.get("to_repair"):
        items = state["to_repair"]
        repaired = []
        for i in range(0, len(items), CRITIC_BATCH):
            chunk = items[i:i + CRITIC_BATCH]
            ids = {eid for it in chunk for eid in it["question"]["elements"]}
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
    anchors = [by_id[a] for a in ANCHORS if a in by_id]
    candidates, n = [], 0
    for theme, desc in THEMES.items():
        group = [p for p in state["profiles"] if theme_of(p["element_id"]) == theme]
        outcomes = [p for p in state["profiles"] if "outcome" in p["roles"]][:6]
        pool = {p["element_id"]: p for p in group + anchors + outcomes}.values()
        user = (f"THEME: {desc}\n\nELEMENTS YOU MAY USE:\n" +
                "\n".join(compact_profile(p, db_mappings) for p in pool) +
                f"\n\nWrite {QUESTIONS_PER_THEME} questions focused on this theme.")
        batch: QuestionBatch = ask("B", QuestionBatch, COMPOSER_SYSTEM, user, tag=f"compose:{theme}")
        for q in batch.questions:
            n += 1
            candidates.append(q.model_dump() | {"id": f"q{n:03d}", "theme": theme})
        print(f"[compose] {theme}: {len(batch.questions)} questions")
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


def code_checks(q: dict, elements: dict, db_mappings: dict | None = None) -> dict:
    """validate_refs + check_join_path + get_edit_rules + external_data + db grounding, all in Python."""
    problems, notes = [], []
    for eid in q["elements"]:
        if eid not in elements:
            problems.append(f"element {eid} does not exist (or was excluded)")
    for ref in q.get("attribute_refs", []):
        e = elements.get(ref["element_id"])
        if not e:
            continue
        valid = [a.lower() for a in e["attributes"]]
        for v in ref["values"]:
            if v.lower() not in valid:
                close = difflib.get_close_matches(v, e["attributes"], n=1, cutoff=0.5)
                problems.append(f"'{v}' is not an attribute of {e['id']}"
                                + (f"; closest is '{close[0]}'" if close else ""))
    # join path: person-level outcome analysed per crash needs an aggregation rule
    levels = {elements[x]["level"] for x in q["elements"] if x in elements}
    if q["unit_of_analysis"] == "crash" and levels & {"Person", "Non-Motorist"}:
        notes.append("person-level data at crash level: define the rule (e.g. most severe injury in the crash)")
    if "Non-Motorist" in levels and "Vehicle" in levels:
        notes.append("link non-motorist to the striking vehicle through NM1")
    for eid in q["elements"]:
        e = elements.get(eid)
        if e and HIERARCHY.search(e["remarks"] + e["selection"]):
            notes.append(f"{eid} uses a single-select/hierarchy rule; check whether it biases this comparison")
    text = q["text"].lower()
    needs = [src for pat, src in EXPOSURE_WORDS.items() if re.search(pat, text)]

    # DB grounding: an element the live database simply doesn't have is just as "needs outside
    # data" as VMT or population would be -- the question isn't wrong, it just can't run as-is.
    if db_mappings:
        for eid in q["elements"]:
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

def is_rate_limit(err: Exception) -> bool:
    return "429" in str(err) or "rate limit" in str(err).lower() or isinstance(err, ValueError)


def build_graph(checkpointer=None):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import RetryPolicy

    wait_out_429 = RetryPolicy(max_attempts=5, initial_interval=30, backoff_factor=2,
                               max_interval=300, retry_on=is_rate_limit)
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


def main():
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "resume", "review"])
    ap.add_argument("--pdf", default=DEFAULT_PDF_PATH)
    ap.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to the live crash_reports .duckdb file")
    ap.add_argument("--file")
    args = ap.parse_args()

    cfg = {"configurable": {"thread_id": THREAD_ID}, "max_concurrency": 2}
    with SqliteSaver.from_conn_string(CHECKPOINT_DB) as cp:
        app = build_graph(cp)
        if args.cmd == "run":
            result = app.invoke({"pdf_path": args.pdf, "db_path": args.db}, cfg)
        elif args.cmd == "resume":            # continue after a quota stop or crash
            result = app.invoke(None, cfg)
        else:                                 # finish after your review
            result = app.invoke(Command(resume=json.loads(Path(args.file).read_text())), cfg)
        _after_run(result)


if __name__ == "__main__":
    main()
