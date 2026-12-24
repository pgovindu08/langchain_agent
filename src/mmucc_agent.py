import concurrent.futures
import json
import re
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRetryMiddleware,
)
from langchain_claude_cli import ChatClaudeCli
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
import duckdb
import pandas as pd


def patch_claude_cli_defer_name_fallback() -> None:
    """
    Fixes the issue caused by claude cli in langchain and make sures claude cli works effectivly with the langchain agents.
    """
    from langchain_claude_cli import _options
    from langchain_claude_cli._convert import (
        MCP_TOOL_PREFIX,
        canonical_args,
        strip_tool_namespace,
    )

    def build_sdk_tools(self, schemas, delivery):
        from claude_agent_sdk import tool as sdk_tool

        sdk_tools = []
        for schema in schemas:
            name = schema["name"]

            def _make(name=name):
                async def handler(args):
                    key = (name, canonical_args(args))
                    text = delivery.tool_results_by_key.get(key, "")
                    return {"content": [{"type": "text", "text": text}]}

                return handler

            sdk_tools.append(
                sdk_tool(
                    name,
                    schema.get("description", ""),
                    schema.get("input_schema", {"type": "object", "properties": {}}),
                )(_make())
            )
        return sdk_tools

    def build_defer_hooks(self, delivery):
        from claude_agent_sdk import HookMatcher

        async def defer_hook(input_data, tool_use_id, context):
            name = strip_tool_namespace(str(input_data.get("tool_name", "")))
            args = input_data.get("tool_input", {})
            key = (name, canonical_args(args))
            if key in delivery.tool_results_by_key:
                return {}
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "defer",
                }
            }

        return {
            "PreToolUse": [
                HookMatcher(matcher=f"{MCP_TOOL_PREFIX}.*", hooks=[defer_hook])
            ]
        }

    _options._OptionsMixin.build_sdk_tools = build_sdk_tools
    _options._OptionsMixin.build_defer_hooks = build_defer_hooks


patch_claude_cli_defer_name_fallback()

model = ChatClaudeCli(model="claude-sonnet-4-6", max_turns=8, default_request_timeout=120)

# Hard ceilings, enforced regardless of what the model asks for. The crash
# DB has tables up to ~8.7M rows (weather_era5) and ~624K (collision) -- a
# plain SELECT * on either would be hundreds of MB of CSV in one tool
# result. No tool here may ever return more than this, independent of
# table/DB size.
MAX_SAMPLE_ROWS = 200
MAX_OUTPUT_CHARS = 20_000
DB_QUERY_TIMEOUT_SECONDS = 30

_WRITE_SQL = re.compile(
    r"^\s*(insert|update|delete|drop|alter|create|attach|detach|copy|pragma|call|set)\b",
    re.IGNORECASE,
)

db_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _run_with_timeout(conn, fn, timeout: float = DB_QUERY_TIMEOUT_SECONDS):
    """Run a query off-thread on a fresh cursor, with a hard timeout.

    `fn` receives that cursor. On timeout we call `cursor.interrupt()` before
    raising: `future.result(timeout=...)` only stops *waiting* for the
    result -- the query itself keeps running on its worker thread. Without
    the interrupt, a single slow/huge aggregation (this DB has an 8.7M-row
    weather_era5 table) permanently pins one of the pool's 4 workers
    forever; after a few of those every future DB call queues behind dead
    workers and the agent looks hung for the rest of the run."""
    cursor = conn.cursor()
    future = db_executor.submit(fn, cursor)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as e:
        cursor.interrupt()
        raise TimeoutError(f"Database query exceeded {timeout}s timeout") from e


def _df_to_capped_csv(df: pd.DataFrame, limit: int = MAX_SAMPLE_ROWS) -> str:
    truncated = len(df) > limit
    out = df.head(limit).to_csv(index=False)
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + "\n...[output truncated, too many characters]"
    elif truncated:
        out += f"\n...[{len(df) - limit} more rows not shown -- use run_sql with aggregation/filtering instead of pulling raw rows]"
    return out

DB_PATH = "/Users/pranavgovindu/College/Research/Summer Research/langchain_workflow/crash_reports_2023_2026.duckdb"

class DuckDBTool:
    def __init__(self, db: str = DB_PATH):
        self.db = db
        self._conn = duckdb.connect(self.db, read_only=True)

    # A fresh cursor per call below: the shared connection holds only one
    # pending result at a time, so concurrent tool calls racing on self._conn
    # can overwrite each other's result (seen as a silent None instead of the
    # expected DataFrame/rows).

    def get_table_sample(self, table: str, limit: int) -> pd.DataFrame:
        """Up to `limit` (hard-capped) sample rows from a table."""
        limit = max(1, min(limit, MAX_SAMPLE_ROWS))
        return _run_with_timeout(
            self._conn, lambda cur: cur.execute(f"SELECT * FROM {table} LIMIT {limit}").fetchdf()
        )

    def run_sql(self, query: str) -> pd.DataFrame:
        """Run a read-only SQL query. Caller is responsible for the SELECT-only check."""
        return _run_with_timeout(self._conn, lambda cur: cur.execute(query).fetchdf())


db_tool = DuckDBTool()


# =============================================================================
# crash_share_by_group: the one shape nearly every question in this project's
# target set reduces to -- "among crashes/units matching some filters, what
# share also match an outcome condition, broken out by a group dimension?"
# (e.g. "among fatal/serious crashes on two-way roads >=55mph, what share
# were on curves, by county?"). Building this as a parametrized tool instead
# of free-form run_sql means the model passes a small JSON spec instead of
# writing SQL -- no schema-guessing tool-call loop, no SQL syntax retries,
# and no injection surface, since every table/column reference below comes
# from this fixed whitelist, never from model-supplied text. Only the
# *values* in a filter are model-supplied, and those are bound as DuckDB
# query parameters, never string-interpolated.
#
# Grain: base query is `unit JOIN collision`, one row per vehicle/unit (the
# grain most MMUCC roadway/vehicle elements -- speed limit, alignment,
# traffic control, lanes, fire, underride -- actually live at in this
# TDOT schema). crash-level columns (county, light condition) and
# person-level ones (injury severity) are pulled in via their own join/EXISTS
# without changing that grain. The answer format's "Unit of analysis" line
# is exactly where this choice gets stated explicitly rather than assumed.
# =============================================================================


@dataclass(frozen=True)
class Dimension:
    table: str  # "unit" | "collision" | "persondetail" | "uniteventsequence"
    column: str
    grain: str  # "unit" | "crash" | "crash_person" | "unit_event"
    code_domain: str | None = None  # lookup_codevalues.CodeNameTxt, if coded
    numeric: bool = False


DIMENSIONS: dict[str, Dimension] = {
    "county": Dimension("collision", "CountyStateCde", "crash"),
    "light_condition": Dimension("collision", "LightConditionCde", "crash", "LightCondition"),
    "severity": Dimension("persondetail", "InjuryClassCde", "crash_person", "InjuryClass"),
    "trafficway_flow": Dimension("unit", "TrafficwayFlowCde", "unit", "TrafficwayFlow"),
    "road_alignment": Dimension("unit", "RoadAlignmentCde", "unit", "RoadAlignment"),
    "posted_speed": Dimension("unit", "PostedSpeedNmb", "unit", numeric=True),
    "traffic_control": Dimension("unit", "TrafficControlCde", "unit", "TrafficControl"),
    "traffic_control_func": Dimension("unit", "TrafficControlFuncCde", "unit", "TrafficControlFunc"),
    "fire": Dimension("unit", "FireInd", "unit"),
    "underride": Dimension("unit", "UnderOverRideCde", "unit", "UnderOverRide"),
    "surface_condition": Dimension("unit", "SurfCondCde", "unit", "SurfaceCondition"),
    "travel_lanes": Dimension("unit", "TravelLanesCde", "unit", "TravelLanes"),
    "run_off_road_event": Dimension("uniteventsequence", "EventCde", "unit_event", "Event"),
}

_VALID_OPS = {"=", "!=", ">=", "<=", ">", "<", "in", "not in"}
_code_cache: dict[str, dict[str, str]] = {}
_county_cache: dict[str, str] | None = None


def _code_lookup(domain: str) -> dict[str, str]:
    if domain not in _code_cache:
        rows = _run_with_timeout(
            db_tool._conn,
            lambda cur: cur.execute(
                "SELECT CodeValueCde, CodeDescTxt FROM lookup_codevalues WHERE CodeNameTxt = ?", [domain]
            ).fetchall(),
        )
        m: dict[str, str] = {}
        for code, desc in rows:
            m[code.strip().lower()] = code
            m[desc.strip().lower()] = code
        _code_cache[domain] = m
    return _code_cache[domain]


def _county_lookup() -> dict[str, str]:
    global _county_cache
    if _county_cache is None:
        rows = _run_with_timeout(
            db_tool._conn,
            lambda cur: cur.execute("SELECT CountyStateCde, CountyNameTxt FROM lookup_county").fetchall(),
        )
        m: dict[str, str] = {}
        for code, name in rows:
            m[code.strip().lower()] = code
            m[name.strip().lower()] = code
        _county_cache = m
    return _county_cache


def _resolve_value(dim_name: str, dim: Dimension, raw) -> str:
    if dim.numeric:
        return raw
    table = _county_lookup() if dim_name == "county" else (_code_lookup(dim.code_domain) if dim.code_domain else None)
    if table is None:
        return raw  # plain indicator column (e.g. fire: 'Y'/'N')
    key = str(raw).strip().lower()
    if key in table:
        return table[key]
    raise ValueError(f"'{raw}' is not a valid value for '{dim_name}'. See the dimension catalog in the system prompt for valid values.")


def _condition_sql(dim_name: str, op: str, value, params: list) -> str:
    if dim_name not in DIMENSIONS:
        raise ValueError(f"Unknown dimension '{dim_name}'. See the dimension catalog in the system prompt.")
    if op not in _VALID_OPS:
        raise ValueError(f"Unsupported op '{op}'. Use one of {sorted(_VALID_OPS)}.")
    dim = DIMENSIONS[dim_name]

    if op in ("in", "not in"):
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"op '{op}' needs a list of values, got {value!r}")
        resolved = [_resolve_value(dim_name, dim, v) for v in value]
    else:
        resolved = [_resolve_value(dim_name, dim, value)]
    placeholders = ", ".join(["?"] * len(resolved))
    params.extend(resolved)

    alias = {"unit": "u", "collision": "c"}.get(dim.table)
    if alias:
        raw_col_ref = f"{alias}.{dim.column}"
        # A blank/null code means the field was never recorded, which is the
        # same real-world state as this schema's explicit '99' = Unknown code
        # (every coded domain here uses '99' as its catch-all unknown, same
        # convention as the posted_speed '0' sentinel below) -- fold it in so
        # "exclude Unknown" and group-by both treat the two as one bucket
        # instead of leaving blank as its own silent, unlabeled group.
        if dim.code_domain:
            # TRIM first -- this schema's "blank" is whitespace ('  '), not
            # an empty string, so a bare NULLIF(..., '') misses it.
            raw_col_ref = f"COALESCE(NULLIF(TRIM({raw_col_ref}), ''), '99')"
        # PostedSpeedNmb is stored as VARCHAR -- comparing it to an int param
        # without a cast either errors in DuckDB or silently does
        # lexicographic string comparison ("9" > "55"), wrong either way.
        col_ref = f"TRY_CAST({raw_col_ref} AS DOUBLE)" if dim.numeric else raw_col_ref
        # 0 is this schema's "not recorded" sentinel for posted speed, not a
        # literal 0 mph limit -- comparisons would otherwise silently count
        # the ~167K rows where the speed limit was never captured.
        guard = f"{col_ref} != 0 AND " if dim_name == "posted_speed" else ""
        if op == "in":
            return f"{guard}{col_ref} IN ({placeholders})"
        if op == "not in":
            return f"{guard}{col_ref} NOT IN ({placeholders})"
        return f"{guard}{col_ref} {op} ?"

    sub_table, join_col = ("persondetail", "MstrRecNbrTxt") if dim.grain == "crash_person" else ("uniteventsequence", "UnitId")
    sub_op = "IN" if op == "in" else "NOT IN" if op == "not in" else op
    paren_placeholders = f"({placeholders})" if op in ("in", "not in") else "?"
    return (
        f"EXISTS (SELECT 1 FROM {sub_table} x WHERE x.{join_col} = u.{join_col} "
        f"AND x.{dim.column} {sub_op} {paren_placeholders})"
    )


def _group_by_sql(dim_name: str) -> tuple[str, str]:
    if dim_name not in DIMENSIONS:
        raise ValueError(f"Unknown group_by dimension '{dim_name}'. See the dimension catalog in the system prompt.")
    dim = DIMENSIONS[dim_name]
    if dim.grain not in ("unit", "crash"):
        raise ValueError(f"Cannot group by '{dim_name}' (grain={dim.grain}); only unit- or crash-level dimensions can be a group_by.")
    alias = {"unit": "u", "collision": "c"}[dim.table]
    col_ref = f"{alias}.{dim.column}"
    if dim_name == "county":
        return "LEFT JOIN lookup_county lc ON lc.CountyStateCde = c.CountyStateCde", f"COALESCE(lc.CountyNameTxt, {col_ref})"
    if dim.code_domain:
        # Same blank-as-Unknown fold as _condition_sql, so a blank/unrecorded
        # code lands in the "Unknown" group instead of its own silent "(blank)" row.
        col_ref = f"COALESCE(NULLIF(TRIM({col_ref}), ''), '99')"
        join = f"LEFT JOIN lookup_codevalues lcv_g ON lcv_g.CodeNameTxt = '{dim.code_domain}' AND lcv_g.CodeValueCde = {col_ref}"
        return join, f"COALESCE(lcv_g.CodeDescTxt, {col_ref})"
    return "", col_ref


def _dimension_catalog_text() -> str:
    """Pre-baked cheat-sheet spliced into the system prompt, so the agent
    never has to spend tool calls rediscovering what crash_share_by_group
    accepts -- this *is* the schema knowledge, grounded against the live DB
    once at import time instead of re-derived by trial and error per run."""
    lines = []
    for name, dim in DIMENSIONS.items():
        loc = f"{dim.table}.{dim.column} ({dim.grain}-level)"
        if dim.numeric:
            lines.append(f"- {name} -- {loc}, numeric mph posted speed limit. 0 means 'not recorded' and is excluded automatically.")
        elif name == "county":
            lines.append(f"- {name} -- {loc}. Value: a TN county name (e.g. 'Davidson') or its 2-digit code.")
        elif dim.code_domain is None:
            lines.append(f"- {name} -- {loc}, plain indicator. Values: 'Y' / 'N'.")
        else:
            rows = _run_with_timeout(
                db_tool._conn,
                lambda cur, d=dim.code_domain: cur.execute(
                    "SELECT CodeDescTxt FROM lookup_codevalues WHERE CodeNameTxt = ? ORDER BY CodeValueCde", [d]
                ).fetchall(),
            )
            lines.append(f"- {name} -- {loc}. Values: {'; '.join(r[0] for r in rows)}.")
    return "\n".join(lines)


def _render_sql(sql: str, params: list) -> str:
    """Inline bound params into `sql` for *display only* (the "SQL used"
    section of an answer) -- crash_share_by_group never builds SQL from
    model-supplied text, so there's nothing to inject; this just makes the
    already-executed, already-safe query readable without a separate params list."""
    rendered = sql
    for p in params:
        literal = str(p) if isinstance(p, (int, float)) else "'" + str(p).replace("'", "''") + "'"
        rendered = rendered.replace("?", literal, 1)
    rendered = rendered.strip()
    return rendered if rendered.endswith(";") else rendered + ";"


def crash_share_by_group_impl(base_filters: list[dict], group_by: str, outcome_filters: list[dict]) -> tuple[pd.DataFrame, str]:
    params: list = []
    # outcome_sql lands in the SELECT clause, which is textually BEFORE the
    # WHERE clause built from base_filters -- DuckDB binds "?" positionally
    # by where it appears in the SQL text, not by the order this Python code
    # happens to build the strings in, so outcome params must be appended first.
    outcome_sql = " AND ".join(
        _condition_sql(f["dimension"], f.get("op", "="), f["value"], params) for f in outcome_filters
    ) or "1=1"
    where_sql = " AND ".join(
        _condition_sql(f["dimension"], f.get("op", "="), f["value"], params) for f in base_filters
    ) or "1=1"
    group_join, group_label_expr = _group_by_sql(group_by)

    sql = f"""
        SELECT {group_label_expr} AS group_label,
               count(*) AS n_total,
               sum(CASE WHEN {outcome_sql} THEN 1 ELSE 0 END) AS n_outcome
        FROM unit u
        JOIN collision c ON u.MstrRecNbrTxt = c.MstrRecNbrTxt
        {group_join}
        WHERE {where_sql}
        GROUP BY {group_label_expr}
        ORDER BY n_total DESC
    """
    df = _run_with_timeout(db_tool._conn, lambda cur: cur.execute(sql, params).fetchdf())
    df["share"] = (df["n_outcome"] / df["n_total"]).round(4)
    return df, _render_sql(sql, params)


@tool
def get_table_sample(table: str, limit: int = 20) -> str:
    """Get up to `limit` example rows (max 200) from a table, as CSV, to see what
    the data looks like. This is for a quick look only -- for counts, totals,
    or "most common X" questions, use run_sql with GROUP BY/COUNT instead of
    pulling raw rows, since tables here can have millions of rows."""
    try:
        return _df_to_capped_csv(db_tool.get_table_sample(table, limit))
    except Exception as e:
        return f"Error: {e}"

@tool
def run_sql(query: str) -> str:
    """Run a read-only SQL SELECT query (DuckDB syntax) against the crash database
    and return the results as CSV. Use this for aggregation (COUNT, GROUP BY,
    ORDER BY) to answer analytical questions -- e.g.
    "SELECT severity_col, COUNT(*) FROM collision GROUP BY 1 ORDER BY 2 DESC"
    joined to lookup tables for human-readable labels. Results are capped at
    200 rows regardless of the query, so add your own LIMIT/aggregation for
    best results. Only SELECT statements are allowed."""
    if _WRITE_SQL.match(query):
        return "Error: only read-only SELECT queries are allowed."
    try:
        df = db_tool.run_sql(query)
    except Exception as e:
        return f"SQL error: {e}"
    return _df_to_capped_csv(df)


@tool
def crash_share_by_group(base_filters: list[dict], group_by: str, outcome_filters: list[dict]) -> str:
    """Answer "among crashes/units matching some filters, what share also match an
    outcome, broken out by a group?" questions -- the shape nearly every question
    in this project is. This is the PRIMARY tool; prefer it over run_sql whenever
    a question fits this shape.

    Each filter is {"dimension": <name>, "op": <"="|"!="|">="|"<="|">"|"<"|"in"|"not in">,
    "value": <value, or a list for in/not in>}. Dimension names and their valid
    values are listed in the system prompt's dimension catalog -- values can be
    given as human labels (e.g. "Curve Left") or raw codes, both work.

    base_filters: conditions every row must match (the denominator).
    group_by: one dimension name to break the result out by (becomes the Result
    table's rows) -- must be a unit- or crash-level dimension (not severity or
    run_off_road_event, which are person/event-level).
    outcome_filters: conditions defining the numerator (what fraction of each
    group also matches this).

    Returns a CSV with columns: group_label, n_total, n_outcome, share, followed
    by the exact SQL that was executed -- quote that SQL verbatim in the final
    answer's "SQL used" section; don't write your own version of it.

    Example -- "among fatal/serious crashes on two-way roads >=55mph, what share
    were on curves, by county?":
      base_filters=[
        {"dimension": "severity", "op": "in", "value": ["Suspected Serious Injury", "Fatal"]},
        {"dimension": "trafficway_flow", "op": "in", "value": ["Two-Way Not Divided", ...]},
        {"dimension": "posted_speed", "op": ">=", "value": 55}]
      group_by="county"
      outcome_filters=[{"dimension": "road_alignment", "op": "in", "value": ["Curve Left", "Curve Right"]}]
    """
    try:
        df, sql = crash_share_by_group_impl(base_filters, group_by, outcome_filters)
    except Exception as e:
        return f"Error: {e}"
    return _df_to_capped_csv(df) + f"\n\n--- SQL executed ---\n{sql}"


AGENT_TOOLS = [crash_share_by_group, get_table_sample, run_sql]

# Which args each tool actually requires, so we can tell a genuinely
# no-argument call apart from a malformed one (e.g. run_sql with no query)
# instead of blanket-rejecting every empty-args call.
_REQUIRED_ARGS_BY_TOOL = {
    t.name: [
        name for name, field in t.args_schema.model_fields.items()
        if field.is_required()
    ]
    for t in AGENT_TOOLS
}


class CleanModelOutputMiddleware(AgentMiddleware):
    """Normalize ChatClaudeCli's output before the graph acts on it.

    The underlying claude-CLI session can (a) return content as a list of
    Anthropic content blocks instead of a plain string, and (b) when one of
    our tools is deferred back to us, keep reasoning internally without ever
    getting a real result, producing repeated and sometimes malformed
    (missing required args) tool_calls on the same message. This flattens
    (a) and drops the broken/duplicate tool_calls from (b) before LangGraph's
    tool node ever sees them.
    """

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        if not messages:
            return None

        last = messages[-1]
        if not isinstance(last, AIMessage):
            return None

        updates = {}

        if isinstance(last.content, list):
            parts = []
            for block in last.content:
                if isinstance(block, str):
                    parts.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "thinking":
                    # The CLI's own reasoning before it decides on a tool call --
                    # previously dropped here, which is why the chat went silent
                    # while a question was actually being worked on. Surface it
                    # instead of discarding it, so progress is visible in chat.
                    thinking = (block.get("thinking") or "").strip()
                    if thinking:
                        parts.append(f"_{thinking}_")
                elif btype == "tool_use":
                    # A built-in CLI tool call (not one of ours) executed in-run.
                    parts.append(f"_using `{block.get('name')}`..._")

            # max_turns > 1 lets the CLI keep running internal turns after it
            # already wrote the final answer, and it sometimes rewrites the
            # whole thing again (slightly reworded) instead of stopping --
            # both copies land as separate text blocks in `parts`, with no
            # tool call between them. SYSTEM_PROMPT's answer format always
            # opens with "**Answer:**", so >1 occurrence means a duplicate
            # draft, not two legitimately different answers -- keep the
            # progress narration before the first one, then only the last
            # (most revised) full answer.
            answer_idxs = [i for i, p in enumerate(parts) if p and "**Answer:**" in p]
            if len(answer_idxs) > 1:
                parts = parts[: answer_idxs[0]] + parts[answer_idxs[-1] :]

            updates["content"] = "\n\n".join(p for p in parts if p)

        if last.tool_calls:
            seen = set()
            clean_calls = []
            for call in last.tool_calls:
                args = call.get("args") or {}
                required = _REQUIRED_ARGS_BY_TOOL.get(call.get("name"), [])
                # Presence, not truthiness: crash_share_by_group's required
                # args include base_filters/outcome_filters, and [] is a
                # legitimate value for either (e.g. "no outcome filter, just
                # counts by group") -- a truthiness check would silently drop
                # that valid call as if it were missing the argument.
                if any(r not in args for r in required):
                    continue  # missing a required arg -> malformed, drop it

                key = (call.get("name"), json.dumps(args, sort_keys=True, default=str))
                if key in seen:
                    continue  # exact repeat of an earlier call -> drop it
                seen.add(key)
                clean_calls.append(call)

            if clean_calls != last.tool_calls:
                updates["tool_calls"] = clean_calls

        if not updates:
            return None

        return {"messages": [last.model_copy(update=updates)]}


SYSTEM_PROMPT = f"""
    You are an expert in crash data analysis and reporting, scoped specifically to
    questions of this shape: "among crashes/units matching some filters, what share
    also match an outcome condition, broken out by a group dimension?" -- e.g.
    "among fatal/serious crashes on two-way roads >=55mph, what share were on
    curves, by county?" This covers questions about proportions, comparisons
    between groups (device functioning vs not, curve vs straight), and shares of
    an outcome -- NOT trend-over-time or rate-per-VMT/traffic-volume questions,
    which this database's tools don't support (no traffic-volume table is wired
    up here yet).

    Use crash_share_by_group for these. It takes base_filters (the denominator),
    a group_by dimension, and outcome_filters (the numerator) -- you pass a small
    JSON spec, not SQL, so there's no schema to rediscover and no SQL syntax to
    get wrong. The dimension catalog below is everything it accepts; it is
    grounded against the live database, not guessed, so trust it over any
    assumption about MMUCC element IDs (this TDOT schema does not use MMUCC IDs
    as column names):

    {_dimension_catalog_text()}

    get_table_sample and run_sql remain available as a fallback ONLY for
    something that genuinely doesn't fit the share-by-group shape above --
    prefer crash_share_by_group whenever it fits, since it can't produce a
    malformed query the way hand-written SQL can.

    If several questions are asked in one message, work through them one at a
    time and answer each explicitly before moving to the next -- don't research
    all of them before answering any. Your number of tool calls is limited, so
    budget them: don't re-run a call that already succeeded, and if a tool
    returns an "Error:", read it and fix the call rather than retrying it unchanged.

    Once you have the numbers, write the final answer to EACH question in
    exactly this layout (markdown), with no other sections added:

    **Answer:** <one sentence that answers the question directly, with the key number(s) in it>

    **Result**
    <a markdown table with the exact numbers the tool returned -- never invented or
    rounded values that didn't come from a tool result>

    **How this was calculated**
    - Unit of analysis: crashes (distinct MstrRecNbrTxt) / units / persons -- state which
      (crash_share_by_group operates at unit grain unless noted otherwise -- say so)
    - Code mappings used: e.g. "traffic_control_func: 01=Not functioning, 02=Improperly,
      03=Properly" -- every coded dimension you filtered or grouped on
    - Filters and exclusions: every base_filter/outcome_filter you applied, with the
      excluded count if you have it (e.g. "posted_speed=0 excluded, n=...")
    - Nulls: any blank/Unknown group_label values you found and how you treated them

    **Caveats:** small group sizes, data quality or coding conflicts, anything that limits
    how far the result should be trusted. Omit this line only if there is truly nothing to flag.

    <details><summary>SQL used</summary>

    ```sql
    <the exact SQL crash_share_by_group (or run_sql) reported executing -- quote it
    verbatim, never hand-write a substitute>
    ```

    </details>
    """


mmucc_agent = create_agent(
    model,
    tools=AGENT_TOOLS,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
        CleanModelOutputMiddleware(),
        # A single flaky claude-CLI subprocess invocation (transient crash,
        # dropped session resume) used to end the whole run. Retry it like
        # any other transient model error before giving up.
        ModelRetryMiddleware(max_retries=2),
        # Hard stop: no matter what the CLI does internally, the agent
        # can never exceed this many model calls in one run. crash_share_by_group
        # removed most of the old schema-discovery back-and-forth, but several
        # questions still arrive in one message, each needing its own call(s).
        ModelCallLimitMiddleware(run_limit=60, exit_behavior="end"),
    ],
)