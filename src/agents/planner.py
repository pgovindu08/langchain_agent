import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import re
import time

import pandas as pd
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, ToolMessage

from agents.claude_cli_patches import planner_model, CleanModelOutputMiddleware
from db import data_connection

from prompts import PLANNER_PROMPT
from db_structure import DB_STRUCTURE, JOINS, GOTCHAS


def find_table(table_name: str) -> dict | None:
    """Return a table's catalog entry, or None if it is not a usable table."""
    for category, tables in DB_STRUCTURE.items():
        if category == "empty_tables":
            continue
        if isinstance(tables, dict) and table_name in tables:
            return tables[table_name]
    return None


def build_table_schema(table_names: list[str]) -> str:
    """The schema-lookup logic itself, kept separate from the tool so
    planner_node (in graph.py) can call it directly for the router's
    suggested tables without spending a model+tool round trip on it."""
    schema = {"tables": {}, "joins": JOINS, "gotchas": GOTCHAS}
    unknown = []

    for table_name in table_names:
        entry = find_table(table_name)
        if entry is None:
            unknown.append(table_name)
        else:
            schema["tables"][table_name] = entry

    if unknown:
        schema["unknown_tables"] = unknown

    return json.dumps(schema, indent=2)


@tool
def get_table_schema(table_names: list[str]) -> str:
    """
    Return the columns, join rules and gotchas for the given tables.

    The schema for the router's suggested tables is already given to you in
    your prompt -- only call this yourself for an extra table you find you
    need that was not in that list.
    """
    start = time.perf_counter()
    result = build_table_schema(table_names)
    print(f"  [timing] get_table_schema({table_names}): {time.perf_counter() - start:.2f}s")
    return result


MAX_QUERY_ROWS = 200
PREVIEW_ROWS = 50
# Only a single read-only SELECT/WITH may run -- anything else (DROP, INSERT,
# a second statement after a ';') is refused before it ever reaches DuckDB.
allowed_query_start = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
# SELECT * pulls every column (and often every row) instead of an aggregated
# result -- refusing it pushes the model toward GROUP BY queries that are
# both correct (counting crashes, not raw rows) and cheap to send back.
select_star_pattern = re.compile(r"\bSELECT\s+\*\s+FROM\b", re.IGNORECASE)

# The planner's full result tables for the one planner_node call in
# progress, reset via reset_query_results() at the start of each call.
# Kept here as a module-level global (same pattern as
# agents/analysis.py's current_result_tables) so validation, analysis and
# checks can read the full tables directly instead of re-parsing CSV text --
# only a short preview of each table is ever sent back to a model.
current_result_tables: list[pd.DataFrame] = []
current_query_errors: list[str] = []


def reset_query_results() -> None:
    current_result_tables.clear()
    current_query_errors.clear()


@tool
def run_query(sql: str) -> str:
    """Run one read-only SELECT (or WITH) query against the crash database.

    Write one aggregated query (GROUP BY, count(DISTINCT MstrRecNbrTxt))
    rather than exploring with several small ones, and select only the
    columns you need -- SELECT * is refused. Returns a CSV preview of the
    result, capped at 50 rows for a readable reply; the full result (up to
    200 rows) is kept for validation and analysis regardless of the preview
    size. On a SQL error, returns the error text instead of raising, so you
    can read it and try again.
    """
    start = time.perf_counter()
    sql = sql.strip().rstrip(";")

    if not allowed_query_start.match(sql):
        error = "Error: only SELECT or WITH queries are allowed."
        current_query_errors.append(error)
        return error
    if ";" in sql:
        error = "Error: send one query at a time."
        current_query_errors.append(error)
        return error
    if select_star_pattern.search(sql):
        error = "Error: select only the columns you need, and aggregate with GROUP BY -- avoid SELECT *."
        current_query_errors.append(error)
        return error

    # Wrap the query so the row cap is enforced by DuckDB itself, not by
    # fetching everything and slicing it in Python afterwards.
    capped_sql = f"SELECT * FROM ({sql}) AS capped_query LIMIT {MAX_QUERY_ROWS + 1}"

    try:
        df = data_connection.sql_query(capped_sql)
    except Exception as error:
        message = f"SQL error: {error}"
        current_query_errors.append(message)
        print(f"  [timing] run_query: {time.perf_counter() - start:.2f}s (error)")
        return message

    truncated = len(df) > MAX_QUERY_ROWS
    full_df = df.head(MAX_QUERY_ROWS)
    current_result_tables.append(full_df)

    preview_df = full_df.head(PREVIEW_ROWS)
    note = ""
    if truncated:
        note = (
            f"\n(query matched more than {MAX_QUERY_ROWS} rows; only the first "
            f"{MAX_QUERY_ROWS} are kept -- summarize with GROUP BY instead)"
        )
    elif len(full_df) > PREVIEW_ROWS:
        note = (
            f"\n(showing the first {PREVIEW_ROWS} of {len(full_df)} rows to save context; "
            "the full result is used for validation and analysis)"
        )

    print(f"  [timing] run_query: {time.perf_counter() - start:.2f}s ({len(full_df)} rows)")
    return preview_df.to_csv(index=False) + note


def count_tool_calls(messages: list) -> dict[str, int]:
    """Counts model calls (one per AIMessage) and tool calls by name (one
    per ToolMessage), for the per-question timing report in graph.py."""
    counts: dict[str, int] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            counts["model_calls"] = counts.get("model_calls", 0) + 1
        elif isinstance(message, ToolMessage):
            name = getattr(message, "name", None) or "tool"
            counts[name] = counts.get(name, 0) + 1
    return counts


AGENT_TOOLS = [get_table_schema, run_query]

planner_agent = create_agent(
    planner_model,
    system_prompt=PLANNER_PROMPT,
    tools=AGENT_TOOLS,
    middleware=[CleanModelOutputMiddleware(tools=AGENT_TOOLS)],
)


def extract_run_query_history(messages: list) -> tuple[list[str], list[str]]:
    """Pull every (sql, result) pair the planner actually ran through
    run_query, so the graph can validate and analyze them downstream.

    Each AIMessage carries tool_calls with an id; the matching ToolMessage
    later in the list carries that same id as tool_call_id. Matching on that
    id (rather than just taking every ToolMessage) is what lets this skip
    get_table_schema calls and keep only run_query's SQL and results.
    """
    sql_by_call_id = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") == "run_query":
                sql_by_call_id[call["id"]] = call["args"].get("sql", "")

    sql_list = []
    results_list = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id in sql_by_call_id:
            sql_list.append(sql_by_call_id[message.tool_call_id])
            results_list.append(message.content)

    return sql_list, results_list


if __name__ == "__main__":
    planner_result = planner_agent.invoke(
        {"messages": [{"role": "user", "content": "What tables are needed to find the county with highest crash count?"}]}
    )
    print(planner_result)
