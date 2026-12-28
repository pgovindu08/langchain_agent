import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import re
import time

import pandas as pd

from agents.claude_cli_patches import planner_model
from agents.json_calls import ask_for_json
from db import data_connection

from prompts import PLANNER_PROMPT
from db_structure import DB_STRUCTURE, JOINS, GOTCHAS

# The planner gets at most this many model calls per question. Each call
# returns JSON; our code runs the SQL and decides whether another call is
# needed (to fix a failed query, or to add a table the router missed).
MAX_PLANNER_ROUNDS = 3
MAX_QUERIES_PER_ROUND = 3

MAX_QUERY_ROWS = 200
PREVIEW_ROWS = 50
# Only a single read-only SELECT/WITH may run -- anything else (DROP, INSERT,
# a second statement after a ';') is refused before it ever reaches DuckDB.
allowed_query_start = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
# SELECT * pulls every column (and often every row) instead of an aggregated
# result -- refusing it pushes the model toward GROUP BY queries.
select_star_pattern = re.compile(r"\bSELECT\s+\*\s+FROM\b", re.IGNORECASE)

# The planner's full result tables for the question in progress, reset at the
# start of each run_planner call. Validation, analysis and checks read these
# full tables directly; only a short preview is ever sent to a model.
current_result_tables: list[pd.DataFrame] = []
current_query_errors: list[str] = []


def reset_query_results() -> None:
    current_result_tables.clear()
    current_query_errors.clear()


def find_table(table_name: str) -> dict | None:
    """Return a table's catalog entry, or None if it is not a usable table."""
    for category, tables in DB_STRUCTURE.items():
        if category == "empty_tables":
            continue
        if isinstance(tables, dict) and table_name in tables:
            return tables[table_name]
    return None


def build_table_schema(table_names: list[str]) -> str:
    """Columns, join rules and gotchas for the given tables, as JSON text."""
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


def run_query(sql: str) -> tuple[str, bool]:
    """Run one read-only SELECT (or WITH) query.

    Returns (text, ok). On success, text is a CSV preview of at most
    PREVIEW_ROWS rows and the full result (up to MAX_QUERY_ROWS) is kept in
    current_result_tables. On failure, text is the error message.
    """
    start = time.perf_counter()
    sql = sql.strip().rstrip(";")

    if not allowed_query_start.match(sql):
        return "Error: only SELECT or WITH queries are allowed.", False
    if ";" in sql:
        return "Error: send one query at a time.", False
    if select_star_pattern.search(sql):
        return "Error: select only the columns you need, and aggregate with GROUP BY -- avoid SELECT *.", False

    # Wrap the query so the row cap is enforced by DuckDB itself.
    capped_sql = f"SELECT * FROM ({sql}) AS capped_query LIMIT {MAX_QUERY_ROWS + 1}"

    try:
        df = data_connection.sql_query(capped_sql)
    except Exception as error:
        print(f"  [timing] run_query: {time.perf_counter() - start:.2f}s (error)")
        return f"SQL error: {error}", False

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
        note = f"\n(showing the first {PREVIEW_ROWS} of {len(full_df)} rows)"

    print(f"  [timing] run_query: {time.perf_counter() - start:.2f}s ({len(full_df)} rows)")
    return preview_df.to_csv(index=False) + note, True


def build_planner_message(question: str, table_names: list[str], feedback: str, history: list[str]) -> str:
    """The text sent to the model for one planner round."""
    if table_names:
        schema_text = f"Schema for the tables you can use:\n{build_table_schema(table_names)}"
    else:
        schema_text = "No tables were suggested yet. Ask for the tables you need with need_tables."

    parts = [f"Question: {question}", schema_text]
    if feedback:
        parts.append(feedback)
    if history:
        parts.append("What happened in your earlier rounds:\n" + "\n\n".join(history))
    return "\n\n".join(parts)


def as_string_list(value) -> list[str]:
    """Accept a string or a list from the model's JSON and return a list of strings."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return []


def run_planner(question: str, table_names: list[str], feedback: str = "") -> dict:
    """Turn a question into SQL, run it, and return the results.

    The model only ever replies with JSON (see PLANNER_PROMPT). Our code runs
    the SQL, and decides whether to ask the model again: to fix a failed
    query, to add a table it asked for, or when it asked to see results
    first. At most MAX_PLANNER_ROUNDS model calls.
    """
    reset_query_results()
    tables = list(table_names)
    history: list[str] = []
    sql_list: list[str] = []
    results_list: list[str] = []
    explanation = ""
    round_errors: list[str] = []

    for round_number in range(1, MAX_PLANNER_ROUNDS + 1):
        content = build_planner_message(question, tables, feedback, history)
        reply = ask_for_json(planner_model, PLANNER_PROMPT, content, label="planner")

        if not reply:
            history.append(f"Round {round_number}: your reply was not valid JSON.")
            continue

        explanation = str(reply.get("explanation", explanation))
        needed_tables = [t for t in as_string_list(reply.get("need_tables")) if t not in tables]
        queries = as_string_list(reply.get("queries"))[:MAX_QUERIES_PER_ROUND]

        if needed_tables:
            tables.extend(needed_tables)
            unknown = [t for t in needed_tables if find_table(t) is None]
            note = f"Round {round_number}: added schema for {needed_tables}."
            if unknown:
                note += f" These are not usable tables: {unknown}."
            history.append(note)
            if not queries:
                continue

        if not queries:
            history.append(f"Round {round_number}: you sent no queries.")
            continue

        round_errors = []
        round_notes = []
        for sql in queries:
            text, ok = run_query(sql)
            if ok:
                sql_list.append(sql)
                results_list.append(text)
                round_notes.append(f"Query:\n{sql}\nResult:\n{text}")
            else:
                round_errors.append(text)
                round_notes.append(f"Query:\n{sql}\nFailed: {text}")
        history.append(f"Round {round_number}:\n" + "\n\n".join(round_notes))

        # Finished when every query worked, unless the model asked to see the
        # results before writing more queries.
        if not round_errors and reply.get("done", True) is not False:
            break
        if round_errors:
            history.append("Fix only the failed queries; the successful ones are already saved.")

    # Only errors from the last round count: earlier ones were sent back to
    # the model to fix.
    current_query_errors.extend(round_errors)
    if not sql_list and not round_errors:
        current_query_errors.append("The planner did not produce any query that ran.")

    return {
        "sql": sql_list,
        "results": results_list,
        "plan": explanation,
        "queries_run": len(sql_list),
    }


if __name__ == "__main__":
    output = run_planner(
        "Which county in TN has the most number of crashes?",
        ["collision", "lookup_county"],
    )
    print(json.dumps(output, indent=2))
