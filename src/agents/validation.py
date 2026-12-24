import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from db import data_connection

# Computed once from the live database, rather than hardcoded, so this stays
# correct if the database is ever refreshed with more data.
db_counts = {
    "crashes": int(data_connection.sql_query(
        "SELECT count(DISTINCT MstrRecNbrTxt) AS n FROM collision"
    ).iloc[0]["n"]),
    "vehicles": int(data_connection.sql_query("SELECT count(*) AS n FROM unit").iloc[0]["n"]),
    "people": int(data_connection.sql_query("SELECT count(*) AS n FROM persondetail").iloc[0]["n"]),
}

date_range = data_connection.sql_query(
    "SELECT min(CollisionDte) AS lo, max(CollisionDte) AS hi FROM collision"
).iloc[0]
date_range_lo = date_range["lo"]
date_range_hi = date_range["hi"]


def validate_results(tables: list[pd.DataFrame], errors: list[str], measure: str = "crashes") -> list[str]:
    """Plain-code checks on the planner's full result tables (from
    agents/planner.py's current_result_tables, not the CSV preview text sent
    to the model), run before anything gets analysed or written. An empty
    list means everything passed."""
    problems = []

    for error in errors:
        problems.append(f"A query failed: {error}")

    if not tables:
        problems.append("No query returned a usable result table.")
        return problems

    for df in tables:
        if df.empty:
            problems.append("A query returned no rows.")

        for column in df.select_dtypes("number").columns:
            if column in db_counts and df[column].sum() > db_counts[measure]:
                problems.append(f"'{column}' adds up to more than the database holds.")

        if "pct" in df.columns and ((df["pct"] < 0) | (df["pct"] > 100)).any():
            problems.append("A percentage is outside 0-100.")

    return problems
