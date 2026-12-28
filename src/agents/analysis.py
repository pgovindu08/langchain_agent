import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import pandas as pd

from agents.claude_cli_patches import model
from agents.json_calls import ask_for_json
from agents.planner import current_result_tables as planner_result_tables
from agents.weather import run_weather
from agents.news_article import run_news
from prompts import ANALYSIS_PROMPT

MIN_GROUP_SIZE = 30
PREVIEW_ROWS = 20

# The analysed copies of the planner's result tables for the question in
# progress. Updated in place (never rebound), so other modules that import
# this list (agents/checks.py) always see the current tables.
current_result_tables: list[pd.DataFrame] = []


def add_shares(df: pd.DataFrame, outcome_col: str = "with_outcome", count_col: str = "crashes") -> pd.DataFrame:
    """n_outcome / n_total for each group, if the table has that shape."""
    if outcome_col not in df.columns or count_col not in df.columns:
        return df
    out = df.copy()
    out["pct"] = (100.0 * out[outcome_col] / out[count_col]).round(1)
    return out


def compare_to_baseline(
    df: pd.DataFrame, pct_col: str = "pct", count_col: str = "crashes", outcome_col: str = "with_outcome"
) -> pd.DataFrame:
    """
    Each group's difference from the overall rate, not an average of the
    per-group percentages -- that would weight small and large groups the same.
    """
    if not {pct_col, count_col, outcome_col}.issubset(df.columns):
        return df
    overall = 100.0 * df[outcome_col].sum() / df[count_col].sum()
    out = df.copy()
    out["baseline_pct"] = round(overall, 1)
    out["diff_points"] = (out[pct_col] - overall).round(1)
    return out


def flag_small_groups(df: pd.DataFrame, count_col: str = "crashes", min_n: int = MIN_GROUP_SIZE) -> pd.DataFrame:
    """Marks groups too small to trust, so the narrator can caveat them."""
    if count_col not in df.columns:
        return df
    out = df.copy()
    out["small_group"] = out[count_col] < min_n
    return out


def top_and_bottom(df: pd.DataFrame, count_col: str = "crashes", n: int = 3) -> pd.DataFrame:
    """The highest and lowest groups, for tables too long to show in full."""
    if count_col not in df.columns or len(df) <= 2 * n:
        return df
    sorted_df = df.sort_values(count_col, ascending=False)
    return pd.concat([sorted_df.head(n), sorted_df.tail(n)])


def trend(df: pd.DataFrame, year_col: str = "year", value_col: str = "crashes") -> pd.DataFrame:
    """Change from the prior year, if the table has an explicit year column.
    2026 only has January-March, so any row for 2026 is a partial year, not
    a full one -- compare it with that in mind."""
    if year_col not in df.columns or value_col not in df.columns:
        return df
    out = df.sort_values(year_col).copy()
    out["change_from_prior_year"] = out[value_col].diff()
    return out


def describe_table(index: int, df: pd.DataFrame) -> str:
    return f"[{index}] columns={list(df.columns)} rows={len(df)}"


# The stats the model may ask for, by name. The model never runs these
# itself: it names them in a JSON reply and run_analysis() runs them.
STATS_FUNCTIONS = {
    "add_shares": add_shares,
    "compare_to_baseline": compare_to_baseline,
    "flag_small_groups": flag_small_groups,
    "top_and_bottom": top_and_bottom,
    "trend": trend,
}


def table_overview() -> str:
    """Short description of each result table, with a few preview rows, for the model."""
    lines = []
    for index, df in enumerate(current_result_tables):
        lines.append(describe_table(index, df))
        lines.append(df.head(10).to_csv(index=False))
    return "\n".join(lines)


def run_stat(name: str, table_index, args: dict) -> str:
    """Run one named stat on one table, in place. Returns a short note."""
    function = STATS_FUNCTIONS.get(name)
    if function is None:
        return f"Unknown stat '{name}'."
    if not isinstance(table_index, int) or not 0 <= table_index < len(current_result_tables):
        return f"{name}: no table at index {table_index}."
    try:
        current_result_tables[table_index] = function(current_result_tables[table_index], **(args or {}))
    except TypeError as error:
        return f"{name}: wrong arguments ({error})."
    except Exception as error:
        return f"{name} failed: {error}"
    return f"{name} on table [{table_index}]"


def run_analysis(state: dict) -> dict:
    """Compute descriptive stats on the planner's result tables, and get
    weather or news context only when the model asks for it.

    One model call with no tools: the model replies with JSON naming the
    stats to run and, if needed, a question for the weather and/or news
    step. Our code runs everything; the findings are the updated tables.
    """
    current_result_tables.clear()
    current_result_tables.extend(df.copy() for df in planner_result_tables)

    if not current_result_tables:
        return {"findings": "", "weather_findings": "", "news_findings": ""}

    content = (
        f"Question: {state.get('question', '')}\n"
        f"Category: {state.get('categories', '')}\n"
        f"Analysis type: {state.get('analysis_type', '')}\n\n"
        f"Result tables:\n{table_overview()}"
    )
    plan = ask_for_json(model, ANALYSIS_PROMPT, content, label="analysis")

    notes = []
    for step in plan.get("stats") or []:
        if isinstance(step, dict):
            args = step.get("args") if isinstance(step.get("args"), dict) else {}
            notes.append(run_stat(str(step.get("name", "")), step.get("table_index"), args))

    findings_parts = []
    if notes:
        findings_parts.append("Stats run: " + "; ".join(notes))
    for index, df in enumerate(current_result_tables):
        findings_parts.append(
            f"Table [{index}] ({len(df)} rows, first {PREVIEW_ROWS} shown):\n"
            f"{df.head(PREVIEW_ROWS).to_csv(index=False)}"
        )

    weather_question = plan.get("weather_question")
    news_question = plan.get("news_question")
    weather_findings = run_weather(str(weather_question)) if weather_question else ""
    news_findings = run_news(str(news_question)) if news_question else ""

    return {
        "findings": "\n\n".join(findings_parts),
        "weather_findings": weather_findings,
        "news_findings": news_findings,
    }
