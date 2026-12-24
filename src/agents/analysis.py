import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import ToolMessage

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from agents.planner import current_result_tables as planner_result_tables
from agents.weather import weather_agent
from agents.news_article import news_agent
from prompts import ANALYSIS_PROMPT

MIN_GROUP_SIZE = 30

# Holds the planner's result tables for the one run_analysis call in
# progress. Tools take a plain table_index instead of a DataFrame (the model
# can't construct one), and update this list in place so later tool calls in
# the same turn see the columns an earlier call added.
current_result_tables: list[pd.DataFrame] = []


def describe_table(index: int, df: pd.DataFrame) -> str:
    return f"[{index}] columns={list(df.columns)} rows={len(df)}"


@tool
def list_result_tables() -> str:
    """
    Lists the available result tables by index, with their columns and
    row count. Always call this first to see what you have to work with.
    """
    if not current_result_tables:
        return "No result tables available."
    return "\n".join(describe_table(i, df) for i, df in enumerate(current_result_tables))


def add_shares(df: pd.DataFrame, outcome_col: str = "with_outcome", count_col: str = "crashes") -> pd.DataFrame:
    """n_outcome / n_total for each group, if the table has that shape."""
    if outcome_col not in df.columns or count_col not in df.columns:
        return df
    out = df.copy()
    out["pct"] = (100.0 * out[outcome_col] / out[count_col]).round(1)
    return out


@tool
def add_shares_tool(table_index: int, outcome_col: str = "with_outcome", count_col: str = "crashes") -> str:
    """
    Adds a 'pct' column (outcome_col / count_col) to the table at
    table_index. Use when a table has one row per group with an outcome
    count and a total count.
    """
    df = current_result_tables[table_index]
    updated = add_shares(df, outcome_col, count_col)
    current_result_tables[table_index] = updated
    return updated.to_csv(index=False)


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


@tool
def compare_to_baseline_tool(
    table_index: int, pct_col: str = "pct", count_col: str = "crashes", outcome_col: str = "with_outcome"
) -> str:
    """
    Adds 'baseline_pct' (the overall rate across every group combined) and
    'diff_points' (each group's distance from that baseline) to the table at
    table_index. Needs add_shares_tool to have run on it first.
    """
    df = current_result_tables[table_index]
    updated = compare_to_baseline(df, pct_col, count_col, outcome_col)
    current_result_tables[table_index] = updated
    return updated.to_csv(index=False)


def flag_small_groups(df: pd.DataFrame, count_col: str = "crashes", min_n: int = MIN_GROUP_SIZE) -> pd.DataFrame:
    """Marks groups too small to trust, so the narrator can caveat them."""
    if count_col not in df.columns:
        return df
    out = df.copy()
    out["small_group"] = out[count_col] < min_n
    return out


@tool
def flag_small_groups_tool(table_index: int, count_col: str = "crashes", min_n: int = MIN_GROUP_SIZE) -> str:
    """Marks rows in the table at table_index as 'small_group' when count_col
    is below min_n (default 30), so a conclusion about them can be flagged
    as uncertain."""
    df = current_result_tables[table_index]
    updated = flag_small_groups(df, count_col, min_n)
    current_result_tables[table_index] = updated
    return updated.to_csv(index=False)


def top_and_bottom(df: pd.DataFrame, count_col: str = "crashes", n: int = 3) -> pd.DataFrame:
    """The highest and lowest groups, for tables too long to show in full."""
    if count_col not in df.columns or len(df) <= 2 * n:
        return df
    sorted_df = df.sort_values(count_col, ascending=False)
    return pd.concat([sorted_df.head(n), sorted_df.tail(n)])


@tool
def top_and_bottom_tool(table_index: int, count_col: str = "crashes", n: int = 3) -> str:
    """Cuts the table at table_index down to its highest and lowest n groups
    by count_col, for tables too long to show in full."""
    df = current_result_tables[table_index]
    updated = top_and_bottom(df, count_col, n)
    current_result_tables[table_index] = updated
    return updated.to_csv(index=False)


def trend(df: pd.DataFrame, year_col: str = "year", value_col: str = "crashes") -> pd.DataFrame:
    """Change from the prior year, if the table has an explicit year column.
    2026 only has January-March, so any row for 2026 is a partial year, not
    a full one -- compare it with that in mind."""
    if year_col not in df.columns or value_col not in df.columns:
        return df
    out = df.sort_values(year_col).copy()
    out["change_from_prior_year"] = out[value_col].diff()
    return out


@tool
def trend_tool(table_index: int, year_col: str = "year", value_col: str = "crashes") -> str:
    """Adds 'change_from_prior_year' to the table at table_index, if it has
    an explicit year column. 2026 only has January-March data."""
    df = current_result_tables[table_index]
    updated = trend(df, year_col, value_col)
    current_result_tables[table_index] = updated
    return updated.to_csv(index=False)


@tool
def ask_weather_agent(question: str) -> str:
    """Hands a question to the dedicated weather agent (which has its own
    tools for per-crash weather, and weather-vs-severity and
    weather-vs-crash-rate comparisons) and returns its findings as text."""
    result = weather_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


@tool
def ask_news_agent(question: str) -> str:
    """Hands a question to the dedicated news agent (which searches real news
    coverage via newsapi.org) and returns what it found as text. Use this for
    real-world qualitative context -- e.g. a specific notable crash that was
    reported on, a new safety law, road construction -- never as a source of
    crash statistics, which must come from the database instead."""
    result = news_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


ANALYSIS_TOOLS = [
    list_result_tables,
    add_shares_tool,
    compare_to_baseline_tool,
    flag_small_groups_tool,
    top_and_bottom_tool,
    trend_tool,
    ask_weather_agent,
    ask_news_agent,
]

analysis_agent = create_agent(
    model,
    system_prompt=ANALYSIS_PROMPT,
    tools=ANALYSIS_TOOLS,
    middleware=[CleanModelOutputMiddleware(tools=ANALYSIS_TOOLS)],
)


def extract_tool_outputs(messages: list, tool_name: str) -> list[str]:
    """Pulls every result a given tool returned, matching each AIMessage
    tool_call by id to its ToolMessage reply -- same approach as
    extract_run_query_history in agents/planner.py."""
    call_ids = {
        call["id"]
        for message in messages
        for call in (getattr(message, "tool_calls", None) or [])
        if call.get("name") == tool_name
    }
    return [
        message.content
        for message in messages
        if isinstance(message, ToolMessage) and message.tool_call_id in call_ids
    ]


def run_analysis(state: dict) -> dict:
    """Lets the analysis agent compute whatever stats are relevant from the
    planner's result tables, and call the weather or news agents itself when
    it judges either could be relevant -- rather than deciding that with a
    fixed keyword list before the agent ever sees the question."""
    global current_result_tables
    # Copy so the stats tools' in-place mutations never touch the planner's
    # own full result tables.
    current_result_tables = [df.copy() for df in planner_result_tables]

    content = (
        f"Question: {state.get('question', '')}\n"
        f"Category: {state.get('categories', '')}\n\n"
        "Use your tools to compute whatever descriptive stats are relevant, call "
        "ask_weather_agent if weather could plausibly be linked to this question, and call "
        "ask_news_agent if real-world news context would help (e.g. a specific notable crash, "
        "a new safety law or campaign). Then write your findings summary."
    )
    result = analysis_agent.invoke({"messages": [{"role": "user", "content": content}]})

    findings = result["messages"][-1].content
    weather_findings = "\n\n".join(extract_tool_outputs(result["messages"], "ask_weather_agent"))
    news_findings = "\n\n".join(extract_tool_outputs(result["messages"], "ask_news_agent"))

    return {"findings": findings, "weather_findings": weather_findings, "news_findings": news_findings}
