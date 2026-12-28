import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re

from langchain.agents import create_agent

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from agents.planner import current_result_tables as planner_result_tables
from agents.analysis import current_result_tables as analysis_result_tables
from prompts import CAUSAL_CHECK_PROMPT, SCOPE_CHECK_PROMPT

number_pattern = re.compile(r"\d[\d,]*\.?\d*")

causal_wording_agent = create_agent(
    model,
    system_prompt=CAUSAL_CHECK_PROMPT,
    middleware=[CleanModelOutputMiddleware()],
)

scope_check_agent = create_agent(
    model,
    system_prompt=SCOPE_CHECK_PROMPT,
    middleware=[CleanModelOutputMiddleware()],
)


fenced_code_block_pattern = re.compile(r"```.*?```", re.DOTALL)

# A spelled-out date like "November 30, 2026" (common in a news citation)
# would otherwise match as two separate "numbers" -- "30," and "2026" -- and
# get flagged as unsourced, even though it's a publication date, not a claim.
month_names = (
    "January|February|March|April|May|June|July|"
    "August|September|October|November|December"
)
written_date_pattern = re.compile(rf"\b(?:{month_names})\s+\d{{1,2}},?\s+\d{{4}}\b")


def numbers_check(draft: str, tables: list) -> list[str]:
    """Finds every number in the draft and checks it appears in a result
    table (rounded to 1 decimal place, so '14.70' matches '14.7'). A year by
    itself (2023-2026) is allowed through unmatched, since it comes from the
    question, not from the data. Fenced code blocks (the "SQL used" section)
    and spelled-out dates (e.g. news citations) are stripped out first --
    neither is a claim the narrator is making, so neither should need a
    source in the result tables."""
    known = set()
    for df in tables:
        for value in df.select_dtypes("number").to_numpy().ravel():
            known.add(round(float(value), 1))

    prose = fenced_code_block_pattern.sub("", draft)
    prose = written_date_pattern.sub("", prose)

    unmatched = []
    for raw in number_pattern.findall(prose):
        number = float(raw.replace(",", ""))
        if round(number, 1) not in known and number not in (2023, 2024, 2025, 2026):
            unmatched.append(raw)
    return unmatched


def run_checks(state: dict) -> dict:
    """
    Runs all three checks against the narrator's draft. They're
    independent of each other, so they're written here as three plain calls
    one after another rather than a true parallel fan-out -- simpler to
    follow, and the cost difference is small next to the agent calls
    elsewhere in the graph.
    """
    
    draft = state.get("draft", "")
    # The analysed tables hold numbers the narrator may quote (pct,
    # baseline_pct, diff_points) that are not in the planner's raw tables.
    tables = list(planner_result_tables) + list(analysis_result_tables)
    problems = []

    unmatched_numbers = numbers_check(draft, tables)
    if unmatched_numbers:
        problems.append(f"Numbers with no source in the results: {', '.join(unmatched_numbers)}")

    causal_result = causal_wording_agent.invoke({"messages": [{"role": "user", "content": draft}]})
    causal_text = causal_result["messages"][-1].content.strip()
    if causal_text.upper() != "OK":
        problems.append(f"Causal wording: {causal_text}")

    scope_result = scope_check_agent.invoke({
        "messages": [{"role": "user", "content": f"Question: {state.get('question', '')}\n\nDraft: {draft}"}]
    })
    scope_text = scope_result["messages"][-1].content.strip()
    if scope_text.upper() != "OK":
        problems.append(f"Scope: {scope_text}")

    check_retry_count = state.get("check_retry_count", 0)
    if problems:
        check_retry_count += 1

    return {"check_results": problems, "check_retry_count": check_retry_count}
