import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain.agents import create_agent

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from prompts import NARRATOR_PROMPT

narrator_agent = create_agent(
    model,
    system_prompt=NARRATOR_PROMPT,
    middleware=[CleanModelOutputMiddleware()],
)


def format_sql(queries: list[str]) -> str:
    """Each query as plain text in its own block, so the narrator sees the
    exact SQL that ran (not a Python list with escaped quotes and newlines)."""
    if not queries:
        return "(no SQL was run)"
    return "\n\n".join(f"Query {i}:\n{query.strip()}" for i, query in enumerate(queries, start=1))


def run_narrator(state: dict) -> dict:
    """Writes the draft answer from only what's in the state -- the narrator
    has no tools, so everything it needs must already be in this message."""
    feedback = ""
    if state.get("check_results"):
        # On a retry, tell the narrator exactly what the checkers flagged
        # last time, instead of having it guess what to fix.
        feedback = "\n\nThe previous draft had these problems -- fix them: " + "; ".join(state["check_results"])

    content = (
        f"Question: {state.get('question', '')}\n\n"
        f"SQL used:\n{format_sql(state.get('sql', []))}\n\n"
        f"Results:\n{state.get('results', [])}\n\n"
        f"Descriptive-stats findings:\n{state.get('findings', '')}\n\n"
        f"Weather findings:\n{state.get('weather_findings', '')}\n\n"
        f"News findings:\n{state.get('news_findings', '')}"
        f"{feedback}"
    )

    result = narrator_agent.invoke({"messages": [{"role": "user", "content": content}]})
    return {"draft": result["messages"][-1].content}


if __name__ == "__main__":
    draft = run_narrator({
        "question": "Which county has the most crashes?",
        "sql": ["SELECT CountyStateCde, count(DISTINCT MstrRecNbrTxt) AS crashes FROM collision GROUP BY CountyStateCde ORDER BY crashes DESC LIMIT 1"],
        "results": ["CountyStateCde,crashes\n79,108339\n"],
        "findings": "Shelby county (code 79) leads with 108,339 crashes.",
        "weather_findings": "",
    })
    print(draft)
