import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from typing import Literal

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from agents.claude_cli_patches import model, CleanModelOutputMiddleware
from db_structure import DB_STRUCTURE
from prompts import ROUTER_PROMPT


class RouterDecision(BaseModel):
    route: Literal["quick_lookup", "planner", "out_of_scope"]
    reason: str                 # one sentence: why this route
    categories: Literal["crash", "vehicle", "person", "non_motorist", "weather"]       # from DB_STRUCTURE: crash, vehicle, person, non_motorist, weather
    analysis_type: Literal["count", "share", "distribution", "rank", "trend", "crosstab", "overrepresentation", "location_screening", "record"]
    measure: Literal["crashes", "vehicles", "people"]
    tables: list[str]           # tables it thinks are needed (a hint for the next step)
    missing_data: list[str]     # only for out_of_scope: what the database doesn't have


# Does this so the agent can get the output format in json structure
parser = PydanticOutputParser(pydantic_object=RouterDecision)

# This is the router agent that takes the user query and classifies it into the three catergoies:
# Quick lookup, if it needs the planner agent or out of bounds query
router_agent = create_agent(
    model,
    system_prompt=f"{ROUTER_PROMPT}\n{parser.get_format_instructions()}",
    middleware=[CleanModelOutputMiddleware()],
)


# Kept as a seperate function as this cannot
def run_router_agent(query: str) -> RouterDecision:
    """Invokes the router agent and parses its reply into a RouterDecision."""
    result = router_agent.invoke({
        "messages": [
            {"role": "user", "content": query}
        ]
    })
    try:
        return parser.parse(result["messages"][-1].content)
    except Exception:
        # A broken/unparsable reply should never crash the whole graph --
        # fall back to the planner, which can handle any question.
        return RouterDecision(
            route="planner",
            reason="Router reply was not valid JSON; defaulting to the planner.",
            categories="crash",
            analysis_type="record",
            measure="crashes",
            tables=[],
            missing_data=[],
        )


@tool
def is_in_scope(query: str) -> bool:
    """Takes the user query and runs thats with the router agent and checks if the query is in scope of the database or not"""
    router_output = run_router_agent(query)

    if(router_output.route == "out_of_scope"):
        return False

    return True


@tool
def call_router_agent(query: str) -> str:
    """Calls the router agent to see what type of question is asked by the user and what tables to refer for that question"""
    return run_router_agent(query).model_dump_json(indent=2)


if __name__ == "__main__":
    result = router_agent.invoke(
        {"messages": [{"role": "user", "content": "Which county in TN has the most number of crashes "}]}
    )
    print(result)
