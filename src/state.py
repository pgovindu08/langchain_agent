from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class State(TypedDict, total=False):
    # Lets LangGraph Studio render this graph as a chat: the user's question
    # comes in as a human message, and the final answer is appended as an
    # assistant message. `add_messages` is the standard reducer that appends
    # new messages instead of overwriting the list on every node's return.
    messages: Annotated[list[AnyMessage], add_messages]

    # Set by the user / entry point (or pulled from the last human message,
    # see intake_node in graph.py)
    question: str

    # Written by the router
    route: str
    reason: str
    categories: str
    analysis_type: str
    measure: str
    tables: list[str]
    missing_data: list[str]

    # Written by the planner
    sql: list[str]
    results: list[str]
    plan: str

    # Written by the validation gate
    validation_problems: list[str]
    validation_passed: bool
    validation_retry_count: int

    # Written by analysis (descriptive stats + the weather and news agents)
    findings: str
    weather_findings: str
    news_findings: str

    # Written by the narrator
    draft: str

    # Written by the checkers
    check_results: list[str]
    check_retry_count: int

    # Final output
    answer: str
