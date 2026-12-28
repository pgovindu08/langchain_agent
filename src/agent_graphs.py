"""Small one-step graphs so each step can be run on its own in LangGraph Studio.

The planner, analysis, weather and news steps are plain functions (they ask
the model for JSON and run the tools in Python), so they are wrapped here in
tiny graphs that langgraph.json can register. Type a question in Studio's
chat box, or set the `question` field directly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agents.analysis import run_analysis
from agents.news_article import run_news
from agents.planner import run_planner
from agents.weather import run_weather


class StepState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    tables: list[str]
    categories: str
    analysis_type: str
    sql: list[str]
    results: list[str]
    plan: str
    findings: str
    weather_findings: str
    news_findings: str
    answer: str


def question_from(state: StepState) -> str:
    """The question field, or the last message typed into Studio's chat box."""
    if state.get("question"):
        return state["question"]
    for message in reversed(state.get("messages") or []):
        role = getattr(message, "type", None) or (isinstance(message, dict) and message.get("role"))
        if role in ("human", "user"):
            content = getattr(message, "content", None)
            if content is None and isinstance(message, dict):
                content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def reply(answer: str, **fields) -> dict:
    """Return the step's fields plus the answer as a chat message for Studio."""
    return {**fields, "answer": answer, "messages": [{"role": "assistant", "content": answer}]}


def planner_step(state: StepState) -> dict:
    question = question_from(state)
    result = run_planner(question, state.get("tables") or [])
    text = f"Plan: {result['plan']}\n\n" + "\n\n".join(
        f"SQL:\n{sql}\n\nResult:\n{res}" for sql, res in zip(result["sql"], result["results"])
    )
    return reply(text, question=question, sql=result["sql"], results=result["results"], plan=result["plan"])


def analysis_step(state: StepState) -> dict:
    """Runs the planner first, since analysis works on the planner's result tables."""
    question = question_from(state)
    planned = run_planner(question, state.get("tables") or [])
    analysed = run_analysis({**state, "question": question})
    text = analysed["findings"]
    if analysed["weather_findings"]:
        text += f"\n\nWeather findings:\n{analysed['weather_findings']}"
    if analysed["news_findings"]:
        text += f"\n\nNews findings:\n{analysed['news_findings']}"
    return reply(text, question=question, sql=planned["sql"], results=planned["results"], **analysed)


def weather_step(state: StepState) -> dict:
    question = question_from(state)
    findings = run_weather(question)
    return reply(findings, question=question, weather_findings=findings)


def news_step(state: StepState) -> dict:
    question = question_from(state)
    findings = run_news(question)
    return reply(findings, question=question, news_findings=findings)


def one_step_graph(name: str, step):
    builder = StateGraph(StepState)
    builder.add_node(name, step)
    builder.add_edge(START, name)
    builder.add_edge(name, END)
    return builder.compile()


planner_graph = one_step_graph("planner", planner_step)
analysis_graph = one_step_graph("analysis", analysis_step)
weather_graph = one_step_graph("weather", weather_step)
news_graph = one_step_graph("news", news_step)
