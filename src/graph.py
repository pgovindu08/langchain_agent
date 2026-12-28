import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langgraph.graph import StateGraph, START, END

from state import State
from agents.router import run_router_agent
from agents.planner import (
    run_planner,
    current_result_tables as planner_result_tables,
    current_query_errors as planner_query_errors,
)
from agents.json_calls import model_call_counts, reset_model_call_counts
from agents.validation import validate_results
from agents.analysis import run_analysis
from agents.narrator import run_narrator
from agents.checks import run_checks

# Retry caps, straight from the workflow doc: the validation gate gets up to
# 3 tries at the planner before giving up, and the checkers get up to 2
# rounds back to the narrator before the answer ships with caveats instead.
MAX_VALIDATION_RETRIES = 3
MAX_CHECK_ROUNDS = 2

# Per-question timing, reset in intake_node (the first node every run always
# passes through) and printed by finish() (the last). node_timings holds
# seconds and call count per node name; planner_call_counts additionally
# breaks the planner's time down into model calls and tool calls by name,
# since one planner_node call can loop through several of each.
node_timings: dict[str, dict] = {}
planner_call_counts: dict[str, int] = {}


def reset_timing() -> None:
    node_timings.clear()
    planner_call_counts.clear()
    reset_model_call_counts()


def timed_node(name: str, fn):
    """Wraps a node function so every call records its elapsed time under
    `name` in node_timings, without changing what the node returns."""
    def wrapped(state: State) -> dict:
        start = time.perf_counter()
        result = fn(state)
        entry = node_timings.setdefault(name, {"seconds": 0.0, "calls": 0})
        entry["seconds"] += time.perf_counter() - start
        entry["calls"] += 1
        return result
    wrapped.__name__ = fn.__name__
    return wrapped


def timing_report() -> str:
    parts = []
    for name, entry in node_timings.items():
        text = f"{name} {entry['seconds']:.1f}s"
        if entry["calls"] > 1:
            text += f" x{entry['calls']}"
        details = []
        if model_call_counts.get(name):
            details.append(f"{model_call_counts[name]} model calls")
        if name == "planner" and planner_call_counts.get("run_query"):
            details.append(f"{planner_call_counts['run_query']} queries")
        if details:
            text += f" ({', '.join(details)})"
        parts.append(text)
    extra_steps = [label for label in ("weather", "news") if model_call_counts.get(label)]
    for label in extra_steps:
        parts.append(f"{label} ({model_call_counts[label]} model calls, inside analysis)")
    return " | ".join(parts)


def intake_node(state: State) -> dict:
    """Lets LangGraph Studio's chat view work: if `question` wasn't set
    directly (e.g. graph.invoke({"question": ...})), pull it from the last
    human message instead, since a chat input arrives as a message, not a
    plain field. Also resets the per-question timing report, since this
    node always runs first."""
    reset_timing()
    if state.get("question"):
        return {}
    for message in reversed(state.get("messages") or []):
        role = getattr(message, "type", None) or (isinstance(message, dict) and message.get("role"))
        if role in ("human", "user"):
            return {"question": getattr(message, "content", None) or message.get("content", "")}
    return {}


def finish(answer: str) -> dict:
    """Used by every terminal node below: sets the final answer, prints the
    timing report, and also appends the answer as an assistant chat message,
    so Studio's chat view shows a reply bubble instead of just an updated
    state field."""
    print(f"[timing] {timing_report()}")
    return {"answer": answer, "messages": [{"role": "assistant", "content": answer}]}


def router_node(state: State) -> dict:
    decision = run_router_agent(state["question"])
    return {
        "route": decision.route,
        "reason": decision.reason,
        "categories": decision.categories,
        "analysis_type": decision.analysis_type,
        "measure": decision.measure,
        "tables": decision.tables,
        "missing_data": decision.missing_data,
    }


def planner_node(state: State) -> dict:
    """Asks the planner for SQL (as JSON, no tools) and runs it in code.
    On a validation retry, tells the planner what failed last time."""
    feedback = ""
    if state.get("validation_problems"):
        feedback = (
            "The previous attempt failed validation for these reasons: "
            + "; ".join(state["validation_problems"])
            + ". Fix the query and try again."
        )

    result = run_planner(state["question"], state.get("tables") or [], feedback)
    planner_call_counts["run_query"] = planner_call_counts.get("run_query", 0) + result["queries_run"]

    return {
        "sql": result["sql"],
        "results": result["results"],
        "plan": result["plan"],
    }


def validation_node(state: State) -> dict:
    # Validates the planner's full result tables (planner_result_tables),
    # not the CSV preview text in state["results"] -- the preview is only
    # what gets sent back to a model, never what gets checked for accuracy.
    problems = validate_results(planner_result_tables, planner_query_errors, state.get("measure", "crashes"))
    retry_count = state.get("validation_retry_count", 0)
    if problems:
        retry_count += 1
    return {
        "validation_problems": problems,
        "validation_passed": not problems,
        "validation_retry_count": retry_count,
    }


def out_of_scope_node(state: State) -> dict:
    missing = state.get("missing_data") or []
    explanation = (
        "The database does not have: " + "; ".join(missing) + "."
        if missing else
        "This question is outside what the crash database can answer."
    )
    return finish(explanation)


def failed_node(state: State) -> dict:
    problems = "; ".join(state.get("validation_problems") or [])
    return finish(f"I could not produce a validated answer to this question. Last problem: {problems}")


def finalize_node(state: State) -> dict:
    return finish(state.get("draft", ""))


def finalize_with_caveats_node(state: State) -> dict:
    problems = state.get("check_results") or []
    caveats = ("\n\nCaveats (unresolved after review): " + "; ".join(problems)) if problems else ""
    return finish(state.get("draft", "") + caveats)


def pick_route(state: State) -> str:
    if state["route"] == "out_of_scope":
        return "out_of_scope"
    # quick_lookup and planner both go through the same planner agent -- it
    # already runs anywhere from one query to a few, so a separate
    # quick_lookup path would just duplicate that same tool loop.
    return "planner"


def pick_after_validation(state: State) -> str:
    if state.get("validation_passed"):
        return "analysis"
    if state.get("validation_retry_count", 0) < MAX_VALIDATION_RETRIES:
        return "planner"
    return "failed"


def pick_after_checks(state: State) -> str:
    if not state.get("check_results"):
        return "finalize"
    if state.get("check_retry_count", 0) < MAX_CHECK_ROUNDS:
        return "narrator"
    return "finalize_with_caveats"


graph_builder = StateGraph(State)

graph_builder.add_node("intake", timed_node("intake", intake_node))
graph_builder.add_node("router", timed_node("router", router_node))
graph_builder.add_node("planner", timed_node("planner", planner_node))
graph_builder.add_node("validation", timed_node("validation", validation_node))
graph_builder.add_node("analysis", timed_node("analysis", run_analysis))
graph_builder.add_node("narrator", timed_node("narrator", run_narrator))
graph_builder.add_node("checks", timed_node("checks", run_checks))
graph_builder.add_node("out_of_scope", timed_node("out_of_scope", out_of_scope_node))
graph_builder.add_node("failed", timed_node("failed", failed_node))
graph_builder.add_node("finalize", timed_node("finalize", finalize_node))
graph_builder.add_node("finalize_with_caveats", timed_node("finalize_with_caveats", finalize_with_caveats_node))

graph_builder.add_edge(START, "intake")
graph_builder.add_edge("intake", "router")
graph_builder.add_conditional_edges(
    "router", pick_route, {"planner": "planner", "out_of_scope": "out_of_scope"}
)
graph_builder.add_edge("planner", "validation")
graph_builder.add_conditional_edges(
    "validation", pick_after_validation,
    {"planner": "planner", "analysis": "analysis", "failed": "failed"},
)
graph_builder.add_edge("analysis", "narrator")
graph_builder.add_edge("narrator", "checks")
graph_builder.add_conditional_edges(
    "checks", pick_after_checks,
    {"narrator": "narrator", "finalize": "finalize", "finalize_with_caveats": "finalize_with_caveats"},
)

for terminal_node in ("out_of_scope", "failed", "finalize", "finalize_with_caveats"):
    graph_builder.add_edge(terminal_node, END)

graph = graph_builder.compile()


if __name__ == "__main__":
    result = graph.invoke({"question": "Which county in TN has the most number of crashes?"})
    print(result["answer"])
