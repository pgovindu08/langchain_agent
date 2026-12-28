"""Plain text-in, text-out calls to the model.

No agent in this workflow hands tools to the model any more. A CLI model
(like ChatClaudeCli) runs its own agent loop, and when LangChain runs a second
loop on top of it, the two fight over every tool call: the CLI defers the
call, never gets a result, and retries. Instead, each agent asks the model for
one JSON reply that says what it wants run, and our own Python code runs it.
That works the same for any model, CLI or API.
"""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

# How many model calls each step made during the current question, for the
# timing report in graph.py. Reset by reset_model_call_counts().
model_call_counts: dict[str, int] = {}

fenced_json_pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
outer_braces_pattern = re.compile(r"\{.*\}", re.DOTALL)


def reset_model_call_counts() -> None:
    model_call_counts.clear()


def count_model_call(label: str) -> None:
    model_call_counts[label] = model_call_counts.get(label, 0) + 1


def message_text(message) -> str:
    """Return a model reply as plain text, whether its content is a string
    or a list of content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def parse_json_reply(text: str) -> dict | None:
    """Pull one JSON object out of a model reply. Accepts bare JSON, JSON in
    a ```json fence, or JSON with a sentence around it. Returns None if no
    valid JSON object can be found."""
    candidates = [text.strip()]
    fenced = fenced_json_pattern.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    braces = outer_braces_pattern.search(text)
    if braces:
        candidates.append(braces.group(0))

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return None


def ask_for_text(model, system_prompt: str, user_content: str, label: str) -> str:
    """One model call with no tools. Returns the reply as plain text."""
    count_model_call(label)
    reply = model.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_content)])
    return message_text(reply).strip()


def ask_for_json(model, system_prompt: str, user_content: str, label: str) -> dict:
    """One model call with no tools that must return a JSON object.

    If the first reply is not valid JSON, asks once more with a reminder.
    Returns an empty dict if the second reply is still not valid JSON, so the
    caller can fall back instead of crashing.
    """
    text = ask_for_text(model, system_prompt, user_content, label)
    data = parse_json_reply(text)
    if data is not None:
        return data

    retry_content = (
        f"{user_content}\n\nYour previous reply was not a valid JSON object:\n{text[:1000]}\n\n"
        "Reply again with only the JSON object, and nothing before or after it."
    )
    text = ask_for_text(model, system_prompt, retry_content, label)
    return parse_json_reply(text) or {}
