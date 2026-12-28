import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_claude_cli import ChatClaudeCli
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
import json

load_dotenv()


# Helps in patching the claude cli issues and makes sure the cli is working smooth with langchain
def patch_claude_cli_defer_name_fallback() -> None:
    """
    Fixes the issue caused by claude cli in langchain and make sures claude cli works effectivly with the langchain agents.
    """
    from langchain_claude_cli import _options
    from langchain_claude_cli._convert import (
        MCP_TOOL_PREFIX,
        canonical_args,
        strip_tool_namespace,
    )

    def build_sdk_tools(self, schemas, delivery):
        from claude_agent_sdk import tool as sdk_tool

        sdk_tools = []
        for schema in schemas:
            name = schema["name"]

            def make_handler(name=name):
                async def handler(args):
                    key = (name, canonical_args(args))
                    text = delivery.tool_results_by_key.get(key, "")
                    return {"content": [{"type": "text", "text": text}]}

                return handler

            sdk_tools.append(
                sdk_tool(
                    name,
                    schema.get("description", ""),
                    schema.get("input_schema", {"type": "object", "properties": {}}),
                )(make_handler())
            )
        return sdk_tools

    def build_defer_hooks(self, delivery):
        from claude_agent_sdk import HookMatcher

        async def defer_hook(input_data, tool_use_id, context):
            name = strip_tool_namespace(str(input_data.get("tool_name", "")))
            args = input_data.get("tool_input", {})
            key = (name, canonical_args(args))
            if key in delivery.tool_results_by_key:
                return {}
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "defer",
                }
            }

        return {
            "PreToolUse": [
                HookMatcher(matcher=f"{MCP_TOOL_PREFIX}.*", hooks=[defer_hook])
            ]
        }

    _options._OptionsMixin.build_sdk_tools = build_sdk_tools
    _options._OptionsMixin.build_defer_hooks = build_defer_hooks


class CleanModelOutputMiddleware(AgentMiddleware):
    """Normalize ChatClaudeCli's output before the graph acts on it.

    The underlying claude-CLI session can (a) return content as a list of
    Anthropic content blocks instead of a plain string, and (b) when one of
    our tools is deferred back to us, keep reasoning internally without ever
    getting a real result, producing repeated and sometimes malformed
    (missing required args) tool_calls on the same message. This flattens
    (a) and drops the broken/duplicate tool_calls from (b) before LangGraph's
    tool node ever sees them.

    Pass this agent's own `tools` list in so malformed tool_calls can be
    detected correctly -- each agent has a different set of tools, so the
    required-args check has to be scoped per agent instead of shared globally.
    """

    def __init__(self, tools=None):
        super().__init__()
        # Each tool's required field names, so a tool_call missing one of them
        # can be told apart from a genuinely no-argument call.
        self.required_args_by_tool = {
            t.name: [
                name for name, field in t.args_schema.model_fields.items()
                if field.is_required()
            ]
            for t in (tools or [])
        }

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        if not messages:
            return None

        last = messages[-1]
        if not isinstance(last, AIMessage):
            return None

        updates = {}

        if isinstance(last.content, list):
            parts = []
            for block in last.content:
                if isinstance(block, str):
                    parts.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    parts.append(block.get("text", ""))
                elif btype == "thinking":
                    thinking = (block.get("thinking") or "").strip()
                    if thinking:
                        parts.append(f"_{thinking}_")
                elif btype == "tool_use":
                    parts.append(f"_using `{block.get('name')}`..._")

            updates["content"] = "\n\n".join(p for p in parts if p)

        if last.tool_calls:
            seen = set()
            clean_calls = []
            for call in last.tool_calls:
                args = call.get("args") or {}
                required = self.required_args_by_tool.get(call.get("name"), [])
                if any(r not in args for r in required):
                    continue  # missing a required arg -> malformed, drop it

                key = (call.get("name"), json.dumps(args, sort_keys=True, default=str))
                if key in seen:
                    continue  # exact repeat of an earlier call -> drop it
                seen.add(key)
                clean_calls.append(call)

            if clean_calls != last.tool_calls:
                updates["tool_calls"] = clean_calls

        if not updates:
            return None

        return {"messages": [last.model_copy(update=updates)]}


patch_claude_cli_defer_name_fallback()

claude_cli_model = ChatClaudeCli(
    model="claude-sonnet-4-6",
    max_turns=1,
    default_request_timeout=120,
    history_mode="flatten",
)

groq_model = ChatGroq(
    model="openai/gpt-oss-120b"
)

# Every agent imports `model` from this module -- this is the Claude CLI
# model everyone uses by default.
model = claude_cli_model

# Kept for anything that still imports the old name directly.
model2 = groq_model


def build_planner_model():
    """Pick the planner's model from the PLANNER_MODEL env var, so it can be
    swapped without editing code. Defaults to whatever `model` above is set
    to (so leaving the variable unset changes nothing beyond that).

    - "claude_cli": the ChatClaudeCli instance (`claude_cli_model` above).
    - "groq": the ChatGroq instance (`groq_model` above).
    - "anthropic": ChatAnthropic calling the Claude API directly, which
      needs ANTHROPIC_API_KEY set in the environment.
    """
    choice = os.getenv("PLANNER_MODEL")
    if choice is None:
        return model
    choice = choice.strip().lower()

    if choice == "claude_cli":
        return claude_cli_model
    if choice == "groq":
        return groq_model
    if choice == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-sonnet-4-6")

    raise ValueError(
        f"Unknown PLANNER_MODEL={choice!r}; expected one of: claude_cli, groq, anthropic."
    )


planner_model = build_planner_model()
