"""The router's prompt and target text."""

from __future__ import annotations

import re

from agenttune.agentic.rollout_engines.tool_call_parse import _THINK_BLOCK_RE, dumps_args

ABSTAIN_REPLY = "No tool applies."

DEFAULT_SYSTEM_PROMPT = (
    "You route requests to tools. The tools you can call are listed below as JSON "
    "schemas. If one or more of them fit the request, reply only with one "
    '<tool_call>{"name": ..., "arguments": {...}}</tool_call> block per call. '
    f"If none of them fits, reply exactly: {ABSTAIN_REPLY}"
)

_TOOLS_HEADER = "\n\nTools:\n"


def render_messages(
    query: str | list[dict], tools: list[dict], system_prompt: str | None = None
) -> list[dict]:
    """
    The chat messages that ask the router for a decision on `query`: a system message
    with the instructions and the tools as JSON, then the query's turns.
    """
    turns = [{"role": "user", "content": query}] if isinstance(query, str) else list(query)
    if any(isinstance(t, dict) and t.get("role") == "system" for t in turns):
        raise ValueError(
            "The query can't have its own system message; pass instructions as system_prompt."
        )
    system = (system_prompt or DEFAULT_SYSTEM_PROMPT) + _TOOLS_HEADER + dumps_args(tools)
    return [{"role": "system", "content": system}, *turns]


def split_prompt(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """
    (system prompt, query turns) of messages render_messages() wrote. The system prompt
    is None when the messages don't start with such a system message.
    """
    first = messages[0] if messages else None
    if (
        isinstance(first, dict)
        and first.get("role") == "system"
        and _TOOLS_HEADER in str(first.get("content", ""))
    ):
        return str(first["content"]).rpartition(_TOOLS_HEADER)[0], list(messages[1:])
    return None, list(messages)


def render_calls(calls: list[dict]) -> str:
    """The target reply for `calls` (``{"name", "arguments"}`` dicts): tagged calls, or the abstain reply."""
    if not calls:
        return ABSTAIN_REPLY
    return "\n".join(
        "<tool_call>"
        + dumps_args({"name": c["name"], "arguments": c["arguments"]})
        + "</tool_call>"
        for c in calls
    )


def _normalized(text: str) -> str:
    text = _THINK_BLOCK_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip().strip("`\"'").rstrip(".!").strip().casefold()


def is_abstain_reply(text: str) -> bool:
    """
    Whether `text` is the abstain reply, ignoring case, surrounding whitespace and
    quotes, a trailing full stop, and a reasoning block before it.
    """
    return isinstance(text, str) and _normalized(text) == _normalized(ABSTAIN_REPLY)
