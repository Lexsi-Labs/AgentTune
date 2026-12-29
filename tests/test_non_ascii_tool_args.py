"""Non-ASCII tool-call arguments stay text (CPU, no model)."""

import json

from agenttune.agentic.rollout_engines.rollout_factory import (
    _extract_tool_calls,
    _normalise_tool_calls,
    coerce_tool_call_arguments_to_dict,
)

LRM = "\u200e"


def test_arguments_are_stored_as_text_not_ascii_escapes():
    call = _extract_tool_calls(
        {}, '<tool_call>{"name": "f", "arguments": {"city": "दिल्ली"}}</tool_call>'
    )
    args = call[0]["function"]["arguments"]
    assert "दिल्ली" in args and "\\u" not in args
    escaped = '<tool_call>{"name": "f", "arguments": {"city": "\\u0926\\u093f\\u0932\\u094d\\u0932\\u0940"}}</tool_call>'
    assert _extract_tool_calls({}, escaped)[0]["function"]["arguments"] == args
    turn = [{"role": "assistant", "tool_calls": call}]
    assert coerce_tool_call_arguments_to_dict(turn)[0]["tool_calls"][0]["function"][
        "arguments"
    ] == {"city": "दिल्ली"}
    openai_style = [{"type": "function", "function": {"name": "f", "arguments": {"مدينة": "تونس"}}}]
    assert _normalise_tool_calls(openai_style)[0]["function"]["arguments"] == '{"مدينة": "تونس"}'


def test_dumps_args_keeps_text_and_falls_back_for_a_lone_surrogate():
    from agenttune.agentic.rollout_engines.tool_call_parse import dumps_args

    value = {"t": f"الرمز {LRM}AB-42{LRM} ٤"}
    assert dumps_args(value) == f'{{"t": "الرمز {LRM}AB-42{LRM} ٤"}}'
    assert json.loads(dumps_args(value)) == value
    broken = json.loads('{"t": "\\ud83d"}')
    out = dumps_args(broken)
    out.encode("utf-8")
    assert json.loads(out) == broken
