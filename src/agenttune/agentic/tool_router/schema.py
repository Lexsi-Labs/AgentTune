"""Tool schemas and routing examples for the tool-router trainer."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

_EMPTY_PARAMETERS = {"type": "object", "properties": {}}


def normalize_tool(tool: Any) -> dict:
    """
    A tool as an OpenAI function schema: ``{"type": "function", "function": {...}}``.

    Accepts that form, a bare function dict (``{"name", "description", "parameters"}``)
    or an object with ``to_schema()`` (an AgentTune ``BaseTool``). A missing
    ``parameters`` becomes an empty object schema.
    """
    if hasattr(tool, "to_schema") and callable(tool.to_schema):
        tool = tool.to_schema()
    if not isinstance(tool, dict):
        raise TypeError(f"Not a tool schema: {tool!r}")
    inner = tool.get("function")
    fn: dict = inner if isinstance(inner, dict) else tool
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Tool schema has no name: {tool!r}")
    return {
        "type": "function",
        "function": {
            "name": name.strip(),
            "description": fn.get("description") or "",
            "parameters": fn.get("parameters") or dict(_EMPTY_PARAMETERS),
        },
    }


def tool_name(tool: dict) -> str:
    """The name of a tool in the form normalize_tool() returns."""
    return str(tool["function"]["name"])


def normalize_call(call: Any) -> dict:
    """
    A gold or predicted call as ``{"name": str, "arguments": dict | None}``.

    Accepts ``{"name", "arguments"}`` or the OpenAI ``{"function": {"name", "arguments"}}``
    form, with arguments as a dict or a JSON string. Arguments that are not a JSON object
    become None, which the scorer counts as invalid.
    """
    if not isinstance(call, dict):
        raise TypeError(f"Not a tool call: {call!r}")
    inner = call.get("function")
    fn: dict = inner if isinstance(inner, dict) else call
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Tool call has no name: {call!r}")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = None
    if args is not None and not isinstance(args, dict):
        args = None
    return {"name": name.strip(), "arguments": args}


@lru_cache(maxsize=1024)
def _validator_for(schema_json: str) -> Draft202012Validator | None:
    schema = json.loads(schema_json)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        return None
    return Draft202012Validator(schema)


def schema_validator(schema: Any) -> Draft202012Validator | None:
    """A JSON-schema validator for `schema` (cached), or None if it isn't a valid schema."""
    try:
        key = json.dumps(schema, sort_keys=True)
    except (TypeError, ValueError):
        return None
    return _validator_for(key)


def _json_list(value: Any, what: str) -> list:
    """`value` as a list, decoding a JSON string (the form a dataset column holds)."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise TypeError(f"{what} must be a list (or a JSON list), got {type(value).__name__}")
    return value


@dataclass
class RouterExample:
    """
    One routing decision: a query, the tools offered, and the calls that answer it.

    An empty ``gold_calls`` means no offered tool fits and the router should abstain.
    ``tools`` and ``gold_calls`` can also be given as JSON strings. The example is
    checked when it is made: every tool's parameters must be a valid JSON schema, and
    every gold call must name an offered tool with arguments that validate against it.
    """

    query: str | list[dict]
    tools: list[Any]
    gold_calls: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tools = [normalize_tool(t) for t in _json_list(self.tools, "tools")]
        self.gold_calls = [normalize_call(c) for c in _json_list(self.gold_calls, "gold_calls")]
        names = [tool_name(t) for t in self.tools]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate tool names in {names}")
        validators = {}
        for tool in self.tools:
            validator = schema_validator(tool["function"]["parameters"])
            if validator is None:
                raise ValueError(
                    f"The parameters of tool {tool_name(tool)!r} are not a valid JSON schema: "
                    f"{tool['function']['parameters']!r}"
                )
            validators[tool_name(tool)] = validator
        for call in self.gold_calls:
            if call["name"] not in validators:
                raise ValueError(f"Gold call uses a tool that is not offered: {call['name']!r}")
            if call["arguments"] is None:
                raise ValueError(
                    f"Gold call to {call['name']!r} has arguments that are not a JSON object"
                )
            error = next(iter(validators[call["name"]].iter_errors(call["arguments"])), None)
            if error is not None:
                raise ValueError(
                    f"Gold call to {call['name']!r} doesn't match the tool's schema: "
                    f"{error.message}"
                )

    @property
    def kind(self) -> str:
        """``abstain``, ``select`` or ``select_with_distractors``."""
        if not self.gold_calls:
            return "abstain"
        gold = {c["name"] for c in self.gold_calls}
        if any(tool_name(t) not in gold for t in self.tools):
            return "select_with_distractors"
        return "select"
