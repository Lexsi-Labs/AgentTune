"""
Training a small, dedicated tool-routing model.

A router reads a request and the tools on offer and decides which of them to call, with
what arguments, or that none fits. It runs one turn and executes nothing. See
``docs/user-guide/tool-router.md``.
"""

from .dataset import build_router_dataset, build_router_rows
from .prompting import (
    ABSTAIN_REPLY,
    DEFAULT_SYSTEM_PROMPT,
    is_abstain_reply,
    render_calls,
    render_messages,
)
from .router import RouteDecision, ToolRouter
from .schema import RouterExample, normalize_call, normalize_tool
from .scoring import (
    ROUTER_REWARDS,
    RouterScore,
    aggregate,
    arguments_valid,
    parse_calls,
    parse_decision,
    router_abstention_reward,
    router_argument_reward,
    router_irrelevant_tool_reward,
    router_tool_selection_reward,
    score_decision,
)
from .train import train_router_sft

__all__ = [
    "ABSTAIN_REPLY",
    "DEFAULT_SYSTEM_PROMPT",
    "ROUTER_REWARDS",
    "RouteDecision",
    "RouterExample",
    "RouterScore",
    "ToolRouter",
    "aggregate",
    "arguments_valid",
    "build_router_dataset",
    "build_router_rows",
    "is_abstain_reply",
    "normalize_call",
    "normalize_tool",
    "parse_calls",
    "parse_decision",
    "render_calls",
    "render_messages",
    "router_abstention_reward",
    "router_argument_reward",
    "router_irrelevant_tool_reward",
    "router_tool_selection_reward",
    "score_decision",
    "train_router_sft",
]
