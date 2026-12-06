"""Regression tests for built-in rewards that silently gave no (or inverted) signal."""

import asyncio

from agenttune.agentic.rewards.builtin_rewards.hybrid_prm import _run_coroutine, hybrid_prm_reward
from agenttune.agentic.rewards.builtin_rewards.sql import query_reward

# ── query_reward ──────────────────────────────────────────────────────────────


def _sql_completion(tool_content, arguments=None):
    """A conversation as the rollout stores it: tool results are str(result)."""
    return [
        {"role": "user", "content": "Is there a match?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "function": {
                        "name": "query",
                        "arguments": arguments or {"sql_command": "SELECT * FROM t WHERE a = 1"},
                    }
                }
            ],
        },
        {"role": "tool", "content": tool_content},
    ]


def test_query_reward_reads_stringified_tool_results():
    hits = _sql_completion(str([(1, "a")]))
    empty = _sql_completion(str([]))
    error = _sql_completion(str({"error": "no such table: t"}))
    r_hits, r_empty, r_error = query_reward([hits, empty, error], answer=["yes"] * 3)
    # Rows found and gold says "yes" → agreement bonus; no rows → disagreement; error → penalty.
    assert r_hits > r_empty > r_error


def test_query_reward_accepts_json_string_arguments():
    completion = _sql_completion(
        str([(1,)]), arguments='{"sql_command": "SELECT * FROM t WHERE a = 1"}'
    )
    assert query_reward([completion], answer=["yes"]) == query_reward(
        [_sql_completion(str([(1,)]))], answer=["yes"]
    )


# ── hybrid_prm_reward ─────────────────────────────────────────────────────────

TOOL_CALL = '<tool_call>{"name": "search", "arguments": {"q": "x"}}</tool_call>'


def test_hybrid_prm_does_not_punish_tool_use_without_schemas():
    no_tool, one_call = hybrid_prm_reward(["p", "p"], ["plain answer", TOOL_CALL])
    assert one_call == no_tool == 1.0


def test_hybrid_prm_penalises_redundant_calls():
    (score,) = hybrid_prm_reward(["p"], [TOOL_CALL + TOOL_CALL])
    assert score < 1.0


def test_hybrid_prm_flags_hallucinated_tools_when_schemas_given():
    (score,) = hybrid_prm_reward(["p"], [TOOL_CALL], tool_schemas={"lookup": {"type": "object"}})
    assert score == 0.0


def test_run_coroutine_works_inside_a_running_loop():
    async def inner():
        return 42

    async def outer():
        return _run_coroutine(inner())

    assert asyncio.run(outer()) == 42
