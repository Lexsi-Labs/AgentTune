"""Turning routing examples into a training dataset."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from typing import Any

from agenttune.agentic.rollout_engines.tool_call_parse import dumps_args

from .prompting import render_calls, render_messages
from .schema import RouterExample, normalize_tool, tool_name


def _as_example(example: RouterExample | Mapping) -> RouterExample:
    if isinstance(example, RouterExample):
        return example
    return RouterExample(
        query=example["query"],
        tools=example.get("tools", []),
        gold_calls=example.get("gold_calls", []),
    )


def _row(query, tools: list[dict], gold: list[dict], system_prompt: str | None) -> dict[str, Any]:
    return {
        "prompt": render_messages(query, tools, system_prompt),
        "completion": [{"role": "assistant", "content": render_calls(gold)}],
        "router_tools": dumps_args(tools),
        "router_gold": dumps_args(gold),
        "router_kind": RouterExample(query, tools, gold).kind,
    }


def build_router_rows(
    examples: Iterable[RouterExample | Mapping],
    *,
    distractor_pool: list[Any] | None = None,
    n_distractors: int = 0,
    abstain_fraction: float = 0.0,
    shuffle_tools: bool = True,
    seed: int = 0,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """
    Rows for SFT (``prompt`` / ``completion``) and GRPO (``prompt`` plus the
    ``router_tools`` / ``router_gold`` columns the router rewards read).

    `examples` are RouterExample objects or dicts with ``query``, ``tools`` and
    ``gold_calls``. Rows of a ``datasets.Dataset`` work when ``tools`` and
    ``gold_calls`` are stored as JSON strings; stored as nested structs, Arrow merges
    the keys of every row into each one and the example check fails.

    - ``n_distractors`` tools drawn from ``distractor_pool`` are added to each row's
      tools (fewer if the pool runs out of tools the row doesn't already have).
    - Each row that has gold calls gets, with probability ``abstain_fraction``, a
      second row with the same query and the gold tools swapped for other tools from
      the pool (or just taken out, if the pool has none left), labelled abstain. This
      assumes no other offered tool fits that query; leave it at 0 if yours might.
    - ``shuffle_tools`` puts each row's tools in a random order, so the router can't
      learn a position.

    The same ``seed`` gives the same rows.
    """
    if not 0.0 <= abstain_fraction <= 1.0:
        raise ValueError(f"abstain_fraction must be in [0, 1], got {abstain_fraction}")
    if n_distractors and not distractor_pool:
        raise ValueError("n_distractors needs a distractor_pool to draw the tools from")
    rng = random.Random(seed)
    pool: dict[str, dict] = {}
    for tool in distractor_pool or []:
        tool = normalize_tool(tool)
        pool.setdefault(tool_name(tool), tool)  # the first tool of a name wins

    def draw(exclude: set[str], k: int) -> list[dict]:
        choices = [t for name, t in pool.items() if name not in exclude]
        return rng.sample(choices, min(k, len(choices)))

    rows = []
    for raw in examples:
        ex = _as_example(raw)
        tools = list(ex.tools)
        if n_distractors:
            tools += draw({tool_name(t) for t in tools}, n_distractors)
        variants = [(tools, ex.gold_calls)]
        if ex.gold_calls and rng.random() < abstain_fraction:
            gold_names = {c["name"] for c in ex.gold_calls}
            kept = [t for t in tools if tool_name(t) not in gold_names]
            kept += draw({tool_name(t) for t in tools}, len(tools) - len(kept))
            if kept:  # an abstain row needs something to abstain from
                variants.append((kept, []))
        for offered, gold in variants:
            offered = list(offered)
            if shuffle_tools:
                rng.shuffle(offered)
            rows.append(_row(ex.query, offered, gold, system_prompt))
    return rows


def build_router_dataset(examples: Iterable[RouterExample | Mapping], **kwargs):
    """build_router_rows() as a ``datasets.Dataset``."""
    from datasets import Dataset

    return Dataset.from_list(build_router_rows(examples, **kwargs))
