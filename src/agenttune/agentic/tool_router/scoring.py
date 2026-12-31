"""
Scoring a routing decision on the four axes of the tool-router trainer.

A reply is one of three things: **calls** (at least one tool call the parser reads), an
**abstention** (no call, and the text is the abstain reply), or **malformed** (neither:
empty, cut off, or a call the parser can't read). A malformed reply fails every axis
that scores it, so a broken reply never passes for an abstention.

1. Tool selection: the calls name exactly the gold tools (as a multiset, so two calls
   to one tool must be two gold calls to it); on an abstain row, the reply abstains.
2. Arguments: each call's arguments validate against the tool's JSON schema, and, when
   the tool selection is right, equal the gold arguments.
3. Irrelevant tools: of the calls made, none goes to an offered tool outside the gold
   set, or to a tool that was not offered. A reply with no call is left to axis 4, so
   abstaining can't score here.
4. Abstention: the reply abstains when no offered tool fits, and makes a call when one
   does.

The same per-decision score backs the GRPO reward functions (one float per completion)
and the evaluation metrics (aggregate()).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agenttune.agentic.rollout_engines.tool_call_parse import extract_tool_calls

from .prompting import is_abstain_reply
from .schema import _json_list, normalize_call, normalize_tool, schema_validator, tool_name


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts: [{"type": "text", "text": ...}, ...]
        return "".join(
            p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return ""


def _last_assistant(completion: Any) -> tuple[dict, str]:
    """(message, text) of a completion given as a string, a message, or a message list."""
    if isinstance(completion, str):
        return {}, completion
    if isinstance(completion, dict):
        return completion, _text_of(completion.get("content"))
    if isinstance(completion, Sequence):
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return msg, _text_of(msg.get("content"))
    return {}, ""


def parse_decision(completion: Any) -> tuple[list[dict], bool]:
    """
    (calls, abstained) for a completion: its tool calls as ``{"name", "arguments"}``
    dicts, and whether it abstained (no call, and the text is the abstain reply).

    Calls are read with the rollout's own parser (``extract_tool_calls``), so every
    format it reads (``<tool_call>`` tags, OpenAI ``tool_calls``, Mistral, Harmony,
    ReAct, ...) counts. No call and no abstain reply means the reply is malformed.
    """
    msg, text = _last_assistant(completion)
    calls = []
    for call in extract_tool_calls(msg, text) or []:
        try:
            calls.append(normalize_call(call))
        except (TypeError, ValueError):
            continue
    return calls, (not calls and is_abstain_reply(text))


def parse_calls(completion: Any) -> list[dict]:
    """The tool calls in a completion, as ``{"name", "arguments"}`` dicts."""
    return parse_decision(completion)[0]


def arguments_valid(arguments: dict | None, schema: dict) -> bool:
    """Whether a call's arguments are a JSON object that validates against `schema`."""
    if arguments is None:
        return False
    validator = schema_validator(schema)
    if validator is None:  # a broken tool schema can't be checked against
        return False
    return bool(validator.is_valid(arguments))


def json_equal(a: Any, b: Any) -> bool:
    """
    Equality of two JSON values: key order doesn't matter and ``1 == 1.0``, but a
    boolean only equals a boolean (``True != 1``) and strings must match exactly.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


@dataclass
class RouterScore:
    """How one routing decision did on each axis. None means the axis doesn't apply."""

    tool_selection: bool
    #: The reply made no call and was the abstain reply.
    abstained: bool
    #: The reply made no call and wasn't the abstain reply.
    malformed: bool
    should_abstain: bool
    #: Calls the reply made, gold calls, and how many gold calls the reply reproduces
    #: (same tool and arguments, each predicted call used at most once).
    calls: int
    gold_calls: int
    matched_calls: int
    #: Calls to offered tools, and how many of them had valid arguments.
    checked_calls: int
    valid_calls: int
    #: Whether the arguments equal the gold ones; only when gold has calls and the
    #: tool selection is right.
    arguments_match: bool | None
    #: Whether a call went to an offered tool outside the gold set or to a tool that
    #: was not offered; only when the reply made a call and some offered tool is
    #: outside the gold set.
    irrelevant_called: bool | None
    #: Calls to tools that were not offered.
    hallucinated_calls: int

    @property
    def abstention_correct(self) -> bool:
        """Abstained on a row whose gold has no call, or made a call on one that has some."""
        return self.abstained if self.should_abstain else self.calls > 0


def _matched_calls(pred: list[dict], gold: list[dict]) -> int:
    """How many gold calls have their own predicted call with the same name and arguments."""
    unused = list(pred)
    matched = 0
    for g in gold:
        for i, p in enumerate(unused):
            if p["name"] == g["name"] and json_equal(p["arguments"], g["arguments"]):
                del unused[i]
                matched += 1
                break
    return matched


def score_decision(
    pred_calls: list[Any], tools: list[Any], gold_calls: list[Any], *, abstained: bool
) -> RouterScore:
    """
    Score a reply against the gold calls for the offered `tools`.

    `pred_calls` and `abstained` are what parse_decision() returns for the reply. A reply
    with calls never counts as abstaining.
    """
    pred = [normalize_call(c) for c in pred_calls]
    gold = [normalize_call(c) for c in gold_calls]
    schemas = {tool_name(t): t["function"]["parameters"] for t in map(normalize_tool, tools)}
    abstained = abstained and not pred
    malformed = not pred and not abstained
    gold_names = Counter(c["name"] for c in gold)
    selection = not malformed and Counter(c["name"] for c in pred) == gold_names
    offered = [c for c in pred if c["name"] in schemas]
    hallucinated = len(pred) - len(offered)
    distractors = set(schemas) - set(gold_names)
    irrelevant = None
    if distractors and pred:
        irrelevant = hallucinated > 0 or any(c["name"] in distractors for c in pred)
    matched = _matched_calls(pred, gold)
    return RouterScore(
        tool_selection=selection,
        abstained=abstained,
        malformed=malformed,
        should_abstain=not gold,
        calls=len(pred),
        gold_calls=len(gold),
        matched_calls=matched,
        checked_calls=len(offered),
        valid_calls=sum(arguments_valid(c["arguments"], schemas[c["name"]]) for c in offered),
        arguments_match=matched == len(gold) if gold and selection else None,
        irrelevant_called=irrelevant,
        hallucinated_calls=hallucinated,
    )


def _mean(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate(scores: list[RouterScore]) -> dict[str, Any]:
    """
    Dataset-level metrics. Each metric is over the decisions it applies to, and
    ``<metric>_n`` says how many those were; a metric with no such decision is None.
    """
    gold_has_calls = [s for s in scores if not s.should_abstain]
    should_abstain = [s for s in scores if s.should_abstain]
    checked = sum(s.checked_calls for s in scores)
    with_args = [s.arguments_match for s in scores if s.arguments_match is not None]
    with_distractors = [not s.irrelevant_called for s in scores if s.irrelevant_called is not None]
    return {
        "n": len(scores),
        "tool_selection_accuracy": _mean([s.tool_selection for s in scores]),
        "tool_selection_accuracy_n": len(scores),
        "argument_validity": (sum(s.valid_calls for s in scores) / checked) if checked else None,
        "argument_validity_n": checked,
        "argument_accuracy": _mean(with_args),
        "argument_accuracy_n": len(with_args),
        "irrelevant_tool_rejection": _mean(with_distractors),
        "irrelevant_tool_rejection_n": len(with_distractors),
        "abstention_accuracy": _mean([s.abstained for s in should_abstain]),
        "abstention_accuracy_n": len(should_abstain),
        "false_abstention_rate": _mean([s.abstained for s in gold_has_calls]),
        "false_abstention_rate_n": len(gold_has_calls),
        "malformed_rate": _mean([s.malformed for s in scores]),
        "malformed_rate_n": len(scores),
        "hallucinated_tool_rate": _mean([s.hallucinated_calls > 0 for s in scores]),
        "hallucinated_tool_rate_n": len(scores),
    }


# ── GRPO reward functions ─────────────────────────────────────────────────────
#
# Each takes TRL's `completions` plus the dataset columns build_router_dataset() writes
# (`router_tools`, `router_gold`: JSON lists, or the lists themselves) and returns one
# float per completion, or None where the axis doesn't apply. TRL's GRPO leaves a None
# out of that completion's reward; AgentTune's combine_rewards, which it uses whenever
# several reward functions are given, counts a None as 0.0.


def _scores(completions, router_tools, router_gold) -> list[RouterScore]:
    scores = []
    for completion, tools, gold in zip(completions, router_tools, router_gold, strict=True):
        calls, abstained = parse_decision(completion)
        scores.append(
            score_decision(
                calls,
                _json_list(tools, "router_tools"),
                _json_list(gold, "router_gold"),
                abstained=abstained,
            )
        )
    return scores


def router_tool_selection_reward(completions, router_tools, router_gold, **kwargs) -> list[float]:
    """1.0 when the calls name exactly the gold tools; on an abstain row, when the reply abstains."""
    return [float(s.tool_selection) for s in _scores(completions, router_tools, router_gold)]


def router_argument_reward(completions, router_tools, router_gold, **kwargs) -> list[float | None]:
    """
    Gold calls reproduced with the same tool and arguments, over the larger of the
    number of calls made and the number of gold calls (so extra calls cost as much as
    missing ones), times the share of calls to offered tools whose arguments validate
    against their schema. None for an abstain row.
    """
    out: list[float | None] = []
    for s in _scores(completions, router_tools, router_gold):
        if s.should_abstain:
            out.append(None)
            continue
        validity = s.valid_calls / s.checked_calls if s.checked_calls else 0.0
        out.append(s.matched_calls / max(s.calls, s.gold_calls) * validity)
    return out


def router_irrelevant_tool_reward(
    completions, router_tools, router_gold, **kwargs
) -> list[float | None]:
    """
    1.0 when no call goes to a distractor or to a tool that wasn't offered.

    None when the row offers no distractor (the same for every completion of the
    prompt), or when the completion made no call. Through combine_rewards the second
    case counts as 0.0, the same as calling a distractor; the abstention reward is what
    separates abstaining from calling.
    """
    return [
        None if s.irrelevant_called is None else float(not s.irrelevant_called)
        for s in _scores(completions, router_tools, router_gold)
    ]


def router_abstention_reward(completions, router_tools, router_gold, **kwargs) -> list[float]:
    """1.0 when the completion abstains on a row whose gold has no call, or makes a call on one that has some."""
    return [float(s.abstention_correct) for s in _scores(completions, router_tools, router_gold)]


ROUTER_REWARDS = {
    "router_tool_selection_reward": router_tool_selection_reward,
    "router_argument_reward": router_argument_reward,
    "router_irrelevant_tool_reward": router_irrelevant_tool_reward,
    "router_abstention_reward": router_abstention_reward,
}
