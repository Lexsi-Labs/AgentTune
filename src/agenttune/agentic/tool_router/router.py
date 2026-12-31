"""Running, evaluating, saving and reloading a trained tool router."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .prompting import (
    ABSTAIN_REPLY,
    DEFAULT_SYSTEM_PROMPT,
    is_abstain_reply,
    render_messages,
    split_prompt,
)
from .schema import _json_list, normalize_tool
from .scoring import aggregate, parse_decision, score_decision

CARD_NAME = "router_card.json"
CARD_VERSION = 1


@dataclass
class RouteDecision:
    """
    The router's decision: the calls to make and its raw reply.

    No calls means the router either abstained (it gave the abstain reply) or gave a
    malformed reply (anything else: empty, cut off, a call that couldn't be parsed).
    """

    calls: list[dict] = field(default_factory=list)
    text: str = ""
    latency_ms: float = 0.0

    @property
    def abstained(self) -> bool:
        """The router made no call and said no tool applies."""
        return not self.calls and is_abstain_reply(self.text)

    @property
    def malformed(self) -> bool:
        """The router made no call and didn't give the abstain reply."""
        return not self.calls and not self.abstained


def _generate(model, tokenizer, messages: list[dict], max_new_tokens: int) -> tuple[str, float]:
    """Greedy reply to `messages`, and the time it took in milliseconds."""
    import torch

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    start = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id
        )
    elapsed = (time.perf_counter() - start) * 1000.0
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return text, elapsed


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):  # numpy / torch scalars
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


class ToolRouter:
    """
    A causal LM that routes requests to tools, with the system prompt it was trained
    on. Making one puts the model in eval mode.
    """

    def __init__(
        self,
        model,
        tokenizer,
        system_prompt: str | None = None,
        max_new_tokens: int = 256,
        card: dict | None = None,
    ):
        self.model = model.eval() if hasattr(model, "eval") else model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.max_new_tokens = max_new_tokens
        self.card = card or {}

    def route(self, query: str | list[dict], tools: list[Any]) -> RouteDecision:
        """Decide which of `tools` to call for `query`, with what arguments, or none."""
        tools = [normalize_tool(t) for t in tools]
        text, ms = _generate(
            self.model,
            self.tokenizer,
            render_messages(query, tools, self.system_prompt),
            self.max_new_tokens,
        )
        return RouteDecision(calls=parse_decision(text)[0], text=text, latency_ms=ms)

    def evaluate(self, rows, return_decisions: bool = False) -> dict[str, Any]:
        """
        Score the router on rows from build_router_rows() / build_router_dataset().

        Each row's query is routed with route(), that is with this router's system
        prompt, so the metrics describe what route() does. Returns aggregate()'s metrics
        plus ``latency_ms_p50`` / ``latency_ms_p95``: the wall time of one greedy
        decision, one row at a time, on this machine.
        """
        scores, latencies, decisions = [], [], []
        for row in rows:
            tools = _json_list(row["router_tools"], "router_tools")
            gold = _json_list(row["router_gold"], "router_gold")
            decision = self.route(split_prompt(row["prompt"])[1], tools)
            scores.append(score_decision(decision.calls, tools, gold, abstained=decision.abstained))
            latencies.append(decision.latency_ms)
            if return_decisions:
                decisions.append(decision)
        metrics = aggregate(scores)
        metrics["latency_ms_p50"] = _percentile(latencies, 50)
        metrics["latency_ms_p95"] = _percentile(latencies, 95)
        if return_decisions:
            metrics["decisions"] = decisions
        return metrics

    def save(self, path: str | Path, mode: str = "full", metrics: dict | None = None) -> Path:
        """
        Save the router to `path` with a ``router_card.json``.

        ``mode="lora"`` saves only the adapter of a PEFT model; reloading it needs the
        base model the card names. ``mode="full"`` saves the whole model, merging a PEFT
        adapter into it first (this merges the in-memory model too).
        """
        if mode not in ("lora", "full"):
            raise ValueError(f"mode must be 'lora' or 'full', got {mode!r}")
        model = self.model
        is_peft = hasattr(model, "peft_config")
        base_model = None
        if mode == "lora":
            if not is_peft:
                raise ValueError("mode='lora' needs a PEFT model; use mode='full'.")
            base_model = next(iter(model.peft_config.values())).base_model_name_or_path
            if not base_model:
                raise ValueError(
                    "The adapter doesn't record its base model (it was built from a config, "
                    "not loaded with from_pretrained), so a 'lora' save couldn't be reloaded; "
                    "use mode='full'."
                )
        card = {
            "card_version": CARD_VERSION,
            "mode": mode,
            "base_model": base_model,
            "system_prompt": self.system_prompt,
            "abstain_reply": ABSTAIN_REPLY,
            "call_format": "tool_call_tags",
            "max_new_tokens": self.max_new_tokens,
            "metrics": {k: v for k, v in (metrics or {}).items() if k != "decisions"},
        }
        card_text = json.dumps(card, indent=2, default=_json_default)  # fail before writing
        if mode == "full" and is_peft:
            model = self.model = model.merge_and_unload()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / CARD_NAME).write_text(card_text)
        self.card = json.loads(card_text)
        return path

    @classmethod
    def from_pretrained(cls, path: str | Path, **model_kwargs) -> ToolRouter:
        """Load a router that save() wrote. `model_kwargs` go to the model's from_pretrained()."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(path)
        card_file = path / CARD_NAME
        if not card_file.exists():
            raise FileNotFoundError(
                f"No {CARD_NAME} in {path}; was it saved with ToolRouter.save()?"
            )
        card = json.loads(card_file.read_text())
        if card.get("mode") == "lora":
            from peft import AutoPeftModelForCausalLM

            model = AutoPeftModelForCausalLM.from_pretrained(path, **model_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(path, **model_kwargs)
        tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=model_kwargs.get("trust_remote_code", False)
        )
        return cls(
            model,
            tokenizer,
            system_prompt=card.get("system_prompt"),
            max_new_tokens=card.get("max_new_tokens", 256),
            card=card,
        )
