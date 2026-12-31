"""Supervised warm start for a tool router."""

from __future__ import annotations

import logging
from typing import Any

from .prompting import split_prompt
from .router import ToolRouter

logger = logging.getLogger(__name__)


def train_router_sft(
    model,
    tokenizer,
    train_dataset,
    output_dir: str,
    *,
    peft_config: Any = None,
    system_prompt: str | None = None,
    **sft_args,
) -> ToolRouter:
    """
    Fine-tune `model` on the gold replies of build_router_dataset() rows with TRL's
    SFTTrainer, computing the loss on the reply only.

    - `peft_config` (e.g. a ``peft.LoraConfig``) trains an adapter instead of the whole
      model.
    - `sft_args` go to ``trl.SFTConfig`` (``max_steps``, ``learning_rate``, ...).
      ``max_length`` defaults to None (no truncation) rather than TRL's 1024, since a
      router prompt carries every tool's schema and TRL truncates from the end, which
      is where the reply is.
    - The returned router prompts with the system prompt the dataset was built with
      (read from its first row), unless `system_prompt` is given.

    For a second stage, train the result with GRPO and the router rewards, e.g.
    ``create_agentic_trainer("grpo", reward_funcs=list(ROUTER_REWARDS), ...)``.
    """
    from trl import SFTConfig, SFTTrainer

    dataset_prompt = split_prompt(train_dataset[0]["prompt"])[0] if len(train_dataset) else None
    if system_prompt is None:
        system_prompt = dataset_prompt
    elif dataset_prompt is not None and dataset_prompt != system_prompt:
        logger.warning(
            "system_prompt differs from the one the dataset was built with; the router "
            "will prompt differently from how it was trained."
        )
    sft_args.setdefault("completion_only_loss", True)
    sft_args.setdefault("max_length", None)
    columns = [c for c in train_dataset.column_names if c not in ("prompt", "completion")]
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(output_dir=output_dir, **sft_args),
        train_dataset=train_dataset.remove_columns(columns),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    return ToolRouter(trainer.model, tokenizer, system_prompt=system_prompt)
