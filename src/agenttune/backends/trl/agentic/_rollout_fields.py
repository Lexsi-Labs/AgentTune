"""The part of a rollout's output that goes to the reward functions."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Rollout output the trainer consumes itself.
TRAINER_ONLY_KEYS = frozenset({"prompt_ids", "completion_ids", "logprobs", "env_mask"})


def reward_fields(output: dict[str, Any], n: int) -> dict[str, list]:
    """Reward-function kwargs from a rollout's output, one entry per completion.

    TRL's GRPOTrainer passes every key of a rollout_func's output except the token ids,
    log-probs and `env_mask` to the reward functions (`conversations`, `tool_call_counts`,
    `sql_tools`, `trajectories`, ...): a list gives one value per completion, any other
    value is the same for all of them. RLOO and PPO have no rollout_func of their own, so
    they call this to pass the same fields. A non-empty list of another length can't be
    matched to the completions and is left out, with a warning; an empty list is treated
    as absent.
    """
    fields: dict[str, list] = {}
    mismatched = []
    for key, value in output.items():
        if key in TRAINER_ONLY_KEYS:
            continue
        if not isinstance(value, list):
            fields[key] = [value] * n
        elif len(value) == n:
            fields[key] = value
        elif value:
            mismatched.append(key)
    if mismatched:
        logger.warning(
            "Rollout fields %s do not have one entry per completion (%d); "
            "not passed to the reward functions.",
            sorted(mismatched),
            n,
        )
    return fields
