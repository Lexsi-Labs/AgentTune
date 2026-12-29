"""generate_scenarios end to end on a stub rollout engine (no network, no GPU)."""

import json

from agenttune.scenarios.generator import generate_scenarios


class _StubEngine:
    def generate(self, prompts, tools, gen_cfg):
        scenarios = [{"task": f"task {i}", "difficulty": 1 + i % 5} for i in range(4)]
        return {"completions": [json.dumps({"scenarios": scenarios})]}


def _search(query: str) -> str:
    """Search for something."""
    return query


def test_generate_scenarios_with_preview():
    # Regression: print_difficulty_distribution()/preview() called logger.info() with no
    # message, so every generate_scenarios() call ended in a TypeError.
    out = generate_scenarios(
        [_search],
        rollout_engine=_StubEngine(),
        num_scenarios=4,
        show_preview=True,
        local_gen_kwargs={},
    )
    assert len(out) == 4
    assert out.tasks() == [f"task {i}" for i in range(4)]
