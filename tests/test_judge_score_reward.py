"""A judge score becomes a [0, 1] reward in every decide reward path; non-finite is 0.0."""

import os
import tempfile
import types

import pytest

from agenttune.decide.audit import AuditWriter
from agenttune.decide.collect_runner import CollectRunner
from agenttune.decide.state import PipelineState, judge_score_reward

CONFIG = {"reward": {"stages": {"judge": {"fn": "judge_score", "weight": 1.0}}}}


def _state(score) -> PipelineState:
    return PipelineState(
        pipeline_id="p1",
        template_id="t",
        template_version="1",
        input_text="x",
        input_hash="h",
        config=CONFIG,
        stage_outputs={"judge": {"overall_score": score}},
    )


def _writer() -> AuditWriter:
    return AuditWriter(os.path.join(tempfile.mkdtemp(), "audit.jsonl"))


def _stage_reward(score):
    state = _state(score)
    return _writer()._compute_reward(
        state, {"id": "judge"}, {"output": state.stage_outputs["judge"]}
    )


def _episode_reward(score):
    return _writer()._compute_episode_reward(_state(score), CONFIG["reward"])


def _collect_reward(score):
    return CollectRunner(types.SimpleNamespace(config={}))._stage_reward(_state(score), "judge")


PATHS = [_stage_reward, _episode_reward, _collect_reward]


@pytest.mark.parametrize("reward", PATHS)
@pytest.mark.parametrize("raw", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_judge_score_earns_nothing(reward, raw):
    assert reward(raw) == 0.0


@pytest.mark.parametrize("reward", PATHS)
@pytest.mark.parametrize("raw,expected", [(8, 0.8), (15, 1.0), (-3, 0.0)])
def test_finite_judge_score_is_scaled_and_clamped(reward, raw, expected):
    assert reward(raw) == pytest.approx(expected)


def test_judge_score_reward_helper():
    assert judge_score_reward(5) == 0.5
    assert judge_score_reward(float("nan")) == 0.0
