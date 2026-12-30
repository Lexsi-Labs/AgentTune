"""MathAccuracyMetric takes the last conclusion, like its LaTeX and equation patterns."""

import time

import pytest

from agenttune.eval.metrics.math import MathAccuracyMetric


def _accuracy(pred, ref):
    return MathAccuracyMetric().compute([pred], [ref])["math_accuracy"]


@pytest.mark.parametrize(
    "pred,ref",
    [
        ("So the total is 16 eggs. She sells 9 of them. Therefore, she makes $18", "#### 18"),
        ("The total is 16. Then the answer is 18", "18"),
        ("So the result is 3. Wait, let me recheck. So the result is 7", "7"),
        ("Janet makes 5 every day. Bob makes 9 every week.", "9"),
        ("It takes 2 bolts for the frame. It takes 3 bolts for the base.", "3"),
        ("So the total is 16 eggs. The answer is 18", "18"),
        ("So the total is 16 eggs.\nThe final answer is 18", "18"),
        ("Total is 5. So each is 2. Answer: 18", "18"),
    ],
)
def test_later_conclusion_replaces_earlier_one(pred, ref):
    assert _accuracy(pred, ref) == 1.0


def test_intermediate_value_is_not_the_answer():
    pred = "So the total is 18 eggs. Half are sold. Therefore, she makes $9"
    assert _accuracy(pred, "#### 18") == 0.0


@pytest.mark.parametrize(
    "pred,ref",
    [
        ("Therefore, Janet makes $18", "18"),
        ("The answer is 1,000", "1000"),
        ("THE ANSWER IS 18, not 5", "18"),
        ("#### 72", "#### 72"),
    ],
)
def test_single_conclusion_is_unchanged(pred, ref):
    assert _accuracy(pred, ref) == 1.0


@pytest.mark.parametrize(
    "pred",
    [
        "Therefore, Janet makes $18. It takes 3 units of time.",
        "Thus the total is 18 and she earns 5 per day.",
    ],
)
def test_loose_pattern_does_not_override_explicit_conclusion(pred):
    assert _accuracy(pred, "18") == 1.0


def test_conclusion_drops_thousands_separators():
    assert MathAccuracyMetric()._extract_answer("The answer is 1,000") == "1000"


def test_long_prose_without_numbers_stays_fast():
    prose = "So the kid went for a very long walk around town " * 4000
    start = time.perf_counter()
    assert MathAccuracyMetric()._extract_answer(prose) == ""
    assert time.perf_counter() - start < 3.0
