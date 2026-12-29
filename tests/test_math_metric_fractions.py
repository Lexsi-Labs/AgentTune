"""MathAccuracyMetric compares a fraction by its value, not by one of its digits."""

import time

import pytest

from agenttune.eval.metrics.math import MathAccuracyMetric


def _accuracy(pred, ref):
    return MathAccuracyMetric().compute([pred], [ref])["math_accuracy"]


@pytest.mark.parametrize(
    "pred,ref",
    [
        (r"\boxed{\frac{1}{2}}", r"\boxed{\frac{1}{3}}"),
        (r"\boxed{\frac{3}{4}}", r"\boxed{\frac{3}{7}}"),
        (r"\boxed{\frac{1}{2}}", r"\boxed{\frac{3}{2}}"),
        (r"\boxed{-\frac{1}{2}}", r"\boxed{\frac{1}{2}}"),
        (r"\boxed{\frac{-1}{2}}", r"\boxed{\frac{-3}{2}}"),
        (r"\boxed{\frac{1.5}{2}}", r"\boxed{\frac{2.5}{2}}"),
        (r"\boxed{1/2}", r"\boxed{3/2}"),
        (r"\boxed{\frac{1}{2}\text{ cup}}", r"\boxed{\frac{3}{2}\text{ cup}}"),
        ("<SOLUTION>1/2</SOLUTION>", "<SOLUTION>3/2</SOLUTION>"),
        ("1/2", "2"),
    ],
)
def test_different_fractions_do_not_match(pred, ref):
    assert _accuracy(pred, ref) == 0.0


@pytest.mark.parametrize(
    "pred,ref",
    [
        (r"\boxed{\frac{1}{2}}", r"\boxed{\frac{1}{2}}"),
        (r"\boxed{\dfrac{1}{2}}", r"\boxed{\tfrac{2}{4}}"),
        (r"\boxed{\frac{1}{2}}", "0.5"),
        (r"\boxed{\frac{1.5}{2}}", "0.75"),
        (r"\boxed{\frac{1,000}{2}}", "500"),
        (r"\boxed{1,000/2}", "500"),
        (r"\boxed{1/2}", "0.5"),
        (r"\boxed{1/2}", "1/2"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"The answer is \boxed{ \frac{3}{4} }", "#### 0.75"),
        ("<SOLUTION>3/4</SOLUTION>", "0.75"),
    ],
)
def test_equal_fractions_match(pred, ref):
    assert _accuracy(pred, ref) == 1.0


@pytest.mark.parametrize(
    "pred,ref",
    [
        (r"The answer is \boxed{42}", "42"),
        (r"\boxed{1,000}", "1000"),
        (r"\boxed{18 \text{ dollars}}", "#### 18"),
        (r"\boxed{\text{5 apples}}", "5"),
        (r"\boxed{\text{5 apples}}. It took 3 days", "5"),
        (r"\boxed{\frac{1}{2} \text{ or } 0.5}", "0.5"),
        ("<SOLUTION>He eats 3/4 of 20, which is 15</SOLUTION>", "15"),
    ],
)
def test_other_answers_keep_their_last_number(pred, ref):
    assert _accuracy(pred, ref) == 1.0


def test_zero_denominator_has_no_value():
    assert MathAccuracyMetric()._extract_answer(r"\boxed{\frac{1}{0}}") == r"\frac{1}{0}"


@pytest.mark.parametrize(
    "pred,ref",
    [
        (r"\boxed{\frac{\pi}{2}}", r"\boxed{\frac{3\pi}{2}}"),
        (r"\boxed{\frac{\sqrt{3}}{2}}", r"\boxed{\frac{\sqrt{2}}{2}}"),
        (r"\boxed{\frac{\sqrt{2}}{3}}", r"\boxed{\frac{\sqrt{5}}{3}}"),
        (r"\boxed{\frac{1}{0}}", r"\boxed{\frac{5}{0}}"),
        (r"\boxed{\frac{\sqrt{3}}{2}}", r"\boxed{\frac{\sqrt{3}}{4}}"),
        (r"\boxed{\frac{x}{2}}", r"\boxed{\frac{y}{2}}"),
        (r"\boxed{3\frac{1}{2}}", r"\boxed{4\frac{1}{2}}"),
        (r"\boxed{\frac{1}{0}}", "0"),
        (r"\boxed{\frac{\pi}{2}}", "2"),
        (r"\boxed{\frac{\pi}{2}}", r"\frac{3\pi}{2}"),
        (r"The answer is \frac{\pi}{2}", r"\frac{3\pi}{2}"),
    ],
)
def test_different_symbolic_fractions_do_not_match(pred, ref):
    assert _accuracy(pred, ref) == 0.0


@pytest.mark.parametrize(
    "pred,ref",
    [
        (r"\boxed{\frac{\pi}{2}}", r"\boxed{\frac{\pi}{2}}"),
        (r"\boxed{\frac{\sqrt{3}}{2}}", r"\boxed{ \frac{\sqrt{3}}{2} }"),
        (r"\boxed{\dfrac{\pi}{2}}", r"\boxed{\frac{\pi}{2}}"),
        (r"\boxed{\frac{\pi}{2}}", r"\frac{\pi}{2}"),
        (r"The answer is $\frac{\pi}{2}$.", r"\frac{\pi}{2}"),
        (r"\boxed{3\frac{1}{2}}", r"\boxed{3\frac{1}{2}}"),
        (r"The answer is \frac{3}{4}", "0.75"),
    ],
)
def test_equal_symbolic_fractions_match(pred, ref):
    assert _accuracy(pred, ref) == 1.0


@pytest.mark.parametrize("pred,ref", [("no answer here", "none here either"), ("nan", "nan")])
def test_two_empty_answers_do_not_match(pred, ref):
    assert _accuracy(pred, ref) == 0.0


def test_nested_braces_stay_inside_the_box():
    text = r"The answer is 5, so \boxed{\frac{\sqrt{2}}{3}}"
    assert MathAccuracyMetric()._extract_answer(text) == r"\frac{\sqrt{2}}{3}"


def test_long_digit_run_stays_fast():
    start = time.perf_counter()
    assert MathAccuracyMetric()._extract_answer("<SOLUTION>" + "1" * 200_000) != ""
    assert time.perf_counter() - start < 1.0
