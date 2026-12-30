"""reward_correct_answer reads a gold answer written with thousands separators."""

import pytest

from agenttune.agentic.rewards.builtin_rewards.sql import reward_correct_answer


@pytest.mark.parametrize(
    "gold,text",
    [
        ("1,234", "the total is 1,234"),
        ("1,234", "the total is 1234"),
        ("1,234.50", "the total is 1234.5"),
        ("1,000,000", "the total is 1,000,000 rows"),
        ("-1,234", "the total is -1,234"),
    ],
)
def test_gold_with_thousands_separators_matches_the_same_number(gold, text):
    assert reward_correct_answer([text], answer=[gold]) == [1.5]


@pytest.mark.parametrize(
    "gold,text",
    [
        ("1,234", "the total is 1,999"),
        ("1,234", "the total is 234"),
    ],
)
def test_gold_with_thousands_separators_rejects_other_numbers(gold, text):
    assert reward_correct_answer([text], answer=[gold]) == [0.0]


def test_comma_list_gold_is_still_compared_as_text():
    assert reward_correct_answer(["10,20"], answer=["10,20"]) == [1.5]
    assert reward_correct_answer(["10,21"], answer=["10,20"]) == [0.0]
