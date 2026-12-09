"""The general panel's answer extraction: the last ``Answer:`` line decides GSM8K and MMLU rows."""

import pytest

from scripts.constraint_following.general_panel import is_correct_letter, is_correct_number, score_panel


@pytest.mark.parametrize(
    ("response", "expected", "correct"),
    [
        ("Half of 36 is 18.\nAnswer: 18", "18", True),
        ("Answer: 1,250 dollars", "1250", True),
        ("Answer: 17\nWait, recheck.\nAnswer: **18**", "18", True),
        ("The answer is 18.", "18", False),
        (None, "18", False),
    ],
)
def test_a_gsm8k_reply_is_correct_when_its_last_answer_line_holds_the_number(response, expected, correct):
    assert is_correct_number(response, expected) is correct


@pytest.mark.parametrize(
    ("response", "correct"), [("Answer: C", True), ("Answer: (c) the third", True), ("Answer: B", False), ("C", False)]
)
def test_an_mmlu_reply_is_correct_when_its_last_answer_line_starts_with_the_letter(response, correct):
    assert is_correct_letter(response, "C") is correct


def test_the_panel_scores_each_set_as_a_share_of_its_rows():
    panel = [
        {"id": "g1", "set": "gsm8k", "answer": "4"},
        {"id": "g2", "set": "gsm8k", "answer": "5"},
        {"id": "m1", "set": "mmlu", "answer": "A"},
    ]
    assert score_panel(panel, {"g1": "Answer: 4", "g2": "Answer: 6", "m1": "Answer: A"}) == {"gsm8k": 0.5, "mmlu": 1.0}
