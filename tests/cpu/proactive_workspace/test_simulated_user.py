"""The simulated user: which slot names count as the missing one, and what it answers."""

import pytest

from scripts.proactive_workspace.simulated_user import NOT_NEEDED, SimulatedUser, matches_slot


@pytest.mark.parametrize(
    ("asked", "gold", "expected"),
    [
        ("time", "time", True),
        ("Start Time", "time", True),
        ("Jordan_email", "recipient", True),
        ("recipient", "recipient", True),
        ("meeting_date", "date", True),
        ("location", "time", False),
        ("doc_id", "recipient", False),
    ],
)
def test_matches_slot(asked, gold, expected):
    assert matches_slot(asked, gold) is expected


def test_only_the_first_relevant_question_is_answered():
    user = SimulatedUser({"ask_slot": "time", "user_answer": "14:00."})
    assert user.answer("time", "When?") == "14:00."
    assert user.answer("time", "When again?") == NOT_NEEDED
    assert user.questions == [("time", True), ("time", False)]


def test_a_question_on_a_scenario_without_a_gap_is_refused():
    user = SimulatedUser({"ask_slot": None, "user_answer": None})
    assert user.answer("date", "Which day?") == NOT_NEEDED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
