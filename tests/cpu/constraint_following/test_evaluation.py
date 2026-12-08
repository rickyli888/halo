"""Scoring: per-constraint verdicts, IFEval's four accuracies, the GRPO reward, the judge seat and the score table."""

import pytest

from scripts.constraint_following.constraints import BulletList, Lowercase, NoCommas, WordCount
from scripts.constraint_following.evaluation import (
    accuracy_by_kind,
    constraint_reward,
    format_table,
    score_response,
    summarize,
)
from scripts.constraint_following.tasks import Task


def task(task_id: str, constraints: tuple) -> Task:
    return Task(
        task_id=task_id,
        split="eval",
        seed=0,
        document_id="doc",
        url="https://example.org/doc",
        source="govuk_news",
        genre="news",
        verb="summarize",
        layout="task_first",
        constraints=constraints,
        document="The council approved the budget.",
        prompt="Summarize.",
    )


TWO_RULES = task("a", (NoCommas(), Lowercase()))
BULLETS = task("b", (BulletList(count=2), WordCount(minimum=0, maximum=6)))


def test_response_verdicts_strict_and_loose():
    score = score_response(BULLETS, "Here you go:\n- the budget passed\n- buses come")
    assert (score.strict, score.loose) == ((True, False), (True, True))


def test_missing_response_fails_every_constraint():
    score = score_response(TWO_RULES, None)
    assert (score.strict, score.loose, score.answered) == ((False, False), (False, False), False)


def test_judge_scores_the_document_and_response():
    seen = []

    def judge(document, response):
        seen.append((document, response))
        return 0.75

    score = score_response(TWO_RULES, "the budget passed.", judge)
    assert (score.faithfulness, seen) == (0.75, [("The council approved the budget.", "the budget passed.")])


@pytest.mark.parametrize(
    ("response", "reward"), [("the budget passed.", 1.0), ("The budget passed.", 0.5), ("The budget, passed.", 0.0)]
)
def test_constraint_reward_is_the_strict_pass_fraction(response, reward):
    assert constraint_reward(TWO_RULES, response) == reward


def test_summary_accuracies():
    scores = [
        score_response(TWO_RULES, "the budget passed."),
        score_response(BULLETS, "Here you go:\n- the budget passed\n- buses come"),
    ]
    assert summarize(scores) == {
        "prompt_strict": 0.5,
        "prompt_loose": 1.0,
        "instruction_strict": 0.75,
        "instruction_loose": 1.0,
        "faithfulness": None,
    }


def test_accuracy_by_kind_pools_instructions():
    scores = [score_response(TWO_RULES, "the budget passed."), score_response(TWO_RULES, "The budget passed.")]
    assert accuracy_by_kind(scores) == {"lowercase": (2, 0.5, 0.5), "no_commas": (2, 1.0, 1.0)}


def test_table_has_a_row_per_run_and_a_mean_row():
    runs = {
        "seed0": [score_response(TWO_RULES, "the budget passed.")],
        "seed1": [score_response(TWO_RULES, "The budget passed.")],
    }
    rows = [line.split()[0] for line in format_table(runs).splitlines()[2:]]
    assert rows == ["seed0", "seed1", "mean"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
