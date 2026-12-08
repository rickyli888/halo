"""The pipeline's command line end to end on files: build, score (both answer formats) and SFT acceptance."""

import json

import pytest

from scripts.constraint_following import cli
from scripts.constraint_following.constraints import Lowercase, NoCommas
from scripts.constraint_following.tasks import Task, split_of

TEXT = (
    "The city council approved a new transit budget on Tuesday. The transit budget adds forty electric buses and "
    "extends evening service on three routes. Council members said the electric buses will replace diesel vehicles "
    "that are more than fifteen years old. "
) * 4


@pytest.fixture
def tasks_file(tmp_path):
    document_id = next(f"doc{index}" for index in range(100) if split_of(f"doc{index}") == "eval")
    document = {
        "document_id": document_id,
        "url": "https://example.org/a",
        "source": "govuk_news",
        "genre": "news",
        "license": "OGL-UK-3.0",
        "title": "Transit budget",
        "published_at": None,
        "fetched_at": "2026-12-08T10:00:00+00:00",
        "word_count": len(TEXT.split()),
        "text": TEXT,
    }
    documents_path = tmp_path / "documents.jsonl"
    cli.write_jsonl(documents_path, [document])
    out = tmp_path / "eval.jsonl"
    cli.main(
        ["build", "--documents", str(documents_path), "--split", "eval", "--per_document", "2", "--out", str(out)]
    )
    return out


def test_build_writes_the_requested_tasks(tasks_file):
    assert [row["task_id"].rsplit("-", 1)[1] for row in cli.read_jsonl(tasks_file)] == ["0", "1"]


def test_score_reads_both_answer_formats_alike(tasks_file, tmp_path):
    task_ids = [row["task_id"] for row in cli.read_jsonl(tasks_file)]
    plain = tmp_path / "plain.jsonl"
    batched = tmp_path / "batched.jsonl"
    cli.write_jsonl(plain, [{"task_id": task_id, "response": "the budget passed."} for task_id in task_ids])
    cli.write_jsonl(
        batched,
        [
            {"id": task_id, "conversation": [{"role": "assistant", "content": "the budget passed."}]}
            for task_id in task_ids
        ],
    )
    summary = tmp_path / "summary.jsonl"
    cli.main(["score", "--tasks", str(tasks_file), "--outputs", str(plain), str(batched), "--json", str(summary)])
    rows = cli.read_jsonl(summary)
    assert ([row["run"] for row in rows], rows[0] | {"run": None} == rows[1] | {"run": None}) == (
        ["plain", "batched"],
        True,
    )


def rule_task(task_id: str) -> Task:
    return Task(
        task_id=task_id,
        split="train",
        seed=0,
        document_id="doc",
        url="https://example.org/a",
        source="govuk_news",
        genre="news",
        verb="summarize",
        layout="task_first",
        constraints=(Lowercase(), NoCommas()),
        document=TEXT,
        prompt="Summarize.",
    )


def test_sft_keeps_the_first_answer_meeting_every_constraint(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "sft.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("passes").to_dict(), rule_task("fails").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "passes", "response": "The budget, passed."},
            {"task_id": "passes", "response": "the budget passed."},
            {"task_id": "passes", "response": "the buses arrive."},
            {"task_id": "fails", "response": "The budget passed."},
        ],
    )
    cli.main(["sft", "--tasks", str(tasks_path), "--answers", str(answers), "--teacher", "t", "--out", str(out)])
    assert [(row["task_id"], row["prompt"][-1]["content"]) for row in cli.read_jsonl(out)] == [
        ("passes", "the budget passed.")
    ]


def test_grpo_groups_carry_rewards_and_drop_uniform_groups(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "grpo.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("mixed").to_dict(), rule_task("uniform").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "mixed", "response": "the budget passed."},
            {"task_id": "mixed", "response": "The budget, passed."},
            {"task_id": "mixed", "response": "The budget passed."},
            {"task_id": "uniform", "response": "the budget passed."},
            {"task_id": "uniform", "response": "the buses arrive."},
        ],
    )
    cli.main(["grpo", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out)])
    (row,) = cli.read_jsonl(out)
    assert (row["task_id"], row["prompt"], row["completions"][1], row["rewards"]) == (
        "mixed",
        [{"role": "user", "content": "Summarize."}],
        [{"role": "assistant", "content": "The budget, passed."}],
        [1.0, 0.0, 0.5],
    )


def test_missing_answers_are_scored_as_failures(tasks_file, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    summary = tmp_path / "summary.jsonl"
    cli.main(["score", "--tasks", str(tasks_file), "--outputs", str(empty), "--json", str(summary)])
    row = json.loads(summary.read_text())
    assert (row["prompt_strict"], row["instruction_loose"]) == (0.0, 0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
