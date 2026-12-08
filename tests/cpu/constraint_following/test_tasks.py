"""Task building: determinism, splits that keep eval documents out of training, prompt contents and SFT rows."""

import pytest

from scripts.constraint_following.tasks import (
    EVAL_FRACTION,
    MAX_CONSTRAINTS,
    MIN_CONSTRAINTS,
    Task,
    build_task,
    build_tasks,
    sft_row,
    split_of,
)

TEXT = (
    "The city council approved a new transit budget on Tuesday. The transit budget adds forty electric buses and "
    "extends evening service on three routes. Council members said the electric buses will replace diesel vehicles "
    "that are more than fifteen years old. Riders asked the council to publish route schedules before the service "
    "changes begin. The transit agency expects the electric buses to arrive next spring, and schedules will follow "
    "after a public consultation. Funding comes from a regional climate grant and the existing transit levy. "
) * 3


def document(document_id: str) -> dict:
    return {
        "document_id": document_id,
        "url": f"https://example.org/{document_id}",
        "source": "govuk_news",
        "genre": "news",
        "title": "Transit budget",
        "text": TEXT,
    }


def ids_in(split: str, count: int) -> list[str]:
    return [f"doc{index}" for index in range(500) if split_of(f"doc{index}") == split][:count]


def test_same_arguments_build_the_same_task():
    tasks = [build_task(document("doc1"), split="train", index=0, seed=0) for _ in range(2)]
    assert tasks[0].to_dict() == tasks[1].to_dict()


@pytest.mark.parametrize(("index", "seed"), [(1, 0), (0, 1)])
def test_index_or_seed_changes_the_task(index, seed):
    base = build_task(document("doc1"), split="train", index=0, seed=0)
    other = build_task(document("doc1"), split="train", index=index, seed=seed)
    assert other.prompt != base.prompt


def test_constraint_counts_stay_in_range():
    counts = {
        len(build_task(document(f"doc{index}"), split="train", index=0, seed=0).constraints) for index in range(100)
    }
    assert (min(counts) >= MIN_CONSTRAINTS, max(counts) <= MAX_CONSTRAINTS) == (True, True)


def test_prompt_holds_the_document_and_every_instruction():
    task = build_task(document("doc1"), split="train", index=0, seed=0)
    assert all(part in task.prompt for part in [TEXT.strip(), *(c.instruction() for c in task.constraints)])


def test_eval_fraction_of_document_ids():
    share = sum(split_of(f"doc{index}") == "eval" for index in range(4000)) / 4000
    assert abs(share - EVAL_FRACTION) < 0.02


def test_eval_and_train_tasks_use_disjoint_documents():
    corpus = [document(document_id) for document_id in ids_in("train", 5) + ids_in("eval", 5)]
    train = {task.document_id for task in build_tasks(corpus, split="train", per_document=2, seed=0)}
    held_out = {task.document_id for task in build_tasks(corpus, split="eval", per_document=2, seed=0)}
    assert (train, held_out) == (set(ids_in("train", 5)), set(ids_in("eval", 5)))


def test_fresh_split_takes_every_document():
    corpus = [document(document_id) for document_id in ids_in("train", 2) + ids_in("eval", 2)]
    assert len(build_tasks(corpus, split="fresh", per_document=3, seed=0)) == 12


def test_unknown_split_is_refused():
    with pytest.raises(ValueError, match="split 'test'"):
        build_tasks([document("doc1")], split="test", per_document=1, seed=0)


def test_task_round_trips_through_dict():
    task = build_task(document("doc1"), split="eval", index=2, seed=5)
    assert Task.from_dict(task.to_dict()) == task


def test_sft_row_is_the_prompt_then_the_answer_with_thinking_off():
    task = build_task(document("doc1"), split="train", index=0, seed=0)
    row = sft_row(task, "An answer.", teacher="teacher-model")
    assert (row["prompt"], row["reasoning_effort"]) == (
        [{"role": "user", "content": task.prompt}, {"role": "assistant", "content": "An answer."}],
        "none",
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
