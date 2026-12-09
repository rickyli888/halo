"""Rollouts without a model: the model turn parsed off Inkling 2's chat format, fixed batches and their seeds, resumed
writes, and the dry run's replay generator."""

import pytest

from scripts.constraint_following import cli, rollouts
from scripts.constraint_following.constraints import NoCommas
from scripts.constraint_following.rollouts import Completion
from scripts.constraint_following.tasks import Task


def _task(task_id: str, prompt: str = "Summarize.") -> Task:
    return Task(
        task_id=task_id,
        split="eval",
        seed=0,
        document_id="doc",
        url="https://example.org/a",
        source="govuk_news",
        genre="news",
        verb="summarize",
        layout="task_first",
        constraints=(NoCommas(),),
        document="The council approved the budget.",
        prompt=prompt,
    )


@pytest.mark.parametrize(
    ("decoded", "parsed"),
    [
        (
            "<|message_model|><|content_text|>An answer.<|end_message|><|content_model_end_sampling|>",
            ("An answer.", None),
        ),
        (
            "<|message_model|><|content_thinking|>Plan it.<|end_message|>"
            "<|message_model|><|content_text|>An answer.<|end_message|><|content_model_end_sampling|>",
            ("An answer.", "Plan it."),
        ),
        ("<|message_model|><|content_thinking|>Still planning", (None, "Still planning")),
        ("Plain text with no block.<|endoftext|>", ("Plain text with no block.", None)),
    ],
)
def test_parse_model_turn(decoded, parsed):
    assert rollouts.parse_model_turn(decoded) == parsed


def test_batches_are_cut_before_done_keys_are_skipped():
    tasks = [_task("a"), _task("b"), _task("c")]
    batches = rollouts.plan_batches(tasks, samples=2, batch_size=4, done={("a", 0), ("a", 1), ("b", 0), ("b", 1)})
    assert [[(task.task_id, sample) for task, sample in batch] for batch in batches] == [[("c", 0), ("c", 1)]]


def test_a_partly_done_batch_is_planned_whole_with_its_seed_unchanged():
    tasks = [_task("a"), _task("b")]
    fresh = rollouts.plan_batches(tasks, samples=1, batch_size=2, done=set())
    resumed = rollouts.plan_batches(tasks, samples=1, batch_size=2, done={("a", 0)})
    assert (resumed == fresh, rollouts.batch_seed(0, resumed[0]) == rollouts.batch_seed(0, fresh[0])) == (True, True)


def test_the_batch_seed_follows_the_run_seed():
    batch = [(_task("a"), 0)]
    assert rollouts.batch_seed(0, batch) != rollouts.batch_seed(1, batch)


def _counting_generator(calls):
    def generate(prompts, seed):
        calls.append((len(prompts), seed))
        return [
            Completion(response=f"answer {index}", reasoning=None, finish_reason="stop", completion_tokens=2)
            for index in range(len(prompts))
        ]

    return generate


def test_a_rerun_writes_only_the_missing_rows(tmp_path):
    out = tmp_path / "rollouts.jsonl"
    calls = []
    tasks = [_task("a"), _task("b"), _task("c")]
    common = {"samples": 2, "batch_size": 4, "seed": 7, "model_label": "m"}
    first = rollouts.write_rollouts(tasks[:2], out, _counting_generator(calls), **common)
    second = rollouts.write_rollouts(tasks, out, _counting_generator(calls), **common)
    rows = cli.read_jsonl(out)
    assert (first, second, [len_seed[0] for len_seed in calls]) == (4, 2, [4, 2])
    assert sorted((row["task_id"], row["sample"]) for row in rows) == [
        (task_id, sample) for task_id in "abc" for sample in range(2)
    ]
    assert {row["model"] for row in rows} == {"m"}
    assert rows[0]["seed"] == calls[0][1]


def test_the_replay_generator_answers_a_sample_prompt_with_its_sample_answer():
    (row, *_) = cli.read_jsonl(cli.SAMPLE_SFT_ROWS)
    (completion,) = rollouts.replay_generator([row["prompt"][:1]], seed=0)
    assert (completion.response, completion.finish_reason) == (row["prompt"][-1]["content"], "stop")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
