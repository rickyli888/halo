"""The pipeline's command line end to end on files: build, generate from the recorded fixture, score (both answer
formats, with judgments), SFT acceptance and GRPO groups, with and without faithfulness judgments."""

import hashlib
import io
import json
import urllib.error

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


def test_sft_shortest_takes_the_shortest_passing_answer_at_the_sampled_effort_with_its_reasoning(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "sft.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("t").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "t", "response": "the budget passed today.", "reasoning": "long"},
            {"task_id": "t", "response": "the budget passed.", "reasoning": "short"},
            {"task_id": "t", "response": "The budget."},
        ],
    )
    argv = ["sft", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out), "--shortest"]
    cli.main([*argv, "--reasoning_effort", "low", "--with_reasoning"])
    (row,) = cli.read_jsonl(out)
    assert (row["prompt"][-1], row["reasoning_effort"]) == (
        {"role": "assistant", "content": "the budget passed.", "reasoning_content": "short"},
        "low",
    )


def test_sft_keeps_several_shortest_completions_per_task_under_the_reasoning_cap(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "sft.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("t").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "t", "response": "a.", "reasoning": "r" * 50},
            {"task_id": "t", "response": "the budget passed.", "reasoning": "r" * 5},
            {"task_id": "t", "response": "the buses arrive today.", "reasoning": "r" * 10},
            {"task_id": "t", "response": "the city voted.", "reasoning": "r" * 30},
        ],
    )
    cli.main(
        ["sft", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out), "--with_reasoning"]
        + ["--per_task", "2", "--shortest_completion", "--max_reasoning_chars", "40"]
    )
    assert [row["prompt"][-1]["content"] for row in cli.read_jsonl(out)] == [
        "the budget passed.",
        "the buses arrive today.",
    ]


def test_sft_skips_tasks_the_policy_already_passes_too_often_but_still_takes_a_teacher_answer(tmp_path):
    tasks_path, out = tmp_path / "tasks.jsonl", tmp_path / "sft.jsonl"
    policy, teacher = tmp_path / "policy.jsonl", tmp_path / "teacher.jsonl"
    cli.write_jsonl(tasks_path, [rule_task(name).to_dict() for name in ("easy", "hard", "unsolved")])
    cli.write_jsonl(
        policy,
        [
            *({"task_id": "easy", "response": "the budget passed."} for _ in range(4)),
            {"task_id": "hard", "response": "the budget passed."},
            *({"task_id": "hard", "response": "The Budget."} for _ in range(3)),
            *({"task_id": "unsolved", "response": "The Budget."} for _ in range(4)),
        ],
    )
    cli.write_jsonl(teacher, [{"task_id": "unsolved", "response": "the buses arrive."}] * 2)
    cli.main(
        ["sft", "--tasks", str(tasks_path), "--answers", str(policy), str(teacher), "--out", str(out)]
        + ["--max_pass_share", "0.5"]
    )
    assert [row["task_id"] for row in cli.read_jsonl(out)] == ["hard", "unsolved"]


def test_training_rows_skip_answers_cut_off_at_the_token_limit(tmp_path):
    tasks_path, answers = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("t").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "t", "response": "the budget", "finish_reason": "length"},
            {"task_id": "t", "response": "the budget passed.", "finish_reason": "stop"},
            {"task_id": "t", "response": "The budget, passed and more.", "finish_reason": "length"},
            {"task_id": "t", "response": "The budget passed.", "finish_reason": "stop"},
            {"task_id": "t", "response": None, "finish_reason": "length"},
        ],
    )
    outs = {name: tmp_path / f"{name}.jsonl" for name in ("sft", "dpo", "grpo")}
    common = ["--tasks", str(tasks_path), "--answers", str(answers)]
    cli.main(["sft", *common, "--shortest", "--out", str(outs["sft"])])
    cli.main(["dpo", *common, "--out", str(outs["dpo"])])
    cli.main(["grpo", *common, "--out", str(outs["grpo"])])
    (sft,), (dpo,), (grpo,) = (cli.read_jsonl(path) for path in outs.values())
    assert (sft["prompt"][-1]["content"], dpo["rejected"][0]["content"], grpo["rewards"]) == (
        "the budget passed.",
        "The budget passed.",
        [1.0, 0.5],
    )


def test_dpo_pairs_the_shortest_pass_with_the_failure_breaking_fewest_constraints(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "dpo.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("mixed").to_dict(), rule_task("all_pass").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "mixed", "response": "the budget passed today."},
            {"task_id": "mixed", "response": "the budget passed."},
            {"task_id": "mixed", "response": "The Budget, Passed."},
            {"task_id": "mixed", "response": "The budget passed and a lot more words."},
            {"task_id": "mixed", "response": "The budget passed."},
            {"task_id": "mixed", "response": "  "},
            {"task_id": "all_pass", "response": "the budget passed."},
        ],
    )
    cli.main(["dpo", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out)])
    (row,) = cli.read_jsonl(out)
    assert (row["task_id"], row["chosen"], row["rejected"], row["failed_constraints"]) == (
        "mixed",
        [{"role": "assistant", "content": "the budget passed."}],
        [{"role": "assistant", "content": "The budget passed."}],
        1,
    )


def test_dpo_adds_cut_off_pairs_and_keeps_them_under_the_pair_cap(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "dpo.jsonl"
    cli.write_jsonl(tasks_path, [rule_task(name).to_dict() for name in ("a", "b", "c")])
    rows = []
    for name in ("a", "b", "c"):
        rows += [
            {"task_id": name, "response": "the budget passed.", "finish_reason": "stop"},
            {"task_id": name, "response": "The budget passed.", "finish_reason": "stop"},
        ]
    rows += [
        {"task_id": "a", "response": "The budget, and then", "finish_reason": "length"},
        {"task_id": "b", "response": "the budget and", "finish_reason": "length"},
        {"task_id": "c", "response": None, "finish_reason": "length"},
    ]
    cli.write_jsonl(answers, rows)
    argv = ["dpo", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out), "--cut_off_rejected"]
    cli.main([*argv, "--max_pairs", "2"])
    written = cli.read_jsonl(out)
    assert [(row["pair_kind"], row["task_id"], row["rejected"][0]["content"]) for row in written][:1] + [
        row["pair_kind"] for row in written[1:]
    ] == [("cut_off", "a", "The budget, and then"), "near_miss"]


def test_dpo_drops_pairs_whose_longer_reply_runs_past_the_character_cap(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "dpo.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("short").to_dict(), rule_task("long").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "short", "response": "the budget passed.", "finish_reason": "stop"},
            {"task_id": "short", "response": "The budget passed.", "finish_reason": "stop"},
            {"task_id": "long", "response": "the budget passed.", "finish_reason": "stop"},
            {"task_id": "long", "response": "The budget passed" + " and more" * 20 + ".", "finish_reason": "stop"},
        ],
    )
    cap = len("Summarize.") + len("The budget passed.")
    cli.main(
        ["dpo", "--tasks", str(tasks_path), "--answers", str(answers), "--out", str(out), "--max_pair_chars", str(cap)]
    )
    assert [row["task_id"] for row in cli.read_jsonl(out)] == ["short"]


def test_grpo_adds_the_all_pass_bonus_and_mixed_only_drops_groups_without_a_pass(tmp_path):
    tasks_path, answers, out = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "grpo.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("mixed").to_dict(), rule_task("no_pass").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "mixed", "response": "the budget passed."},
            {"task_id": "mixed", "response": "The budget passed."},
            {"task_id": "no_pass", "response": "The budget passed."},
            {"task_id": "no_pass", "response": "The Budget, Passed."},
        ],
    )
    argv = [
        "grpo",
        "--tasks",
        str(tasks_path),
        "--answers",
        str(answers),
        "--out",
        str(out),
        "--all_pass_bonus",
        "0.5",
    ]
    cli.main(argv)
    every = [(row["task_id"], row["rewards"]) for row in cli.read_jsonl(out)]
    cli.main([*argv, "--mixed_only"])
    assert (every, [row["task_id"] for row in cli.read_jsonl(out)]) == (
        [("mixed", [1.5, 0.5]), ("no_pass", [0.5, 0.0])],
        ["mixed"],
    )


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


def test_sft_takes_the_answer_files_in_order_and_needs_a_full_faithfulness_verdict(tmp_path):
    tasks_path = tmp_path / "tasks.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("a").to_dict(), rule_task("b").to_dict()])
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    cli.write_jsonl(first, [{"task_id": "a", "response": "the budget passed.", "model": "t1"}])
    cli.write_jsonl(
        second,
        [
            {"task_id": "a", "response": "the buses arrive.", "model": "t2"},
            {"task_id": "b", "response": "the buses arrive.", "model": "t2"},
        ],
    )
    first_judged, second_judged = tmp_path / "j1.jsonl", tmp_path / "j2.jsonl"
    cli.write_jsonl(first_judged, [{"task_id": "a", "sample": 0, "faithfulness": 0.5}])
    cli.write_jsonl(
        second_judged,
        [{"task_id": "a", "sample": 0, "faithfulness": 1.0}, {"task_id": "b", "sample": 0, "faithfulness": None}],
    )
    out = tmp_path / "sft.jsonl"
    cli.main(
        ["sft", "--tasks", str(tasks_path), "--answers", str(first), str(second)]
        + ["--judgments", str(first_judged), str(second_judged), "--out", str(out)]
    )
    assert [(row["task_id"], row["prompt"][-1]["content"], row["teacher"]) for row in cli.read_jsonl(out)] == [
        ("a", "the buses arrive.", "t2")
    ]


def test_grpo_rewards_multiply_by_faithfulness_and_drop_unjudged_answers(tmp_path):
    tasks_path, answers, judgments = tmp_path / "tasks.jsonl", tmp_path / "answers.jsonl", tmp_path / "j.jsonl"
    cli.write_jsonl(tasks_path, [rule_task("t").to_dict()])
    cli.write_jsonl(
        answers,
        [
            {"task_id": "t", "sample": 0, "response": "the budget passed."},
            {"task_id": "t", "sample": 1, "response": "The budget passed."},
            {"task_id": "t", "sample": 2, "response": "the buses arrive."},
        ],
    )
    cli.write_jsonl(
        judgments,
        [
            {"task_id": "t", "sample": 0, "faithfulness": 0.5},
            {"task_id": "t", "sample": 1, "faithfulness": 0.5},
            {"task_id": "t", "sample": 2, "faithfulness": None},
        ],
    )
    out = tmp_path / "grpo.jsonl"
    cli.main(
        ["grpo", "--tasks", str(tasks_path), "--answers", str(answers), "--judgments", str(judgments)]
        + [
            "--out",
            str(out),
        ]
    )
    (row,) = cli.read_jsonl(out)
    assert (len(row["completions"]), row["rewards"], row["reasoning_effort"]) == (2, [0.5, 0.25], "none")


def test_score_reads_the_faithfulness_of_each_files_first_answer(tasks_file, tmp_path):
    task_ids = [row["task_id"] for row in cli.read_jsonl(tasks_file)]
    answers, judgments, summary = tmp_path / "answers.jsonl", tmp_path / "j.jsonl", tmp_path / "summary.jsonl"
    cli.write_jsonl(answers, [{"task_id": task_id, "sample": 0, "response": "An answer."} for task_id in task_ids])
    cli.write_jsonl(
        judgments,
        [
            {"task_id": task_ids[0], "sample": 0, "faithfulness": 0.5},
            {"task_id": "other", "sample": 0, "faithfulness": 0.0},
        ],
    )
    cli.main(
        ["score", "--tasks", str(tasks_file), "--outputs", str(answers), "--judgments", str(judgments)]
        + ["--json", str(summary)]
    )
    assert json.loads(summary.read_text())["faithfulness"] == 0.5


def test_generate_dry_run_answers_from_the_fixture_without_a_key(tasks_file, tmp_path, monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    out = tmp_path / "answers.jsonl"
    argv = ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
    cli.main([*argv, "--model", "m", "--api_key_env", "NEBIUS_API_KEY", "--samples", "2", "--dry_run"])
    rows = cli.read_jsonl(out)
    fixture = json.loads(cli.CHAT_COMPLETION_FIXTURE.read_text())
    assert sorted((row["sample"], row["response"], row["usage"]["prompt_tokens"]) for row in rows) == [
        (0, fixture["choices"][0]["message"]["content"], 4400),
        (0, fixture["choices"][0]["message"]["content"], 4400),
        (1, fixture["choices"][0]["message"]["content"], 4400),
        (1, fixture["choices"][0]["message"]["content"], 4400),
    ]


def test_generate_stops_sending_once_the_answers_cost_the_budget_counting_rows_already_written(tasks_file, tmp_path):
    out = tmp_path / "answers.jsonl"
    argv = ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
    argv += ["--model", "m", "--samples", "4", "--workers", "1", "--price", "1,1", "--dry_run"]
    # Each fixture answer costs (4,400 + 900) tokens at $1 per 1M: $0.0053.
    cli.main([*argv, "--budget_usd", "0.012"])
    first = len(cli.read_jsonl(out))
    cli.main([*argv, "--budget_usd", "0.02"])
    assert (first, len(cli.read_jsonl(out))) == (3, 4)


@pytest.mark.parametrize(
    ("usage", "cost"),
    [
        ({"prompt_tokens": 1_000_000, "completion_tokens": 500_000}, 3.0),
        ({"prompt_tokens": 1_000_000, "completion_tokens": 500_000, "cost": 0.25}, 0.25),
        (None, 0.0),
    ],
)
def test_an_answer_costs_the_providers_reported_cost_else_its_tokens(usage, cost):
    assert cli.answer_cost({"usage": usage}, (1.0, 4.0)) == cost


def test_generate_sends_the_system_prompt_and_provider_pins_and_rows_keep_only_the_prompts_hash(
    tasks_file, tmp_path, monkeypatch
):
    sent = []
    replay_completion = cli._replay_completion

    def recording(request):
        sent.append(json.loads(request.data))
        return replay_completion(request)

    monkeypatch.setattr(cli, "_replay_completion", recording)
    system_prompt = tmp_path / "system.txt"
    system_prompt.write_text("Check every rule.")
    out = tmp_path / "answers.jsonl"
    argv = ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
    argv += ["--model", "m", "--system_prompt", f"@{system_prompt}", "--quantizations", "fp8", "--dry_run"]
    cli.main([*argv, "--provider_order", "deepinfra/fp8", "nebius/fp8"])
    rows = cli.read_jsonl(out)
    assert (
        {(body["messages"][0]["role"], body["messages"][0]["content"], body["messages"][1]["role"]) for body in sent},
        [body["provider"] for body in sent][0],
        {(row["system_prompt_sha256"], row["served_by"]) for row in rows},
        "Check every rule" in out.read_text(),
    ) == (
        {("system", "Check every rule.", "user")},
        {"order": ["deepinfra/fp8", "nebius/fp8"], "allow_fallbacks": False, "quantizations": ["fp8"]},
        {(hashlib.sha256(b"Check every rule.").hexdigest(), "DryRunProvider")},
        False,
    )


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _completion(content, reasoning):
    message = {"role": "assistant", "content": content, "reasoning": reasoning}
    return {"provider": "P", "choices": [{"message": message, "finish_reason": "stop"}], "usage": {"cost": 0.001}}


def test_generate_retries_a_rate_limited_request_and_keeps_the_reasoning_apart(tasks_file, tmp_path, monkeypatch):
    replies = iter(
        [
            urllib.error.HTTPError("https://api.invalid/v1", 429, "rate limited", {}, None),
            _completion("the answer", "the plan"),
            _completion("the second answer", None),
        ]
    )

    def urlopen(request, timeout):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return _Response(json.dumps(reply).encode())

    monkeypatch.setattr(cli.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(cli, "RETRY_BACKOFF_S", 0.0)
    out = tmp_path / "answers.jsonl"
    argv = ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
    cli.main([*argv, "--model", "m", "--workers", "1"])
    assert sorted((row["response"], row["reasoning"]) for row in cli.read_jsonl(out)) == [
        ("the answer", "the plan"),
        ("the second answer", None),
    ]


def test_generate_skips_a_request_that_keeps_failing_and_a_rerun_sends_it(tasks_file, tmp_path, monkeypatch):
    failing = {"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}], "usage": {}}
    replies = iter([*[failing] * cli.GENERATION_ATTEMPTS, _completion("b", None), _completion("a", None)])
    monkeypatch.setattr(
        cli.urllib.request, "urlopen", lambda request, timeout: _Response(json.dumps(next(replies)).encode())
    )
    monkeypatch.setattr(cli, "RETRY_BACKOFF_S", 0.0)
    out = tmp_path / "answers.jsonl"
    argv = ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
    cli.main([*argv, "--model", "m", "--workers", "1"])
    first = [row["response"] for row in cli.read_jsonl(out)]
    cli.main([*argv, "--model", "m", "--workers", "1"])
    assert (first, sorted(row["response"] for row in cli.read_jsonl(out))) == (["b"], ["a", "b"])


def test_generate_without_its_key_stops_naming_where_to_add_it(tasks_file, tmp_path, monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    out = tmp_path / "answers.jsonl"
    with pytest.raises(SystemExit, match="NEBIUS_API_KEY is not set: .*Keychain.*halo-ft-keys"):
        cli.main(
            ["generate", "--tasks", str(tasks_file), "--out", str(out), "--base_url", "https://api.invalid/v1"]
            + ["--model", "m", "--api_key_env", "NEBIUS_API_KEY"]
        )
    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
