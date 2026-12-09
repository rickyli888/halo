"""The phase-2 pipeline: its recipe and policy-tool plumbing, the missing-key stop, the bill, and every step end to end
as a dry run on the sample data (fixtures for the APIs and the model, training printed)."""

import dataclasses
import hashlib
import json

import pytest

from scripts.constraint_following import cli, evaluation, pipeline
from scripts.constraint_following.tasks import Task

POLICY_TOOL_OUTPUT = """condition halo-grpo: create
created (2):
  Unsupported content
  Misrepresented content
rewards:
  - source: whitecircle
    name: faithfulness
    environment_id: env-1
    region: eu
    policies: [pol-a, pol-b]
"""


def test_the_policy_tools_rewards_block_gives_the_term():
    assert pipeline._parse_term(POLICY_TOOL_OUTPUT, "env-1") == {
        "environment_id": "env-1",
        "policies": ["pol-a", "pol-b"],
        "region": "eu",
    }


def test_a_derived_config_points_the_recipe_at_the_new_rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    text = pipeline._with_dataset(pipeline.GRPO_RECIPE, rows)
    assert f"dataset:\n- {rows}\nreasoning_effort_field" in text
    assert "sample/grpo.jsonl" not in text


def _run(tmp_path, *, dry_run: bool) -> pipeline.Run:
    args = pipeline.build_parser().parse_args(["estimate", "--work", str(tmp_path)])
    return pipeline.Run(
        work=tmp_path,
        inputs=pipeline.SAMPLE_DIR,
        dry_run=dry_run,
        teachers=pipeline.DEFAULT_TEACHERS,
        teacher_max_tokens=args.teacher_max_tokens,
        teacher_budgets=dict(pipeline.TEACHER_BUDGETS),
        teacher_system_prompt=f"@{pipeline.TEACHER_SYSTEM_PROMPT}",
        whitecircle_environment=None,
        whitecircle_region=None,
        grpo_per_document=args.grpo_per_document,
        grpo_task_limit=args.grpo_task_limit,
        replay_share=args.replay_share,
        grpo_samples=args.grpo_samples,
        eval_samples=args.eval_samples,
        eval_task_limit=args.eval_task_limit,
        rollout_batch_size=args.rollout_batch_size,
        rollout_tokens_per_second=args.rollout_tokens_per_second,
        hf_namespace=None,
        public=False,
        prices=pipeline.PRICES,
    )


def test_the_latest_checkpoint_is_the_highest_step(tmp_path):
    for step in (9, 10, 2):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert pipeline._latest_checkpoint(_run(tmp_path, dry_run=False), tmp_path).name == "checkpoint-10"


def test_a_run_without_checkpoints_stops_unless_dry(tmp_path):
    with pytest.raises(SystemExit, match="holds no checkpoint-N"):
        pipeline._latest_checkpoint(_run(tmp_path, dry_run=False), tmp_path)
    assert pipeline._latest_checkpoint(_run(tmp_path, dry_run=True), tmp_path).name == "checkpoint-last"


@pytest.mark.parametrize(("step", "key"), [("teacher", "NEBIUS_API_KEY, OPENROUTER_API_KEY"), ("upload", "HF_TOKEN")])
def test_a_step_without_its_key_stops_before_doing_anything(tmp_path, monkeypatch, step, key):
    for name in ("NEBIUS_API_KEY", "OPENROUTER_API_KEY", "WHITECIRCLE_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match=f"{key}.*Keychain.*halo-ft-keys"):
        pipeline.main([step, "--work", str(tmp_path / "work"), "--hf_namespace", "me"])
    assert not list((tmp_path / "work").rglob("*.jsonl"))


def test_the_estimate_prices_every_teacher_and_every_job(tmp_path, capsys):
    pipeline.estimate(_run(tmp_path, dry_run=True))
    lines = capsys.readouterr().out.splitlines()
    assert (
        [line.split(":")[0] for line in lines if line.startswith("teacher")],
        [line.removeprefix("job ").split("  ")[0] for line in lines if line.startswith("job ")],
    ) == (
        [
            "teacher nebius-deepseek deepseek-ai/DeepSeek-V4-Pro-0813",
            "teacher openrouter-deepseek deepseek/deepseek-v4-pro-0813",
            "teacher openrouter-glm z-ai/glm-5.4",
            "teacher spend on NEBIUS_API_KEY",
            "teacher spend on OPENROUTER_API_KEY",
        ],
        ["sft", "merge-sft + merge-grpo", "rollouts", "grpo", "eval", "API steps"],
    )


def test_the_estimate_keeps_a_keys_teachers_within_its_budget(tmp_path, capsys):
    run = _run(tmp_path, dry_run=True)
    pipeline.estimate(dataclasses.replace(run, teacher_budgets={"OPENROUTER_API_KEY": 0.01}))
    spend = next(line for line in capsys.readouterr().out.splitlines() if "spend on OPENROUTER_API_KEY" in line)
    assert spend == "teacher spend on OPENROUTER_API_KEY: $0.01 of the $0.01 budget"


def test_a_later_teacher_answers_only_the_tasks_no_earlier_answer_passes(tmp_path):
    run = _run(tmp_path, dry_run=True)
    pipeline.teacher(run)
    tasks = {row["task_id"]: Task.from_dict(row) for row in cli.read_jsonl(pipeline.SAMPLE_DIR / "train_tasks.jsonl")}
    first = cli.read_jsonl(tmp_path / "teacher" / "nebius-deepseek.jsonl")
    solved = {
        row["task_id"] for row in first if evaluation.constraint_reward(tasks[row["task_id"]], row["response"]) == 1
    }
    later = {row["task_id"] for row in cli.read_jsonl(tmp_path / "teacher" / "openrouter-deepseek.jsonl")}
    assert (len(first), later) == (len(tasks), set(tasks) - solved)


def test_the_openrouter_teachers_are_pinned_and_every_teacher_row_records_the_system_prompts_hash(tmp_path, capsys):
    pipeline.teacher(_run(tmp_path, dry_run=True))
    commands = [line for line in capsys.readouterr().out.splitlines() if line.startswith("$ ")]
    digest = hashlib.sha256(pipeline.TEACHER_SYSTEM_PROMPT.read_bytes()).hexdigest()
    hashes = {
        row["system_prompt_sha256"]
        for path in (tmp_path / "teacher").glob("*.jsonl")
        if ".tasks." not in path.name
        for row in cli.read_jsonl(path)
    }
    assert (["--provider_order" in command for command in commands], hashes) == ([False, True, True], {digest})


def test_an_eval_limit_writes_one_fixed_subset_that_every_eval_step_reads(tmp_path):
    full = _run(tmp_path, dry_run=True)
    limited = dataclasses.replace(full, eval_task_limit=1)
    first, again = (cli.read_jsonl(pipeline._eval_tasks(limited, "eval")) for _ in range(2))
    assert (pipeline._eval_tasks(full, "eval"), len(first), first == again) == (
        pipeline.SAMPLE_DIR / "eval_tasks.jsonl",
        1,
        True,
    )


def test_a_teacher_whose_keys_budget_is_spent_sends_nothing(tmp_path, capsys):
    run = dataclasses.replace(_run(tmp_path, dry_run=True), teacher_budgets={"OPENROUTER_API_KEY": 0.0})
    pipeline.teacher(run)
    answered = sorted(path.name for path in (tmp_path / "teacher").glob("*.jsonl") if ".tasks." not in path.name)
    assert (answered, capsys.readouterr().out.count("budget is spent, skipping")) == (["nebius-deepseek.jsonl"], 2)


def test_every_step_dry_runs_on_the_sample_data(tmp_path, capsys):
    work = tmp_path / "work"
    pipeline.main(["all", "--dry_run", "--work", str(work)])
    out = capsys.readouterr().out
    produced = {path.relative_to(work).as_posix() for path in work.rglob("*.jsonl")}
    assert {
        "teacher/nebius-deepseek.jsonl",
        "teacher/openrouter-glm.jsonl",
        "judgments/teacher-openrouter-deepseek.jsonl",
        "sft/sft.jsonl",
        "grpo/tasks.jsonl",
        "grpo/replay_tasks.jsonl",
        "grpo/rollouts-replay_tasks.jsonl",
        "judgments/rollouts-tasks.jsonl",
        "grpo/rows.jsonl",
        "eval/eval/grpo.jsonl",
        "judgments/eval/eval/base.jsonl",
    } <= produced
    assert json.loads((work / "whitecircle_term.json").read_text())["policies"] == ["dry-run-1", "dry-run-2"]
    assert set(json.loads((work / "eval" / "report-eval.json").read_text())["transitions"]) == {
        "base->sft",
        "sft->grpo",
    }
    assert len(cli.read_jsonl(work / "grpo" / "rows.jsonl")) > 0
    printed = [line for line in out.splitlines() if line.startswith("[dry run] would run:")]
    assert [
        next(word for word in ("sft.py", "offline.py", "merge_peft", "hf upload") if word in line) for line in printed
    ] == [
        "sft.py",
        "merge_peft",
        "offline.py",
        "merge_peft",
        *["hf upload"] * 10,
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
