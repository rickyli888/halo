"""The phase-2 pipeline: its recipe and policy-tool plumbing, the missing-key stop, the bill, and every step end to end
as a dry run on the sample data (fixtures for the APIs and the model, training printed)."""

import json

import pytest

from scripts.constraint_following import cli, pipeline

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
        whitecircle_environment=None,
        whitecircle_region=None,
        grpo_per_document=args.grpo_per_document,
        replay_share=args.replay_share,
        grpo_samples=args.grpo_samples,
        eval_samples=args.eval_samples,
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


def test_the_estimate_prices_both_teachers_and_every_job(tmp_path, capsys):
    pipeline.estimate(_run(tmp_path, dry_run=True))
    out = capsys.readouterr().out
    assert [line.split(":")[0] for line in out.splitlines() if line.startswith(("teacher", "job"))] == [
        "teacher nebius-deepseek deepseek-ai/DeepSeek-V4-Pro-0813",
        "teacher openrouter-glm z-ai/glm-5.4",
        "teacher openrouter-deepseek deepseek/deepseek-v4-pro-0813",
        "job sft",
        "job merge-sft + merge-grpo",
        "job grpo",
        "job rollouts",
        "job eval",
        "job API steps",
    ]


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
