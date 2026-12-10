"""The HuggingFace Jobs launcher: each pipeline step's flavor, timeout, secrets by name and mounts; each reported
step's flavor, image and command, its outputs uploaded by a blocking bucket sync; and the staging of a merged model
that keeps only the shards its index names."""

import json
from pathlib import Path

import pytest

from scripts.constraint_following import hf_jobs


def _job(step: str) -> list[str]:
    return hf_jobs.build_job(
        step, bucket="me/halo-runs", checkout=Path("/tmp/ft"), inputs=Path("/data"), pipeline_args=["--seed", "a b"]
    )


def _values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == flag]


@pytest.mark.parametrize(
    ("step", "flavor", "secrets"),
    [
        ("sft", "h200", ["HF_TOKEN"]),
        ("merge-sft", "cpu-performance", ["HF_TOKEN"]),
        ("teacher", "cpu-upgrade", ["HF_TOKEN", "OPENROUTER_API_KEY"]),
        ("judge-eval", "cpu-upgrade", ["HF_TOKEN", "WHITECIRCLE_API_KEY"]),
    ],
)
def test_each_step_runs_on_its_flavor_with_its_keys_passed_by_name(step, flavor, secrets, monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "set-in-test")
    argv = _job(step)
    assert (_values(argv, "--flavor"), _values(argv, "--secrets"), _values(argv, "--timeout")) == (
        [flavor],
        secrets,
        [hf_jobs.TIMEOUTS[step]],
    )


def test_the_job_mounts_the_checkout_inputs_and_bucket_and_runs_the_step():
    argv = _job("rollouts")
    assert _values(argv, "-v") == ["/tmp/ft:/ft:ro", "/data:/inputs:ro", "hf://buckets/me/halo-runs:/outputs"]
    assert argv[-1] == (
        "cd /ft && python scripts/constraint_following/pipeline.py rollouts --work /outputs/ft-inkling-constraints "
        "--inputs /inputs --seed 'a b'"
    )


def test_every_step_has_a_timeout():
    assert set(hf_jobs.TIMEOUTS) == set(hf_jobs.STEPS)


@pytest.mark.parametrize(
    ("kind", "flavor", "image"),
    [
        ("generate", "cpu-upgrade", hf_jobs.HALO_IMAGE),
        ("train", "h200", hf_jobs.HALO_IMAGE),
        ("merge", "cpu-upgrade", hf_jobs.HALO_IMAGE),
        ("eval", "h200", hf_jobs.VLLM_IMAGE),
    ],
)
def test_each_reported_step_runs_on_its_flavor_and_image_with_the_bucket_read_only(kind, flavor, image):
    argv = hf_jobs.build_step_job(
        kind,
        bucket="me/runs",
        run="r1",
        command="true",
        timeout="30m",
        checkout=Path("/tmp/ft"),
        inputs=Path("/tmp/in"),
        secrets=("OPENROUTER_API_KEY",),
    )
    assert (_values(argv, "--flavor"), image in argv, _values(argv, "--secrets"), _values(argv, "-v")) == (
        [flavor],
        True,
        ["HF_TOKEN", "OPENROUTER_API_KEY"],
        ["/tmp/ft:/ft:ro", "/tmp/in:/inputs:ro", "hf://buckets/me/runs:/outputs:ro"],
    )


def test_a_step_uploads_its_outputs_with_a_blocking_sync_as_it_exits_and_keeps_its_status():
    preamble = hf_jobs.preamble("me/runs", "train/r1")
    assert (
        "trap 'status=$?; hf buckets sync --no-delete $OUT hf://buckets/me/runs/train/r1" in preamble,
        "exit $status' EXIT" in preamble,
        "cp -r" not in preamble,
    ) == (True, True, True)


def test_train_points_the_recipe_at_the_staged_rows_and_merges_only_when_asked():
    plain = hf_jobs.train_command(
        "me/runs", "r1", "dpo", "examples/x.yaml", "pairs.jsonl", ["--max_steps=5"], merge=False
    )
    merged = hf_jobs.train_command("me/runs", "r1", "sft", "examples/x.yaml", "rows.jsonl", [], merge=True)
    assert (
        "- /inputs/pairs.jsonl" in plain,
        "python scripts/training/preference/dpo.py $OUT/recipe.yaml --report_to=none --max_steps=5" in plain,
        "merge_peft_adapters.py" in plain,
        "merge_peft_adapters.py --adapter_dir $ADAPTER --output_dir $OUT/merged --streaming" in merged,
        "hf download thinkingmachines/Inkling-2-Mini --include '*.json' '*.jinja' '*.txt' 'tokenizer*'" in merged,
    ) == (True, True, False, True, True)


def test_eval_serves_a_hub_id_directly_and_stages_a_bucket_model_first():
    hub = hf_jobs.eval_command("me/runs", "base", "thinkingmachines/Inkling-2-Mini", [0, 1, 2], panel=True)
    staged = hf_jobs.eval_command("me/runs", "sft", "/outputs/train/sft/merged", [0], panel=False)
    assert (
        "vllm_eval.sh thinkingmachines/Inkling-2-Mini --tasks scripts/constraint_following/eval_data/eval_tasks.jsonl"
        in hub,
        "--panel scripts/constraint_following/eval_data/general_panel.jsonl --seeds 0 1 2" in hub,
        "stage-model" in hub,
        "hf_jobs.py stage-model /outputs/train/sft/merged $D/model; " in staged,
        "vllm_eval.sh $D/model " in staged,
        "--panel" in staged,
    ) == (True, True, False, True, True, False)


def test_eval_hands_a_bucket_adapter_to_the_eval_script_unstaged():
    command = hf_jobs.eval_command("me/runs", "sft", "/outputs/train/sft/adapter", [0], panel=False)
    assert ("stage-model" in command, "vllm_eval.sh /outputs/train/sft/adapter --tasks" in command) == (False, True)


def test_staging_keeps_only_the_shards_the_index_names_and_every_other_file(tmp_path):
    source, target = tmp_path / "merged", tmp_path / "model"
    (source / "tiktoken").mkdir(parents=True)
    (source / "tiktoken" / "tokenizer.model").write_text("t")
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-1.safetensors"}}))
    for name in ("model-1.safetensors", "model-00001-of-00001.safetensors", "config.json"):
        (source / name).write_text(name)
    hf_jobs.stage_model(source, target)
    assert sorted(path.relative_to(target).as_posix() for path in target.rglob("*")) == [
        "config.json",
        "model-1.safetensors",
        "model.safetensors.index.json",
        "tiktoken",
        "tiktoken/tokenizer.model",
    ]


def test_the_stage_model_command_line_stages_a_merged_model(tmp_path):
    source, target = tmp_path / "merged", tmp_path / "model"
    source.mkdir()
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-1.safetensors"}}))
    (source / "model-1.safetensors").write_text("w")
    hf_jobs.main(["stage-model", str(source), str(target)])
    assert sorted(path.name for path in target.iterdir()) == ["model-1.safetensors", "model.safetensors.index.json"]


def test_the_command_line_hands_what_follows_the_double_dash_to_the_step():
    args = hf_jobs.build_parser().parse_args(
        [
            "generate",
            "--bucket",
            "me/runs",
            "--run",
            "r1",
            "--tasks",
            "t.jsonl",
            "--",
            "--model",
            "m",
            "--samples",
            "8",
        ]
    )
    assert (args.kind, args.extra) == ("generate", ["--", "--model", "m", "--samples", "8"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
