"""The HuggingFace Jobs launcher: each step's image, timeout cap, token secret, mounts and command."""

import json
from pathlib import Path

import pytest
import yaml

from scripts.ask_or_act import hf_jobs


def _job(step: str, script_args: tuple[str, ...] = ()) -> list[str]:
    return hf_jobs.build_job(
        step,
        name="smoke",
        flavor="h200",
        timeout=hf_jobs.TIMEOUTS[step],
        bucket="me/runs",
        checkout=Path("/tmp/ft"),
        script_args=script_args,
    )


def _values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == flag]


def test_the_eval_job_tests_then_evaluates_in_the_halo_image_and_writes_to_the_bucket():
    argv = _job("eval", ("--limit", "20", "--note", "a b"))
    assert hf_jobs.HALO_IMAGE in argv
    assert (_values(argv, "--secrets"), _values(argv, "--timeout")) == (["HF_TOKEN"], ["45m"])
    assert _values(argv, "-v") == ["/tmp/ft:/ft:ro", "hf://buckets/me/runs:/outputs"]
    assert argv[-1] == (
        "cd /ft && python -m pytest -q -p no:cacheprovider tests/cpu/ask_or_act && "
        "python scripts/ask_or_act/eval_proactive.py run --output_dir /outputs/eval/smoke --limit 20 --note 'a b'"
    )


def test_the_sample_job_runs_in_the_vllm_image():
    argv = _job("sample")
    assert hf_jobs.VLLM_IMAGE in argv and _values(argv, "--name") == ["ft-gemma-sample-smoke"]
    assert argv[-1].startswith("cd /ft && python3 scripts/ask_or_act/sample.py generate --out_dir /outputs/samples/")


def test_the_train_job_points_the_recipe_at_its_data_and_keeps_the_run_even_when_training_fails():
    command = _job("train")[-1]
    assert "sed 's#^- scripts/ask_or_act/sample/grpo.jsonl$#- /outputs/grpo/smoke.jsonl#'" in command
    assert "torchrun --nproc_per_node=2 scripts/training/grpo/offline.py /tmp/smoke.yaml --report_to=none" in command
    assert command.endswith(
        "rm -rf /outputs/grpo/smoke-run && cp -r /tmp/grpo-smoke /outputs/grpo/smoke-run; exit $code"
    )


def test_every_step_has_a_timeout_a_flavor_and_an_image():
    assert set(hf_jobs.TIMEOUTS) == set(hf_jobs.FLAVORS) == set(hf_jobs.IMAGES)


@pytest.mark.parametrize("step", ["eval", "train", "whitecircle"])
def test_steps_that_run_halo_use_the_halo_image(step):
    assert hf_jobs.HALO_IMAGE in _job(step)


@pytest.mark.parametrize("step", sorted(hf_jobs.TRAINING))
def test_each_recipe_still_names_the_placeholder_its_job_replaces(step):
    _, _, recipe, placeholder = hf_jobs.TRAINING[step]
    assert f"\n- {placeholder}\n" in (hf_jobs.REPO_ROOT / recipe).read_text()


@pytest.mark.parametrize("step", ["sft", "train"])
def test_a_recipe_that_names_a_local_sample_has_it(step):
    assert (hf_jobs.REPO_ROOT / hf_jobs.TRAINING[step][3]).stat().st_size > 0


def test_the_sft_placeholder_rows_carry_the_recipe_s_conversation_field():
    _, _, recipe, placeholder = hf_jobs.TRAINING["sft"]
    field = yaml.safe_load((hf_jobs.REPO_ROOT / recipe).read_text())["conversation_field"]
    rows = [json.loads(line) for line in (hf_jobs.REPO_ROOT / placeholder).read_text().splitlines()]
    assert rows and all([turn["role"] for turn in row[field]] == ["user", "assistant"] for row in rows)


def test_the_sft_job_trains_then_points_the_adapter_at_the_hub_base_and_runs_the_sanity_sample():
    command = _job("sft")[-1]
    assert "torchrun --nproc_per_node=2 scripts/training/sft.py /tmp/smoke.yaml --report_to=none" in command
    assert "rm -rf /outputs/sft/smoke-run && cp -r /tmp/sft-smoke /outputs/sft/smoke-run; [ $code = 0 ]" in command
    assert "find /outputs/sft/smoke-run -name adapter_config.json | sort -V | tail -1" in command
    assert "c['base_model_name_or_path']='google/gemma-4-26B-A4B-it'" in command
    assert command.endswith(
        "--output_dir /outputs/eval/smoke-sanity --kinds act --limit 20 --panels gsm8k --panel_size 20 --seeds 0"
    )


def test_the_white_circle_job_passes_its_key_and_scores_each_unscored_chunk():
    argv = _job("whitecircle")
    assert _values(argv, "--secrets") == ["HF_TOKEN", "WHITECIRCLE_API_KEY"]
    assert "for queue in /outputs/whitecircle/smoke-queue-*.jsonl; do scored=${queue/-queue-/-scored-}; " in argv[-1]
    assert '[ -s "$scored" ] || python scripts/before_training/score_offline_grpo.py' in argv[-1]
    assert hf_jobs.FLAVORS["whitecircle"].startswith("cpu")


def test_the_pair_job_runs_base_then_adapter_on_the_same_arguments_and_compares():
    command = hf_jobs.step_command("pair", "v1", ["--seeds", "0", "1", "--adapter", "/outputs/grpo/v1-run"])
    assert "run --output_dir /outputs/eval/v1/base --seeds 0 1 && " in command
    assert "run --output_dir /outputs/eval/v1/adapter --adapter /outputs/grpo/v1-run --seeds 0 1 && " in command
    assert "compare /outputs/eval/v1/base /outputs/eval/v1/adapter > /outputs/eval/v1/compare.json" in command


def test_the_pair_job_refuses_to_run_without_an_adapter():
    with pytest.raises(SystemExit, match="--adapter"):
        hf_jobs.step_command("pair", "v1", ["--seeds", "0"])


@pytest.mark.parametrize("step", sorted(hf_jobs.TRAINING))
@pytest.mark.parametrize("script_args", [("--max_length", "512"), ("--max_length=512", "3")])
def test_a_training_override_the_trainer_would_refuse_is_refused_before_the_job_is_submitted(step, script_args):
    with pytest.raises(SystemExit, match="--key=value"):
        _job(step, script_args)


def test_training_overrides_reach_the_trainer():
    assert "--report_to=none --output_dir=/tmp/sft-smoke --max_length=512;" in _job("sft", ("--max_length=512",))[-1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
