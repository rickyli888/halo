"""The HF Jobs argv: flavor, image, timeout, the token as a secret, and the eval arguments passed through."""

import subprocess
from pathlib import Path

import pytest

from scripts.proactive_workspace.hf_jobs import HALO_IMAGE, VLLM_IMAGE, build_command, build_job


def test_eval_job_runs_on_one_h200_in_the_halo_image_with_a_timeout():
    argv = build_job(
        "eval",
        bucket="me/b",
        run="r1",
        timeout="20m",
        checkout=Path("/tmp/c"),
        eval_args=["--model", "m", "--limit", "5"],
    )
    assert argv[argv.index("--flavor") + 1] == "h200"
    assert argv[argv.index("--timeout") + 1] == "20m"
    assert argv[argv.index("--secrets") + 1] == "HF_TOKEN"
    assert HALO_IMAGE in argv
    assert "OUT=/outputs/ft-gpt-oss/r1" in argv
    assert "hf://buckets/me/b:/outputs" in argv
    assert "proactive_eval.py --model m --limit 5 --out $OUT/eval.json" in argv[-1]


def test_vllm_step_serves_through_vllm_eval_sh_in_the_vllm_image():
    command = build_command("vllm", ["m/x", "--hint"])
    assert "bash scripts/proactive_workspace/vllm_eval.sh m/x --hint --out $OUT/eval.json --transcripts" in command
    argv = build_job("vllm", bucket="b/b", run="r", timeout="1h", checkout=Path("/c"), eval_args=["m/x"])
    assert VLLM_IMAGE in argv


def test_train_step_trains_on_local_disk_and_exports_only_when_asked():
    command = build_command("train", ["recipe.yaml", "--max_steps=5"])
    assert "self_distill.py $recipe --max_steps=5 --output_dir=$D/checkpoint" in command
    assert "recipe=recipe.yaml;" in command
    assert (
        'if [ "${EXPORT_MODEL:-0}" != 0 ]; then last=$(ls -d $D/checkpoint/checkpoint-* | sort -t- -k2 -n' in command
    )
    assert 'if [ "${EXPORT_MODEL:-0}" = 1 ]; then hf buckets sync $last $OUT_URI/model' in command
    assert "hf buckets sync $last/resume_adapter $OUT_URI/adapter" in command
    argv = build_job("train", bucket="b/b", run="r", timeout="1h", checkout=Path("/c"), eval_args=[], env=["A=1"])
    assert argv[argv.index("A=1") - 1] == "-e"


def test_tests_job_records_every_exit_code():
    command = build_command("tests", [])
    assert command.count("tee -a $OUT/status.txt") == 4


def test_grpo_step_trains_on_the_merged_adapter_and_uploads_only_the_new_one():
    command = build_command("grpo", ["/outputs/sd/adapter", "recipe.yaml", "--max_steps=2"])
    assert "--adapter_dir /outputs/sd/adapter --output_dir $D/merged --streaming" in command
    assert (
        "offline.py $D/recipe.yaml --model_name_or_path=$D/merged --max_steps=2 --output_dir=$D/checkpoint" in command
    )
    assert "hf buckets sync $last $OUT_URI/adapter" in command
    assert "$D/merged $OUT_URI" not in command


def test_unknown_step_is_refused():
    with pytest.raises(ValueError, match="unknown step"):
        build_command("deploy", [])


def test_a_training_job_whose_upload_fails_fails():
    script = build_command("train", ["recipe.yaml"]).split("--output_dir=", 1)[1].split("; ", 1)[1]
    stubs = "ls() { echo checkpoint-1; }; hf() { return 1; }; D=/d; OUT_URI=hf://buckets/b; EXPORT_MODEL=adapter; "
    assert subprocess.run(["bash", "-c", f"set -euo pipefail; {stubs}{script}"], capture_output=True).returncode == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
