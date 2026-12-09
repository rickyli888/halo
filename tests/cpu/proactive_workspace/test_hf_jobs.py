"""The HF Jobs argv: flavor, image, timeout, the token as a secret, and the eval arguments passed through."""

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


def test_rollouts_serve_vllm_with_the_gpt_oss_parsers_then_play_through_it():
    command = build_command("rollouts", ["--hint"])
    assert "--tool-call-parser gpt_oss_text" in command
    assert "--reasoning-parser openai_gptoss" in command
    assert command.index("vllm serve") < command.index("--backend openai")
    assert (
        build_job("rollouts", bucket="b/b", run="r", timeout="1h", checkout=Path("/c"), eval_args=[])[-4] == VLLM_IMAGE
    )


def test_tests_job_records_every_exit_code():
    command = build_command("tests", [])
    assert command.count("tee -a $OUT/status.txt") == 4


def test_unknown_step_is_refused():
    with pytest.raises(ValueError, match="unknown step"):
        build_command("train", [])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
