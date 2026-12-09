"""The HuggingFace Jobs launcher: each step's image, timeout cap, token secret, mounts and command."""

from pathlib import Path

import pytest

from scripts.ask_or_act import hf_jobs


def _job(step: str) -> list[str]:
    return hf_jobs.build_job(
        step,
        name="smoke",
        flavor="h200",
        timeout=hf_jobs.TIMEOUTS[step],
        bucket="me/runs",
        checkout=Path("/tmp/ft"),
        script_args=["--limit", "20", "--note", "a b"],
    )


def _values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, value in enumerate(argv) if value == flag]


def test_the_eval_job_tests_then_evaluates_in_the_halo_image_and_writes_to_the_bucket():
    argv = _job("eval")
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
