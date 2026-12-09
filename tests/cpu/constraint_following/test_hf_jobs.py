"""The HuggingFace Jobs launcher: each step's flavor, timeout, secrets by name (a teacher job only the teacher keys
set here) and mounts."""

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
