"""Ask-or-act GPU steps as HuggingFace Jobs. ``eval`` runs the CPU tests, then eval_proactive.py, in the Halo Hopper
image; ``sample`` runs sample.py's generation in Halo's vLLM image. The job runs this checkout's tracked and new files
(synced to a bucket and mounted read-only, never git-ignored files such as .env) and writes under ``/outputs``, the
bucket ``--bucket``. The model downloads to the job's own disk. HF_TOKEN is passed as a job secret from this
environment, so run it as

    HF_TOKEN="$(security find-generic-password -a "$USER" -s HF_TOKEN -w)" \\
        python scripts/ask_or_act/hf_jobs.py eval --name base-smoke --timeout 30m -- --limit 20 --panel_size 5

Arguments after ``--`` go to the step's script; ``eval`` adds ``run --output_dir /outputs/eval/<name>``. Prints the
job id; follow it with ``hf jobs logs <id>``, copy results with ``hf buckets cp``. ``--preview`` submits nothing."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CHECKOUT = "/ft"
OUTPUTS = "/outputs"
DEFAULT_BUCKET = "rickyli888/halo-ft-gemma"
# The longest each step may run unless --timeout says otherwise: a cap on its bill.
TIMEOUTS = {"eval": "45m", "sample": "90m"}


def step_command(step: str, name: str, script_args: Sequence[str]) -> str:
    if step == "eval":
        return (
            f"cd {CHECKOUT} && python -m pytest -q -p no:cacheprovider tests/cpu/ask_or_act && "
            f"python scripts/ask_or_act/eval_proactive.py run --output_dir {OUTPUTS}/eval/{name} "
            + shlex.join(script_args)
        )
    return f"cd {CHECKOUT} && python3 scripts/ask_or_act/sample.py generate --out_dir {OUTPUTS}/samples/{name} " + (
        shlex.join(script_args)
    )


def build_job(
    step: str,
    *,
    name: str,
    flavor: str,
    timeout: str,
    bucket: str,
    checkout: Path,
    script_args: Sequence[str],
) -> list[str]:
    """The ``hf jobs run`` argv of one step."""
    return [
        "hf",
        "jobs",
        "run",
        "--name",
        f"ft-gemma-{step}-{name}",
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--secrets",
        "HF_TOKEN",
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "HF_HOME=/tmp/hf",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        f"PYTHONPATH={CHECKOUT}",
        "-e",
        "HALO_IN_CONTAINER=1",
        "-v",
        f"{checkout}:{CHECKOUT}:ro",
        "-v",
        f"hf://buckets/{bucket}:{OUTPUTS}",
        HALO_IMAGE if step == "eval" else VLLM_IMAGE,
        "--",
        "bash",
        "-c",
        step_command(step, name, script_args),
    ]


def _stage_checkout(target: Path) -> None:
    """Copy the files git tracks or would track (not the ignored ones) into ``target``."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for name in filter(None, listed.split("\0")):
        source = REPO_ROOT / name
        if source.is_file() and not source.is_symlink():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(TIMEOUTS))
    parser.add_argument("--name", required=True, help="names the job and its output directory")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default=None, help="default: the step's entry in TIMEOUTS")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="<namespace>/<bucket> mounted at /outputs")
    parser.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
    args, script_args = parser.parse_known_args(argv)
    if script_args[:1] == ["--"]:
        script_args = script_args[1:]
    if not os.environ.get("HF_TOKEN", "").strip():
        raise SystemExit("HF_TOKEN is not set; export it from the Keychain first (see this script's docstring)")
    with tempfile.TemporaryDirectory(prefix="ft-gemma-checkout-") as staged:
        _stage_checkout(Path(staged))
        argv_ = build_job(
            args.step,
            name=args.name,
            flavor=args.flavor,
            timeout=args.timeout or TIMEOUTS[args.step],
            bucket=args.bucket,
            checkout=Path(staged),
            script_args=script_args,
        )
        argv_.insert(3, "--dry-run" if args.preview else "--detach")
        print(f"$ {shlex.join(argv_)}", flush=True)
        subprocess.run(argv_, check=True)


if __name__ == "__main__":
    main()
