"""pipeline.py's steps as HuggingFace Jobs in the Halo Hopper image: the GPU steps on one H200, the merges on a
large-memory CPU flavor, the rest on a small CPU one. The job runs this checkout's tracked and new files (synced to a
bucket and mounted read-only, never git-ignored files such as .env) with the documents and tasks of ``--inputs``,
and keeps the run directory and the HF cache in the bucket ``--bucket``. Each key a step needs is passed as a job
secret read from this environment, so run it through with_keys.sh (macOS Keychain); a missing key stops it first.

    scripts/constraint_following/with_keys.sh python scripts/constraint_following/hf_jobs.py sft \\
        --bucket rickyli888/halo-runs --inputs data/ft-inkling-constraints

Prints the job id; follow it with `hf jobs logs <id>` and stop it with `hf jobs cancel <id>`. `--preview` prints the
resolved job (`hf jobs run --dry-run`) and submits nothing. Needs the `hf` CLI, huggingface_hub 1.8.0 or newer.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/hf_jobs.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following.cli import require_api_key  # noqa: E402
from scripts.constraint_following.pipeline import STEPS, TEACHER_KEYS  # noqa: E402

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHECKOUT = "/ft"
INPUTS = "/inputs"
OUTPUTS = "/outputs"
WORK = f"{OUTPUTS}/ft-inkling-constraints"
GPU_FLAVOR = "h200"
MERGE_FLAVOR = "cpu-performance"  # 256 GB of RAM holds the 52.8 GB bf16 model and its merged copy
CPU_FLAVOR = "cpu-upgrade"
# The longest each step may run, a cap on its bill; a step stopped by it resumes from its output when run again.
TIMEOUTS = {
    "estimate": "10m",
    "policies": "15m",
    "teacher": "4h",
    "judge-teacher": "3h",
    "sft-data": "15m",
    "sft": "4h",
    "merge-sft": "1h",
    "grpo-tasks": "15m",
    "rollouts": "4h",
    "judge-rollouts": "3h",
    "grpo-data": "15m",
    "grpo": "4h",
    "merge-grpo": "1h",
    "eval": "4h",
    "judge-eval": "3h",
    "score": "15m",
    "upload": "2h",
}


def _flavor(step: str) -> str:
    if step.startswith("merge-"):
        return MERGE_FLAVOR
    return GPU_FLAVOR if STEPS[step].gpu else CPU_FLAVOR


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
        if source.is_file():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name)


def _step_keys(step: str) -> tuple[str, ...]:
    """The keys passed to a step's job: its own, and for ``teacher`` every teacher key set here."""
    teacher_keys = tuple(key for key in TEACHER_KEYS if os.environ.get(key, "").strip()) if step == "teacher" else ()
    return tuple(dict.fromkeys(("HF_TOKEN", *STEPS[step].keys, *teacher_keys)))


def build_job(step: str, *, bucket: str, checkout: Path, inputs: Path, pipeline_args: list[str]) -> list[str]:
    """The ``hf jobs run`` argv of one step."""
    return [
        "hf",
        "jobs",
        "run",
        "--name",
        f"ft-inkling-{step}",
        "--flavor",
        _flavor(step),
        "--timeout",
        TIMEOUTS[step],
        *(flag for key in _step_keys(step) for flag in ("--secrets", key)),
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        f"HF_HOME={OUTPUTS}/hf",
        "-e",
        f"HALO_DATA_ROOT={OUTPUTS}",
        "-e",
        f"PYTHONPATH={CHECKOUT}",
        "-e",
        "HALO_IN_CONTAINER=1",
        "-v",
        f"{checkout}:{CHECKOUT}:ro",
        "-v",
        f"{inputs}:{INPUTS}:ro",
        "-v",
        f"hf://buckets/{bucket}:{OUTPUTS}",
        HALO_IMAGE,
        "--",
        "bash",
        "-c",
        f"cd {CHECKOUT} && python scripts/constraint_following/pipeline.py {step} --work {WORK} --inputs {INPUTS} "
        + shlex.join(pipeline_args),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--bucket", required=True, help="<namespace>/<bucket> holding the run directory")
    parser.add_argument("--inputs", type=Path, required=True, help="local directory of documents and task files")
    parser.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
    args, pipeline_args = parser.parse_known_args()
    for key in _step_keys(args.step):
        require_api_key(key)
    if args.step == "teacher" and len(_step_keys(args.step)) == 1:
        raise SystemExit(f"no teacher key is set (looked for {', '.join(TEACHER_KEYS)})")
    with tempfile.TemporaryDirectory(prefix="ft-inkling-checkout-") as staged:
        _stage_checkout(Path(staged))
        argv = build_job(
            args.step,
            bucket=args.bucket,
            checkout=Path(staged),
            inputs=args.inputs.expanduser().resolve(),
            pipeline_args=pipeline_args,
        )
        argv.insert(3, "--dry-run" if args.preview else "--detach")
        print(f"$ {' '.join(argv)}", flush=True)
        subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
