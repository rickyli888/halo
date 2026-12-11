"""Run the proactive-workspace steps as HuggingFace Jobs on one H200: ``eval`` (HF generate in the Halo Hopper
image), ``vllm`` (vllm_eval.sh in Halo's vLLM image: rollouts with ``--hint``, or the eval), ``train`` (the
self-distill script in the Halo image), ``grpo`` (offline GRPO on the merge of an adapter), and ``tests`` (ruff and the CPU tests, on a CPU flavor). The job runs this
checkout's tracked and new files, synced to a bucket and mounted read-only, and writes ``<bucket>/ft-gpt-oss/<run>/``.
Everything after ``--`` goes to the step's script: proactive_eval.py's arguments for ``eval``, the model then
proactive_eval.py's arguments for ``vllm``, the recipe then its overrides for ``train``, the adapter directory, the
recipe and its overrides for ``grpo``. HF_TOKEN comes from this
environment (macOS Keychain).

    HF_TOKEN=$(security find-generic-password -a "$USER" -s HF_TOKEN -w) \\
    python scripts/proactive_workspace/hf_jobs.py vllm --bucket rickyli888/halo-ft-gpt-oss --run base \\
        --timeout 20m -- unsloth/gpt-oss-20b-BF16 --items generate:eval:150:0 --seeds 0

Prints the job id; follow it with ``hf jobs logs <id>``. ``--preview`` prints the resolved job and submits nothing.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# halo:vllm-0.32.0-1.3.0, pinned by digest so the eval runs the image the manifest names.
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
CHECKOUT = "/ft"
OUTPUTS = "/outputs"
EVAL_SCRIPT = "scripts/proactive_workspace/proactive_eval.py"
FLAVORS = {"eval": "h200", "vllm": "h200", "anchors": "h200", "train": "h200", "grpo": "h200", "tests": "cpu-upgrade"}
IMAGES = {
    "eval": HALO_IMAGE,
    "vllm": VLLM_IMAGE,
    "anchors": VLLM_IMAGE,
    "train": HALO_IMAGE,
    "grpo": HALO_IMAGE,
    "tests": HALO_IMAGE,
}
SELF_DISTILL_SCRIPT = "scripts/training/distillation/self_distill.py"
OFFLINE_GRPO_SCRIPT = "scripts/training/grpo/offline.py"
# The job's scratch: /scratch is the large local disk on GPU flavors; elsewhere /tmp.
PREAMBLE = (
    'set -euo pipefail; D=/scratch; [ -d $D ] || D=/tmp; mkdir -p $D/hf $D/tmp "$OUT"; '
    "export HF_HOME=$D/hf TMPDIR=$D/tmp; "
    "(nvidia-smi --query-gpu=name,memory.total --format=csv || true); df -h $D | tail -1; cd " + CHECKOUT + "; "
)


def build_command(step: str, eval_args: Sequence[str]) -> str:
    """The job's bash command for ``step``; ``eval_args`` go to proactive_eval.py."""
    eval_args = shlex.join(eval_args)
    if step == "tests":
        # Each check runs whatever the one before it returned; status.txt records every exit code.
        return (
            PREAMBLE
            + "set +e; "
            + "; ".join(
                f"{command} > $OUT/{name}.txt 2>&1; echo {name}=$? | tee -a $OUT/status.txt; tail -5 $OUT/{name}.txt"
                for name, command in (
                    ("ruff_check", "ruff check --no-cache scripts/proactive_workspace tests/cpu/proactive_workspace"),
                    (
                        "ruff_format",
                        "ruff format --check --no-cache scripts/proactive_workspace tests/cpu/proactive_workspace",
                    ),
                    (
                        "pytest",
                        "python -m pytest -m cpu -q -rf -n 8 -p no:cacheprovider tests/cpu/proactive_workspace "
                        "tests/cpu/conventions",
                    ),
                    (
                        "pytest_examples",
                        "python -m pytest -m cpu -q -rf -n 8 -p no:cacheprovider "
                        "tests/cpu/config/test_examples_parse.py tests/cpu/config/test_examples_roster.py",
                    ),
                )
            )
        )
    if step == "eval":
        return PREAMBLE + (
            f"python {EVAL_SCRIPT} {eval_args} --out $OUT/eval.json --transcripts 2>&1 | tee $OUT/eval.log"
        )
    if step == "anchors":
        return PREAMBLE + (
            f"VLLM_LOG=$OUT/vllm.log VLLM_CLIENT=scripts/proactive_workspace/anchor_rows.py "
            f"bash scripts/proactive_workspace/vllm_eval.sh {eval_args} --out $OUT/anchors.jsonl 2>&1 | tee $OUT/anchors.log"
        )
    if step == "vllm":
        return PREAMBLE + (
            f"VLLM_LOG=$OUT/vllm.log bash scripts/proactive_workspace/vllm_eval.sh {eval_args} "
            "--out $OUT/eval.json --transcripts 2>&1 | tee $OUT/eval.log"
        )
    if step == "train":
        # The run writes to local disk; EXPORT_MODEL=adapter uploads the last checkpoint's unmerged adapter to the
        # bucket (the vllm step merges and serves it), EXPORT_MODEL=1 its merged model (the checkpoint's root files)
        # too: the trainer writes no save of its own after the last step, and the bucket mount loses large writes the
        # job ends before flushing. A job reads a
        # private Hub dataset only through a mount, so DATASET_DIR points a copy of the recipe at the mounted one.
        recipe, _, overrides = eval_args.partition(" ")
        return PREAMBLE + (
            f"recipe={recipe}; "
            'if [ -n "${DATASET_DIR:-}" ]; then sed "s|^dataset: .*|dataset: $DATASET_DIR|" $recipe > $D/recipe.yaml; '
            "recipe=$D/recipe.yaml; fi; "
            f"python {SELF_DISTILL_SCRIPT} $recipe {overrides} --output_dir=$D/checkpoint 2>&1 | tee $OUT/train.log; "
            'if [ "${EXPORT_MODEL:-0}" != 0 ]; then '
            "last=$(ls -d $D/checkpoint/checkpoint-* | sort -t- -k2 -n | tail -1); "
            "hf buckets sync $last/resume_adapter $OUT_URI/adapter; hf buckets ls ${OUT_URI#hf://buckets/}/adapter; fi; "
            'if [ "${EXPORT_MODEL:-0}" = 1 ]; then '
            "hf buckets sync $last $OUT_URI/model --exclude 'optimizer*' --exclude 'scheduler*' "
            "--exclude 'rng_state*' --exclude 'resume_adapter/*'; hf buckets ls ${OUT_URI#hf://buckets/}/model; fi"
        )
    if step == "grpo":
        adapter, recipe, *overrides = shlex.split(eval_args)
        return PREAMBLE + (
            f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {shlex.quote(adapter)} "
            "--output_dir $D/merged --streaming; "
            f'sed "s|^dataset: .*|dataset: $DATASET|" {shlex.quote(recipe)} > $D/recipe.yaml; '
            f"python {OFFLINE_GRPO_SCRIPT} $D/recipe.yaml --model_name_or_path=$D/merged {shlex.join(overrides)} "
            "--output_dir=$D/checkpoint 2>&1 | tee $OUT/train.log; "
            "last=$(ls -d $D/checkpoint/checkpoint-* | sort -t- -k2 -n | tail -1); ls -la $last; "
            "hf buckets sync $last $OUT_URI/adapter --exclude 'optimizer*' --exclude 'rng_state*'; "
            "hf buckets ls ${OUT_URI#hf://buckets/}/adapter"
        )
    raise ValueError(f"unknown step {step!r}; pick one of {', '.join(FLAVORS)}")


def build_job(
    step: str,
    *,
    bucket: str,
    run: str,
    timeout: str,
    checkout: Path,
    eval_args: Sequence[str],
    env: Sequence[str] = (),
    mounts: Sequence[str] = (),
) -> list[str]:
    """The ``hf jobs run`` argv of one step."""
    return [
        "hf", "jobs", "run",
        "--name", f"ft-gpt-oss-{step}-{run}",
        "--flavor", FLAVORS[step],
        "--timeout", timeout,
        "--secrets", "HF_TOKEN",
        "-e", f"OUT={OUTPUTS}/ft-gpt-oss/{run}",
        "-e", f"OUT_URI=hf://buckets/{bucket}/ft-gpt-oss/{run}",
        "-e", f"PYTHONPATH={CHECKOUT}",
        "-e", "PYTHONUNBUFFERED=1",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        *(flag for pair in env for flag in ("-e", pair)),
        "-v", f"{checkout}:{CHECKOUT}:ro",
        "-v", f"hf://buckets/{bucket}:{OUTPUTS}",
        *(flag for mount in mounts for flag in ("-v", mount)),
        IMAGES[step],
        "bash", "-c", build_command(step, eval_args),
    ]  # fmt: skip


def stage_checkout(target: Path) -> None:
    """Copy the files git tracks or would track (never ignored ones such as .env) into ``target``."""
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=list(FLAVORS))
    parser.add_argument("--bucket", required=True, help="<namespace>/<bucket> for the outputs")
    parser.add_argument("--run", required=True, help="the output folder's name under ft-gpt-oss/")
    parser.add_argument("--timeout", required=True, help="the job's cap, a bound on its bill, e.g. 20m")
    parser.add_argument("--env", action="append", default=[], help="KEY=VALUE for the job, repeatable")
    parser.add_argument("--mount", action="append", default=[], help="an extra hf jobs volume, repeatable")
    parser.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
    args, rest = parser.parse_known_args(argv)
    eval_args = rest[1:] if rest[:1] == ["--"] else rest
    if not os.environ.get("HF_TOKEN", "").strip():
        raise SystemExit("HF_TOKEN is not set; export it from the Keychain first")
    with tempfile.TemporaryDirectory(prefix="ft-gpt-oss-checkout-") as staged:
        stage_checkout(Path(staged))
        argv_job = build_job(
            args.step, bucket=args.bucket, run=args.run, timeout=args.timeout, checkout=Path(staged),
            eval_args=eval_args, env=args.env, mounts=args.mount,
        )  # fmt: skip
        argv_job.insert(3, "--dry-run" if args.preview else "--detach")
        print("$ " + shlex.join(argv_job[:-1]) + " '<command>'", file=sys.stderr, flush=True)
        subprocess.run(argv_job, check=True)


if __name__ == "__main__":
    main()
