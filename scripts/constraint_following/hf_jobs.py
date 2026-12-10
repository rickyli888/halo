"""Every step of the constraint-following entry as a Hugging Face Job: ``generate`` (answers from an OpenRouter model on
a CPU flavor), ``train`` (Halo SFT or DPO on one H200, optionally merged into the release), ``merge`` (a saved adapter
folded into the release on a CPU flavor), ``eval`` (vllm_eval.sh, with the general panel, on one H200 in the pinned
vLLM image) and ``pipeline`` (pipeline.py's steps). A job runs this checkout's tracked and new files mounted read-only
at /ft and the files it is given at /inputs, and uploads its outputs to <bucket>/<kind>/<run>/ with a blocking
`hf buckets sync` as it exits, failure included, since a copy onto a bucket mount can still be uploading when the job
ends. Keys are job secrets read from this environment (with_keys.sh fills it from the macOS Keychain).

    scripts/constraint_following/with_keys.sh python scripts/constraint_following/hf_jobs.py eval \\
        --bucket <you>/<bucket> --run base --model thinkingmachines/Inkling-2-Mini --seeds 0 1 2 --panel

Prints the job id; `hf jobs wait <id>` blocks until it ends. `--preview` prints the resolved job and submits nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/hf_jobs.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following.cli import require_api_key  # noqa: E402
from scripts.constraint_following.pipeline import STEPS, TEACHER_KEYS  # noqa: E402

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
# v0.35.0, the first vLLM release that serves Inkling 2 Mini, pinned by digest (amd64).
VLLM_IMAGE = "vllm/vllm-openai@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
CHECKOUT = "/ft"
INPUTS = "/inputs"
OUTPUTS = "/outputs"
WORK = f"{OUTPUTS}/ft-inkling-constraints"
EVAL_TASKS = "scripts/constraint_following/eval_data/eval_tasks.jsonl"
GENERAL_PANEL = "scripts/constraint_following/eval_data/general_panel.jsonl"
TRAIN_SCRIPTS = {"sft": "scripts/training/sft.py", "dpo": "scripts/training/preference/dpo.py"}
# The release's own config, tokenizer and template files, which a merged directory takes where it lacks them.
RELEASE_FILE_PATTERNS = ("*.json", "*.jinja", "*.txt", "tokenizer*")
GPU_FLAVOR = "h200"
MERGE_FLAVOR = "cpu-performance"  # 256 GB of RAM holds the 52.8 GB bf16 model and its merged copy
CPU_FLAVOR = "cpu-upgrade"
# The longest each pipeline step may run, a cap on its bill; a step stopped by it resumes from its output when run
# again.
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
    """The ``hf jobs run`` argv of one pipeline.py step."""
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


# --- Steps of the runs we report


def preamble(bucket: str, destination: str) -> str:
    """The shell every step starts with: a scratch directory, and an exit trap that uploads ``$OUT`` to
    ``destination`` in the bucket and keeps the step's exit status."""
    upload = f"hf buckets sync --no-delete $OUT hf://buckets/{bucket}/{destination}"
    return (
        "set -euo pipefail; D=/tmp/job; OUT=$D/out; mkdir -p $D/hf $OUT; export HF_HOME=$D/hf TMPDIR=$D; "
        f"trap 'status=$?; {upload} || echo \"upload of $OUT failed\"; exit $status' EXIT; "
        "(nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true); "
        f"cd {CHECKOUT}; "
    )


def generate_command(bucket: str, run: str, tasks: str, generate_args: Sequence[str]) -> str:
    """``cli.py generate`` over ``tasks`` (a file under /inputs), its answers in ``generate/<run>/answers.jsonl``."""
    return preamble(bucket, f"generate/{run}") + (
        f"python3 scripts/constraint_following/cli.py generate --tasks {INPUTS}/{tasks} --out $OUT/answers.jsonl "
        f"{shlex.join(generate_args)} 2>&1 | tee $OUT/generate.log"
    )


def _merge_lines(adapter: str) -> str:
    """Fold ``adapter`` into the release as ``$OUT/merged`` and give it the release's config and tokenizer files."""
    patterns = " ".join(shlex.quote(pattern) for pattern in RELEASE_FILE_PATTERNS)
    return (
        f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {adapter} --output_dir $OUT/merged "
        "--streaming > $OUT/merge.log 2>&1; "
        f"hf download {BASE_MODEL} --include {patterns} --local-dir $D/release > /dev/null; "
        "find $D/release -maxdepth 1 -type f -exec cp -n {} $OUT/merged/ \\; ; ls -la $OUT/merged; "
    )


def train_command(
    bucket: str, run: str, method: str, recipe: str, data: str, overrides: Sequence[str], *, merge: bool
) -> str:
    """Halo ``method`` (sft or dpo) on ``recipe`` with its dataset pointed at ``data`` (a file under /inputs): the
    log, the recipe as run and the last checkpoint's adapter in ``train/<run>/``, and with ``merge`` the merged
    model in ``train/<run>/merged``."""
    point_dataset = f"awk '/^dataset:/{{print; getline; print \"- {INPUTS}/{data}\"; next}} {{print}}' {recipe} > $OUT/recipe.yaml; "
    adapter = "$(ls -d $D/checkpoints/checkpoint-* | sort -V | tail -1)"
    lines = (
        preamble(bucket, f"train/{run}")
        + point_dataset
        + f"python {TRAIN_SCRIPTS[method]} $OUT/recipe.yaml --report_to=none {shlex.join(overrides)} "
        + "--output_dir=$D/checkpoints 2>&1 | tee $OUT/train.log; "
        + f"ADAPTER={adapter}; mkdir -p $OUT/adapter; cp $ADAPTER/adapter_config.json $ADAPTER/adapter_model.safetensors "
        + "$OUT/adapter/; "
    )
    return lines + (_merge_lines("$ADAPTER") if merge else "")


def merge_command(bucket: str, run: str, adapter: str) -> str:
    """Fold an adapter saved in the bucket (``adapter``, a path under it) into the release as ``merge/<run>/merged``."""
    return preamble(bucket, f"merge/{run}") + _merge_lines(f"{OUTPUTS}/{adapter}")


def eval_command(bucket: str, run: str, model: str, seeds: Sequence[int], *, panel: bool) -> str:
    """vllm_eval.sh on ``model`` over the eval tasks at ``seeds``, with the general panel when ``panel``; outputs in
    ``eval/<run>/``. ``model`` is a Hub id, a ``train`` run's adapter in the bucket (``.../adapter``, which vllm_eval.sh
    merges) or a merged directory there, staged locally first."""
    stage, served = "", model
    if model.startswith("/") and not model.endswith("/adapter"):
        stage = f"python3 scripts/constraint_following/hf_jobs.py stage-model {model} $D/model; "
        served = "$D/model"
    panel_flag = f" --panel {GENERAL_PANEL}" if panel else ""
    seed_flags = " ".join(str(seed) for seed in seeds)
    return (
        preamble(bucket, f"eval/{run}")
        + stage
        + f"bash scripts/constraint_following/vllm_eval.sh {served} --tasks {EVAL_TASKS} --out $OUT{panel_flag} "
        + f"--seeds {seed_flags} 2>&1 | tee $OUT/eval.log"
    )


def stage_model(source: Path, target: Path) -> list[str]:
    """Copy a merged model's directory to ``target`` with only the safetensors files its index names (a stray shard
    beside them would be read as weights) and every other file and folder; returns the names copied."""
    shards = set(json.loads((source / "model.safetensors.index.json").read_text())["weight_map"].values())
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for entry in sorted(source.iterdir()):
        if entry.is_dir():
            shutil.copytree(entry, target / entry.name)
        elif entry.suffix != ".safetensors" or entry.name in shards:
            shutil.copy(entry, target / entry.name)
        else:
            continue
        copied.append(entry.name)
    return copied


KINDS = {"generate": CPU_FLAVOR, "train": GPU_FLAVOR, "merge": CPU_FLAVOR, "eval": GPU_FLAVOR}
IMAGES = {"generate": HALO_IMAGE, "train": HALO_IMAGE, "merge": HALO_IMAGE, "eval": VLLM_IMAGE}


def build_step_job(
    kind: str,
    *,
    bucket: str,
    run: str,
    command: str,
    timeout: str,
    checkout: Path,
    inputs: Path,
    secrets: Sequence[str] = (),
) -> list[str]:
    """The ``hf jobs run`` argv of one step of ``kind``: its flavor and image, ``secrets`` passed by name, the
    checkout and inputs mounted read-only, and the bucket read-only at /outputs (outputs go up through ``preamble``)."""
    return [
        "hf", "jobs", "run",
        "--name", f"ft-inkling-{kind}-{run}",
        "--flavor", KINDS[kind],
        "--timeout", timeout,
        *(flag for key in ("HF_TOKEN", *secrets) for flag in ("--secrets", key)),
        "-e", f"PYTHONPATH={CHECKOUT}",
        "-e", "PYTHONUNBUFFERED=1",
        "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e", "HALO_IN_CONTAINER=1",
        "-v", f"{checkout}:{CHECKOUT}:ro",
        "-v", f"{inputs}:{INPUTS}:ro",
        "-v", f"hf://buckets/{bucket}:{OUTPUTS}:ro",
        IMAGES[kind],
        "bash", "-c", command,
    ]  # fmt: skip


def _submit(argv: list[str], *, preview: bool) -> None:
    argv.insert(3, "--dry-run" if preview else "--detach")
    print(f"$ {shlex.join(argv)}", flush=True)
    subprocess.run(argv, check=True)


def _run_step(args: argparse.Namespace) -> None:
    """Build the step's command, stage the checkout and the input files, and submit the job."""
    secrets: tuple[str, ...] = ()
    files: list[Path] = []
    if args.kind == "generate":
        secrets = (args.api_key_env,)
        files = [args.tasks]
        command = generate_command(args.bucket, args.run, args.tasks.name, args.extra)
    elif args.kind == "train":
        files = [args.data]
        command = train_command(
            args.bucket, args.run, args.method, args.recipe, args.data.name, args.extra, merge=args.merge
        )
    elif args.kind == "merge":
        command = merge_command(args.bucket, args.run, args.adapter)
    else:
        command = eval_command(args.bucket, args.run, args.model, args.seeds, panel=args.panel)
    for key in ("HF_TOKEN", *secrets):
        require_api_key(key)
    with (
        tempfile.TemporaryDirectory(prefix="ft-inkling-checkout-") as checkout,
        tempfile.TemporaryDirectory(prefix="ft-inkling-inputs-") as inputs,
    ):
        _stage_checkout(Path(checkout))
        for path in files:
            shutil.copy(path.expanduser(), Path(inputs) / path.name)
        argv = build_step_job(
            args.kind,
            bucket=args.bucket,
            run=args.run,
            command=command,
            timeout=args.timeout,
            checkout=Path(checkout),
            inputs=Path(inputs),
            secrets=secrets,
        )
        _submit(argv, preview=args.preview)


def _run_pipeline(args: argparse.Namespace) -> None:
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
            pipeline_args=args.extra,
        )
        _submit(argv, preview=args.preview)


def _stage_model(args: argparse.Namespace) -> None:
    print(f"staged {', '.join(stage_model(args.source, args.target))} into {args.target}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)

    def job(name: str, timeout: str, help_text: str) -> argparse.ArgumentParser:
        sub = kinds.add_parser(name, help=help_text)
        sub.add_argument("--bucket", required=True, help="<namespace>/<bucket> the job reads and writes")
        sub.add_argument("--run", required=True, help="names the job and its output folder")
        sub.add_argument("--timeout", default=timeout, help="a number with one unit, for example 90m")
        sub.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
        sub.set_defaults(handler=_run_step, extra=[])
        return sub

    generate = job("generate", "3h", "answer tasks through an OpenAI-compatible API (cli.py generate)")
    generate.add_argument("--tasks", type=Path, required=True, help="local task file, staged into the job")
    generate.add_argument("--api_key_env", default="OPENROUTER_API_KEY", help="the key passed as a job secret")
    generate.add_argument("extra", nargs=argparse.REMAINDER, help="after --: cli.py generate's arguments")

    train = job("train", "120m", "Halo SFT or DPO on one H200, optionally merged into the release")
    train.add_argument("--method", choices=sorted(TRAIN_SCRIPTS), required=True)
    train.add_argument("--recipe", required=True, help="recipe path in the checkout")
    train.add_argument("--data", type=Path, required=True, help="local training rows, staged into the job")
    train.add_argument("--merge", action="store_true", help="also fold the adapter into the release")
    train.add_argument("extra", nargs=argparse.REMAINDER, help="after --: overrides for the training script")

    merge = job("merge", "90m", "fold a saved adapter into the release on a CPU flavor")
    merge.add_argument("--adapter", required=True, help="the adapter's path inside the bucket, e.g. train/sft/adapter")

    evaluate = job("eval", "60m", "score a model with vllm_eval.sh on one H200")
    evaluate.add_argument(
        "--model", default=BASE_MODEL, help="a Hub id, or an adapter's or merged model's /outputs/... path"
    )
    evaluate.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    evaluate.add_argument("--panel", action="store_true", help="also answer the general regression panel")

    pipeline = kinds.add_parser("pipeline", help="run one pipeline.py step")
    pipeline.add_argument("step", choices=list(STEPS))
    pipeline.add_argument("--bucket", required=True, help="<namespace>/<bucket> holding the run directory")
    pipeline.add_argument("--inputs", type=Path, required=True, help="local directory of documents and task files")
    pipeline.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
    pipeline.add_argument("extra", nargs=argparse.REMAINDER, help="pipeline.py's own arguments")
    pipeline.set_defaults(handler=_run_pipeline)

    stage = kinds.add_parser("stage-model", help="inside a job: copy a merged model with only its indexed shards")
    stage.add_argument("source", type=Path)
    stage.add_argument("target", type=Path)
    stage.set_defaults(handler=_stage_model, extra=[])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]
    args.handler(args)


if __name__ == "__main__":
    main()
