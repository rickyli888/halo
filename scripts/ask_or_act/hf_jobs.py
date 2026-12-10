"""Ask-or-act GPU steps as HuggingFace Jobs. ``eval`` runs the CPU tests, then eval_proactive.py, in the Halo Hopper
image; ``sample`` runs sample.py's generation in Halo's vLLM image; ``train`` runs the offline GRPO recipe at EP=2 on
two GPUs over ``/outputs/grpo/<name>.jsonl``, checkpoints on the job's disk, copied to ``/outputs/grpo/<name>-run``
when it ends; ``whitecircle`` scores each ``/outputs/whitecircle/<name>-queue-NNN.jsonl`` chunk with
whitecircle_reward.yaml into ``<name>-scored-NNN.jsonl`` on a CPU flavor, in order, skipping chunks already scored; ``pair`` runs the eval
on the base model and then with ``--adapter`` over it, same items and seeds, and writes the paired ``compare`` to
``/outputs/eval/<name>/compare.json``. The job runs this checkout's tracked and new files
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
import re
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
TIMEOUTS = {
    "eval": "45m",
    "pair": "75m",
    "sample": "90m",
    "train": "75m",
    "sft": "45m",
    "smpo": "45m",
    "whitecircle": "3h",
}
FLAVORS = {
    "eval": "h200",
    "pair": "h200",
    "sample": "h200",
    "train": "h200x2",
    "sft": "h200x2",
    "smpo": "h200x2",
    "whitecircle": "cpu-upgrade",
}
SECRETS = {"whitecircle": ("HF_TOKEN", "WHITECIRCLE_API_KEY")}
IMAGES = dict.fromkeys(TIMEOUTS, HALO_IMAGE) | {"sample": VLLM_IMAGE}
# step -> (bucket folder, training script, recipe, the recipe's placeholder dataset line the job replaces)
TRAINING = {
    "train": (
        "grpo",
        "scripts/training/grpo/offline.py",
        "examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-ask-or-act-lora-ep2.yaml",
        "scripts/ask_or_act/sample/grpo.jsonl",
    ),
    "sft": (
        "sft",
        "scripts/training/sft.py",
        "examples/sft/gemma4/gemma4-26b-a4b-ask-or-act-lora-ep2.yaml",
        "scripts/ask_or_act/sample/sft.jsonl",
    ),
    "smpo": (
        "smpo",
        "scripts/training/preference/smpo.py",
        "examples/preference/gemma4/smpo-gemma4-26b-a4b-ask-or-act-lora-ep2.yaml",
        "scripts/ask_or_act/sample/smpo.jsonl",
    ),
}
HUB_BASE = "google/gemma-4-26B-A4B-it"
# The sanity sample an SFT or SMPO job runs on its adapter before any full eval is paid for.
SANITY_ARGS = ("--kinds", "act", "--limit", "20", "--panels", "gsm8k", "--panel_size", "20", "--seeds", "0")


def step_command(step: str, name: str, script_args: Sequence[str]) -> str:
    if step == "eval":
        return (
            f"cd {CHECKOUT} && python -m pytest -q -p no:cacheprovider tests/cpu/ask_or_act && "
            f"python scripts/ask_or_act/eval_proactive.py run --output_dir {OUTPUTS}/eval/{name} "
            + shlex.join(script_args)
        )
    if step == "pair":
        if "--adapter" not in script_args:
            raise SystemExit("the pair step needs --adapter <dir or hub id> after --")
        at = script_args.index("--adapter")
        adapter, shared = script_args[at + 1], [*script_args[:at], *script_args[at + 2 :]]
        run_dir, evaluate = f"{OUTPUTS}/eval/{name}", "python scripts/ask_or_act/eval_proactive.py"
        return (
            f"cd {CHECKOUT} && python -m pytest -q -p no:cacheprovider tests/cpu/ask_or_act && "
            f"{evaluate} run --output_dir {run_dir}/base {shlex.join(shared)} && "
            f"{evaluate} run --output_dir {run_dir}/adapter --adapter {shlex.quote(adapter)} {shlex.join(shared)} && "
            f"{evaluate} compare {run_dir}/base {run_dir}/adapter > {run_dir}/compare.json && cat {run_dir}/compare.json"
        )
    if step == "whitecircle":
        prefix = f"{OUTPUTS}/whitecircle/{name}"
        # score_offline_grpo.py rewrites its output from the start, so a chunk is the unit a stopped job keeps.
        return (
            f"cd {CHECKOUT} && for queue in {prefix}-queue-*.jsonl; do scored=${{queue/-queue-/-scored-}}; "
            f'[ -s "$scored" ] || python scripts/before_training/score_offline_grpo.py '
            f'scripts/ask_or_act/whitecircle_reward.yaml --input "$queue" --output "$scored" || exit 1; done'
        )
    if step == "sample":
        return (
            f"cd {CHECKOUT} && python3 scripts/ask_or_act/sample.py generate --out_dir {OUTPUTS}/samples/{name} "
            + (shlex.join(script_args))
        )
    for override in script_args:
        if not re.match(r"--\w+=", override):
            raise SystemExit(f"the {step} step takes overrides as --key=value, got {override!r}")
    folder, script, recipe, placeholder = TRAINING[step]
    dataset, config, run_dir = f"{OUTPUTS}/{folder}/{name}.jsonl", f"/tmp/{name}.yaml", f"/tmp/{folder}-{name}"
    # `dataset` cannot be overridden on the command line, so the job writes the recipe with its own data path.
    command = (
        f"cd {CHECKOUT} && test -s {dataset} && sed 's#^- {placeholder}$#- {dataset}#' {recipe} > {config} "
        f"&& grep -q '^- {dataset}$' {config} && torchrun --nproc_per_node=2 {script} {config} "
        f"--report_to=none --output_dir={run_dir} {shlex.join(script_args)}; code=$?; "
        f"mkdir -p {OUTPUTS}/{folder} && rm -rf {OUTPUTS}/{folder}/{name}-run && "
        f"cp -r {run_dir} {OUTPUTS}/{folder}/{name}-run"
    )
    if step == "train":
        return f"{command}; exit $code"
    # The saved adapter names the job's local snapshot as its base; the Hub id (revision kept) loads anywhere.
    # The last save holds the adapter: a checkpoint-N directory, or the run's root when no step save ran.
    adapter = f'$(dirname "$(find {OUTPUTS}/{folder}/{name}-run -name adapter_config.json | sort -V | tail -1)")'
    return (
        f"{command}; [ $code = 0 ] || exit $code; adapter={adapter} && "
        f"python -c \"import json,sys; p=sys.argv[1]+'/adapter_config.json'; c=json.load(open(p)); "
        f"c['base_model_name_or_path']='{HUB_BASE}'; json.dump(c,open(p,'w'),indent=2)\" \"$adapter\" && "
        f'python scripts/ask_or_act/eval_proactive.py run --adapter "$adapter" '
        f"--output_dir {OUTPUTS}/eval/{name}-sanity {shlex.join(SANITY_ARGS)}"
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
        *(flag for key in SECRETS.get(step, ("HF_TOKEN",)) for flag in ("--secrets", key)),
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
        IMAGES[step],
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
    parser.add_argument("--flavor", default=None, help="default: the step's entry in FLAVORS")
    parser.add_argument("--timeout", default=None, help="default: the step's entry in TIMEOUTS")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="<namespace>/<bucket> mounted at /outputs")
    parser.add_argument("--preview", action="store_true", help="print the resolved job, submit nothing")
    args, script_args = parser.parse_known_args(argv)
    if script_args[:1] == ["--"]:
        script_args = script_args[1:]
    for key in SECRETS.get(args.step, ("HF_TOKEN",)):
        if not os.environ.get(key, "").strip():
            raise SystemExit(f"{key} is not set; export it from the Keychain first (see this script's docstring)")
    with tempfile.TemporaryDirectory(prefix="ft-gemma-checkout-") as staged:
        _stage_checkout(Path(staged))
        argv_ = build_job(
            args.step,
            name=args.name,
            flavor=args.flavor or FLAVORS[args.step],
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
