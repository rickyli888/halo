"""pipeline.py's steps on Modal, in the Halo image with this checkout: the GPU steps on one B200, the rest in a CPU
container, the run directory on the halo-runs volume and the keys from the Modal secret halo-ft-keys (create it on
the Modal dashboard with HF_TOKEN, NEBIUS_API_KEY, OPENROUTER_API_KEY and WHITECIRCLE_API_KEY). Deploy, then spawn a
step: it runs on when this client exits, and its log is written to <work>/logs/.

    modal deploy scripts/constraint_following/modal_pipeline.py
    python scripts/constraint_following/modal_pipeline.py teacher [pipeline.py options]

`HALO_FT_WITHOUT_KEYS=1 modal deploy ...` deploys without the secret, for dry runs before it exists. A spawn with
`--command` runs any command in the checkout instead, on the CPU container unless `--gpu` is given.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import modal

CHECKOUT = "/root/ft"
# Modal copies this file alone to /root in the container, where the checkout sits at CHECKOUT.
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(CHECKOUT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following.pipeline import STEPS  # noqa: E402

APP_NAME = "halo-ft-inkling-constraints"
VOLUME_ROOT = "/mnt/halo"
WORK = f"{VOLUME_ROOT}/ft-inkling-constraints"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
STEP_TIMEOUT_S = 24 * 3600

# Read again in the container, from the image's environment, so both sides declare the same dependencies.
WITHOUT_KEYS = os.environ.get("HALO_FT_WITHOUT_KEYS", "0")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "HALO_FT_WITHOUT_KEYS": WITHOUT_KEYS,
            "PYTHONPATH": CHECKOUT,
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "TMPDIR": "/tmp",
        }
    )
    .add_local_dir(
        REPO_ROOT, CHECKOUT, ignore=[".git", "**/__pycache__", "**/.pytest_cache", ".ruff_cache", "checkpoints"]
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secrets = [] if WITHOUT_KEYS == "1" else [modal.Secret.from_name("halo-ft-keys")]
app = modal.App(APP_NAME, image=image)


def _run(argv: list[str], label: str) -> str:
    """Run ``argv`` in the checkout, streaming its output into the log on the volume; returns the log's tail."""
    logs = Path(WORK) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.log"
    print(f"$ {shlex.join(argv)}  (log: {log_path})", flush=True)
    with (
        log_path.open("w") as log,
        subprocess.Popen(argv, cwd=CHECKOUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
        log.write(f"[exit {code}]\n")
    volume.commit()
    return f"{log_path.read_text()[-20000:]}"


@app.function(volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=STEP_TIMEOUT_S, cpu=8, memory=131072)
def cpu(argv: list[str], label: str) -> str:
    return _run(argv, label)


@app.function(gpu="B200", volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=STEP_TIMEOUT_S, cpu=8, memory=262144)
def gpu(argv: list[str], label: str) -> str:
    return _run(argv, label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", choices=[*STEPS, "all"])
    parser.add_argument("--command", help="run this shell command in the checkout instead of a step")
    parser.add_argument("--gpu", action="store_true", help="run --command on the B200 container")
    parser.add_argument("--no_wait", action="store_true", help="print the call id and return")
    args, pipeline_args = parser.parse_known_args()
    if args.command:
        argv, label, on_gpu = ["bash", "-lc", args.command], "command", args.gpu
    else:
        argv = ["python", "scripts/constraint_following/pipeline.py", args.step, "--work", WORK, *pipeline_args]
        # `all` runs every step in one container, which only a dry run can do on the CPU one.
        label = args.step
        on_gpu = STEPS[args.step].gpu if args.step != "all" else "--dry_run" not in pipeline_args
    call = modal.Function.from_name(APP_NAME, "gpu" if on_gpu else "cpu").spawn(argv, label)
    print(f"spawned {label} on {'B200' if on_gpu else 'CPU'}: {call.object_id}", flush=True)
    if not args.no_wait:
        print(call.get(timeout=STEP_TIMEOUT_S))


if __name__ == "__main__":
    main()
