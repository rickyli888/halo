"""Phase 2 of the constraint-following post-training of Inkling-2-Mini, one step per command, in this order:

  estimate        the bill: teacher tokens x provider price, judge events, GPU hours (no keys)
  policies        create the faithfulness policies in a White Circle environment          WHITECIRCLE_API_KEY
  teacher         answers from every teacher whose key is set (OpenRouter, Nebius when NEBIUS_API_KEY appears)
  judge-teacher   White Circle faithfulness of every teacher answer                        WHITECIRCLE_API_KEY
  sft-data        SFT rows: answers meeting every constraint that the judge found faithful
  sft             LoRA SFT on Mini, one GPU                                                 GPU
  merge-sft       fold the SFT adapter into Mini: the base of the GRPO round                GPU host (RAM)
  grpo-tasks      fresh train-split tasks for the GRPO round, plus replay tasks with a verified teacher success
  rollouts        k answers per GRPO and replay task from the SFT model, HF generate        GPU
  judge-rollouts  White Circle faithfulness of every rollout                               WHITECIRCLE_API_KEY
  grpo-data       offline GRPO groups, reward = constraint pass fraction x faithfulness, with a --replay_share of
                  groups replaying verified successes (Endogenous Forgetting in RL Post-Training, arXiv 2611.35529)
  grpo            one offline GRPO round, LoRA over the SFT model, one GPU                 GPU
  merge-grpo      fold the GRPO adapter into the SFT model: the released model              GPU host (RAM)
  eval            --eval_samples answers per eval (and fresh) task from base, SFT and GRPO   GPU
  judge-eval      White Circle faithfulness of every eval answer                           WHITECIRCLE_API_KEY
  score           base vs SFT vs GRPO: strict/loose accuracy, faithfulness, pass@1/4/8, learned/forgotten prompts
  upload          adapters, final model and datasets to HuggingFace, private unless --public  HF_TOKEN

Keys come from the environment and are never printed. Locally, scripts/constraint_following/with_keys.sh fills them
from the macOS Keychain (`security add-generic-password -a "$USER" -s NEBIUS_API_KEY -w` stores one); on Modal, the
steps read them from the Modal secret halo-ft-keys (modal_pipeline.py). A step whose key is missing stops before it
does anything. `--dry_run` runs every step with recorded fixtures in place of the APIs and the model, and prints the
training, merge and upload commands instead of running them:

    python scripts/constraint_following/pipeline.py all --dry_run --work /tmp/cf-dry-run
    scripts/constraint_following/with_keys.sh python scripts/constraint_following/pipeline.py teacher --work <dir>

Runs in the Halo image (the judge, rollout and training steps import halo); ``estimate`` and ``teacher`` also run on
a host with Python 3.12 alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/pipeline.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following.cli import KEY_SOURCES, read_jsonl, require_api_key, write_jsonl  # noqa: E402

HERE = Path(__file__).resolve().parent
SAMPLE_DIR = HERE / "sample"
POLICIES_PATH = HERE / "faithfulness_policies.json"
SFT_RECIPE = REPO_ROOT / "examples/sft/inkling2/inkling2-mini-constraints-lora.yaml"
GRPO_RECIPE = REPO_ROOT / "examples/grpo/offline/inkling2/offline-grpo-inkling2-mini-constraints-lora.yaml"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# USD per million (input, output) tokens, read 2026-12-09 from tokenfactory.nebius.com/api/public/models_info and
# openrouter.ai/api/v1/models; --price adds or overrides one for another model.
PRICES = {
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "z-ai/glm-5.4": (1.40, 4.40),
    "deepseek/deepseek-v4-pro-0813": (0.30, 4.40),
}
# HuggingFace Jobs list prices, USD per hour (`hf jobs hardware`, read 2026-12-09): the GPU steps' h200, the merges'
# cpu-performance and the API steps' cpu-upgrade (hf_jobs.py).
H200_USD_PER_HOUR = 5.00
MERGE_USD_PER_HOUR = 1.90
CPU_USD_PER_HOUR = 0.03
# Assumptions of the estimate, each a guess until the first run measures it.
CHARS_PER_TOKEN = 4.0
TEACHER_OUTPUT_TOKENS = 1500  # answer plus the teacher's reasoning, which providers bill as output
ROLLOUT_TOKENS = 700
SFT_ACCEPT_RATE = 0.6
SFT_SECONDS_PER_STEP = 50.0  # the Mini constraints recipe's step (16 packed 8k rows), measured on an H200
SFT_EPOCHS = 2
GRPO_SECONDS_PER_COMPLETION = 2.0
GRPO_KEPT_GROUPS = 0.7
MODEL_LOAD_HOURS = 0.1
MERGE_HOURS = 0.3
API_STEP_HOURS = 2.0
MODEL_CARD = """---
base_model: {base}
library_name: transformers
tags: [halo, white-circle-halo-competition, instruction-following]
---

# Inkling-2-Mini, post-trained to follow many constraints over a document

Made for the White Circle Halo Competition (track ft-inkling). {base} after LoRA SFT on teacher answers that meet
every rule and that White Circle judged faithful to the document, then one offline GRPO round on its own answers
(reward: fraction of rules met x faithfulness), both trained with Halo and merged into this bf16 checkpoint. The
two adapters are under `adapters/`. Data, tasks, eval answers and judgments: {data_repo}.
"""
DATASET_CARD = """---
tags: [halo, white-circle-halo-competition, instruction-following]
---

# Constraint following over real documents

Made for the White Circle Halo Competition (track ft-inkling). Openly licensed web pages, tasks that ask to
summarize, explain or extract from a page under 4 to 8 checkable rules, the teacher answers and SFT rows, the offline
GRPO groups, the eval answers of the base and trained models ({model_repo}) and White Circle's faithfulness
judgments of every answer. Each task row holds the page text it was asked about, so every check reruns exactly.
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class Teacher:
    """One OpenAI-compatible endpoint and model that answers the train tasks; ``name`` names its answer file."""

    name: str
    base_url: str
    key: str
    model: str


# Strong open-weight models: Nebius Token Factory's first, so its answers win a task both pass, then OpenRouter's.
DEFAULT_TEACHERS = (
    Teacher(
        name="nebius-deepseek",
        base_url=NEBIUS_BASE_URL,
        key="NEBIUS_API_KEY",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
    ),
    Teacher(name="openrouter-glm", base_url=OPENROUTER_BASE_URL, key="OPENROUTER_API_KEY", model="z-ai/glm-5.4"),
    Teacher(
        name="openrouter-deepseek",
        base_url=OPENROUTER_BASE_URL,
        key="OPENROUTER_API_KEY",
        model="deepseek/deepseek-v4-pro-0813",
    ),
)
TEACHER_KEYS = tuple(dict.fromkeys(teacher.key for teacher in DEFAULT_TEACHERS))


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    """One invocation's settings and the paths every step reads and writes under ``work``."""

    work: Path
    inputs: Path
    dry_run: bool
    teachers: tuple[Teacher, ...]
    teacher_max_tokens: int
    whitecircle_environment: str | None
    whitecircle_region: str | None
    grpo_per_document: int
    replay_share: float
    grpo_samples: int
    eval_samples: int
    rollout_batch_size: int
    rollout_tokens_per_second: float
    hf_namespace: str | None
    public: bool
    prices: dict[str, tuple[float, float]]

    def path(self, *parts: str) -> Path:
        return self.work.joinpath(*parts)

    def call(self, argv: Sequence[str], *, kind: str) -> None:
        """Run ``argv`` from the repo root. Under ``dry_run`` a ``local`` command (files only) runs as it is, a
        ``replay`` one runs with ``--dry_run`` (fixtures in place of the network or the model), and a ``heavy`` one
        (training, merge, upload) is printed only."""
        if self.dry_run and kind == "heavy":
            print(f"[dry run] would run: {' '.join(argv)}", flush=True)
            return
        argv = [*argv, "--dry_run"] if self.dry_run and kind == "replay" else list(argv)
        print(f"$ {' '.join(argv)}", flush=True)
        subprocess.run(argv, cwd=REPO_ROOT, check=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    run: Callable[[Run], None]
    keys: tuple[str, ...] = ()
    gpu: bool = False


def _python(script: str, *args: object) -> list[str]:
    return [sys.executable, str(REPO_ROOT / script), *map(str, args)]


def _keyed_teachers(run: Run) -> list[Teacher]:
    """The teachers whose key is set (every one in a dry run); stops when none is, naming every key it looked for."""
    if run.dry_run:
        return list(run.teachers)
    keyed = [teacher for teacher in run.teachers if os.environ.get(teacher.key, "").strip()]
    for teacher in run.teachers:
        if teacher not in keyed:
            print(f"skipping teacher {teacher.name} ({teacher.model}): {teacher.key} is not set")
    if not keyed:
        keys = sorted({teacher.key for teacher in run.teachers})
        raise SystemExit(f"no teacher key is set (looked for {', '.join(keys)}): {KEY_SOURCES.format(name=keys[0])}")
    return keyed


def _answered_teachers(run: Run) -> list[Teacher]:
    """The teachers whose answer file exists, in teacher order."""
    return [teacher for teacher in run.teachers if run.path("teacher", f"{teacher.name}.jsonl").exists()]


def _rollouts(run: Run, tasks: Path, model: str, out: Path, *, samples: int, seed: int, label: str) -> None:
    run.call(
        _python(
            "scripts/constraint_following/rollouts.py",
            "--tasks",
            tasks,
            "--model",
            model,
            "--label",
            label,
            "--samples",
            samples,
            "--seed",
            seed,
            "--batch_size",
            run.rollout_batch_size,
            "--out",
            out,
        ),
        kind="replay",
    )


def _eval_splits(run: Run) -> list[str]:
    return [split for split in ("eval", "fresh") if (run.inputs / f"{split}_tasks.jsonl").exists()]


def _eval_models(run: Run) -> dict[str, str]:
    return {
        "base": BASE_MODEL,
        "sft": str(_latest_checkpoint(run, run.path("sft", "run"))),
        "grpo": str(_latest_checkpoint(run, run.path("grpo", "run"))),
    }


def _latest_checkpoint(run: Run, run_dir: Path) -> Path:
    """The run's last saved step, which holds its final adapter; a dry run, which trains nothing, names a placeholder."""
    steps = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    if steps:
        return steps[-1]
    if run.dry_run:
        return run_dir / "checkpoint-last"
    raise SystemExit(f"{run_dir} holds no checkpoint-N directory: run its training step first")


def _with_dataset(recipe: Path, dataset: Path) -> str:
    """The recipe's text with its ``dataset:`` list replaced by ``dataset``."""
    text, count = re.subn(r"^dataset:\n(?:- .*\n)+", f"dataset:\n- {dataset}\n", recipe.read_text(), flags=re.M)
    if count != 1:
        raise SystemExit(f"{recipe} has no single `dataset:` list to point at {dataset}")
    return text


def _parse_term(tool_output: str, environment_id: str) -> dict:
    """The faithfulness term (environment, policy ids, region) from create_whitecircle_policies.py's rewards block."""
    match = re.search(r"name: faithfulness\n(?P<body>(?:    .*\n?)+)", tool_output)
    if match is None:
        raise SystemExit(f"no faithfulness term in the policy tool's output:\n{tool_output}")
    body = match["body"]
    policies = re.search(r"policies: \[(.*)\]", body)
    region = re.search(r"region: (\w+)", body)
    return {
        "environment_id": environment_id,
        "policies": [policy.strip() for policy in policies[1].split(",")] if policies else [],
        "region": region[1] if region else "us",
    }


def _replay_count(run: Run, grpo_tasks: int) -> int:
    """Replay prompts that make ``replay_share`` of the round's prompts beside ``grpo_tasks`` fresh ones."""
    return math.ceil(grpo_tasks * run.replay_share / (1 - run.replay_share))


def _stable_order(task_id: str) -> str:
    return hashlib.sha256(f"replay:{task_id}".encode()).hexdigest()


# --- Steps


def estimate(run: Run) -> None:
    """Print the expected bill of every paid step from the task files and the constants above."""
    train = read_jsonl(run.inputs / "train_tasks.jsonl")
    prompt_tokens = sum(len(row["messages"][0]["content"]) for row in train) / CHARS_PER_TOKEN
    per_document = len(train) / max(1, len({row["document_id"] for row in train}))
    grpo_tasks = int(len(train) / per_document * run.grpo_per_document)
    replay_tasks = _replay_count(run, grpo_tasks)
    eval_tasks = sum(len(read_jsonl(run.inputs / f"{split}_tasks.jsonl")) for split in _eval_splits(run))
    lines = [f"{len(train)} train tasks, ~{prompt_tokens / len(train):,.0f} prompt tokens each (chars / 4)", ""]
    total = 0.0
    for teacher in run.teachers:
        name, model = teacher.name, teacher.model
        price = run.prices.get(model)
        output_tokens = len(train) * TEACHER_OUTPUT_TOKENS
        if price is None:
            lines.append(f"teacher {name} {model}: no price known, pass --price {model}=IN,OUT (USD per 1M tokens)")
            continue
        cost = prompt_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1]
        total += cost
        lines.append(
            f"teacher {name} {model}: {prompt_tokens / 1e6:.1f}M in x ${price[0]} + {output_tokens / 1e6:.1f}M out x "
            f"${price[1]} = ${cost:,.2f}"
        )
    rollouts = (grpo_tasks + replay_tasks) * run.grpo_samples
    eval_rows = eval_tasks * run.eval_samples * 3
    events = 2 * (2 * len(train) + rollouts + eval_rows)
    lines += [
        "",
        f"White Circle: ~{events:,} events (prompt + answer per judged answer): {2 * len(train):,} teacher answers, "
        f"{rollouts:,} rollouts ({replay_tasks} of the {grpo_tasks + replay_tasks} prompts replay), {eval_rows:,} eval answers; no public price, check the account's billing",
        "",
    ]
    sft_rows = len(train) * SFT_ACCEPT_RATE
    sft_steps = math.ceil(sft_rows * (prompt_tokens / len(train) + 700) / 8192 / 16) * SFT_EPOCHS
    sft_hours = sft_steps * SFT_SECONDS_PER_STEP / 3600 + MODEL_LOAD_HOURS
    grpo_hours = rollouts * GRPO_KEPT_GROUPS * GRPO_SECONDS_PER_COMPLETION / 3600 + MODEL_LOAD_HOURS
    job_rows = [
        (
            "sft",
            sft_hours,
            H200_USD_PER_HOUR,
            f"{sft_rows:,.0f} rows at {SFT_ACCEPT_RATE:.0%} acceptance, {sft_steps} steps",
        ),
        (
            "merge-sft + merge-grpo",
            2 * MERGE_HOURS,
            MERGE_USD_PER_HOUR,
            "two bf16 merges of the 52.8 GB model, on CPU",
        ),
        (
            "grpo",
            grpo_hours,
            H200_USD_PER_HOUR,
            f"{rollouts * GRPO_KEPT_GROUPS:,.0f} completions at {GRPO_SECONDS_PER_COMPLETION} s",
        ),
    ]
    for name, rows, loads in (("rollouts", rollouts, 2), ("eval", eval_rows, 3 * len(_eval_splits(run)))):
        hours = rows * ROLLOUT_TOKENS / (run.rollout_tokens_per_second * 3600) + MODEL_LOAD_HOURS * loads
        basis = f"{rows:,} answers x {ROLLOUT_TOKENS} tokens at {run.rollout_tokens_per_second:g} tok/s"
        job_rows.append((name, hours, H200_USD_PER_HOUR, basis))
    job_rows.append(("API steps", 5 * API_STEP_HOURS, CPU_USD_PER_HOUR, "teacher and judge jobs, at most"))
    for name, hours, rate, basis in job_rows:
        total += hours * rate
        lines.append(f"job {name}: {hours:.1f} h x ${rate:.2f}/h = ${hours * rate:,.2f} ({basis})")
    lines += ["", f"total without White Circle: ~${total:,.2f}"]
    print("\n".join(lines))


def policies(run: Run) -> None:
    if run.whitecircle_environment is None:
        raise SystemExit("pass --whitecircle_environment <id> (the environment id on the White Circle dashboard)")
    term_path = run.path("whitecircle_term.json")
    if run.dry_run:
        print(f"[dry run] would create {POLICIES_PATH.name} in {run.whitecircle_environment}")
        term = {"environment_id": run.whitecircle_environment, "policies": ["dry-run-1", "dry-run-2"], "region": "us"}
    else:
        argv = _python(
            "scripts/before_training/create_whitecircle_policies.py",
            "--environment-id",
            run.whitecircle_environment,
            "--policies",
            POLICIES_PATH,
            *(("--region", run.whitecircle_region) if run.whitecircle_region else ()),
        )
        print(f"$ {' '.join(argv)}", flush=True)
        output = subprocess.run(argv, cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout
        print(output)
        term = _parse_term(output, run.whitecircle_environment)
    term_path.parent.mkdir(parents=True, exist_ok=True)
    term_path.write_text(json.dumps(term, indent=2) + "\n")
    print(f"wrote {term_path}")


def teacher(run: Run) -> None:
    """Each keyed teacher answers every train task; each row records its provider and model."""
    for each in _keyed_teachers(run):
        run.call(
            _python(
                "scripts/constraint_following/cli.py",
                "generate",
                "--tasks",
                run.inputs / "train_tasks.jsonl",
                "--out",
                run.path("teacher", f"{each.name}.jsonl"),
                "--base_url",
                each.base_url,
                "--model",
                each.model,
                "--provider",
                each.name,
                "--api_key_env",
                each.key,
                "--max_tokens",
                run.teacher_max_tokens,
                "--temperature",
                0.6,
            ),
            kind="replay",
        )


def _judge(run: Run, tasks: Path, answers: Path, out: Path) -> None:
    run.call(
        _python(
            "scripts/constraint_following/faithfulness.py",
            "--tasks",
            tasks,
            "--answers",
            answers,
            "--term",
            run.path("whitecircle_term.json"),
            "--out",
            out,
        ),
        kind="replay",
    )


def judge_teacher(run: Run) -> None:
    for name in (teacher.name for teacher in _answered_teachers(run)):
        _judge(
            run,
            run.inputs / "train_tasks.jsonl",
            run.path("teacher", f"{name}.jsonl"),
            run.path("judgments", f"teacher-{name}.jsonl"),
        )


def sft_data(run: Run) -> None:
    names = [teacher.name for teacher in _answered_teachers(run)]
    run.call(
        _python(
            "scripts/constraint_following/cli.py",
            "sft",
            "--tasks",
            run.inputs / "train_tasks.jsonl",
            "--answers",
            *(run.path("teacher", f"{name}.jsonl") for name in names),
            "--judgments",
            *(run.path("judgments", f"teacher-{name}.jsonl") for name in names),
            "--out",
            run.path("sft", "sft.jsonl"),
        ),
        kind="local",
    )


def sft(run: Run) -> None:
    config = run.path("sft", "config.yaml")
    config.write_text(_with_dataset(SFT_RECIPE, run.path("sft", "sft.jsonl")))
    run.call(
        _python("scripts/training/sft.py", config, f"--output_dir={run.path('sft', 'run')}", "--report_to=none"),
        kind="heavy",
    )


def _merge(run: Run, adapter_dir: Path, output_dir: Path) -> None:
    run.call(
        _python(
            "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter_dir, "--output_dir", output_dir
        ),
        kind="heavy",
    )


def merge_sft(run: Run) -> None:
    _merge(run, _latest_checkpoint(run, run.path("sft", "run")), run.path("sft", "merged"))


def grpo_tasks(run: Run) -> None:
    """Fresh tasks on the training documents from another seed, so the round samples rules the SFT data did not hold,
    and the replay tasks: SFT prompts with a verified teacher success, ``replay_share`` of the round's prompts."""
    tasks = run.path("grpo", "tasks.jsonl")
    run.call(
        _python(
            "scripts/constraint_following/cli.py",
            "build",
            "--documents",
            run.inputs / "documents.jsonl",
            "--split",
            "train",
            "--per_document",
            run.grpo_per_document,
            "--seed",
            1,
            "--out",
            tasks,
        ),
        kind="local",
    )
    verified = {row["task_id"] for row in read_jsonl(run.path("sft", "sft.jsonl"))}
    candidates = sorted(
        (row for row in read_jsonl(run.inputs / "train_tasks.jsonl") if row["task_id"] in verified),
        key=lambda row: _stable_order(row["task_id"]),
    )
    replay = candidates[: _replay_count(run, len(read_jsonl(tasks)))]
    count = write_jsonl(run.path("grpo", "replay_tasks.jsonl"), replay)
    print(f"wrote {count} replay tasks of {len(candidates)} with a verified success")


def rollouts(run: Run) -> None:
    for name in ("tasks", "replay_tasks"):
        _rollouts(
            run,
            run.path("grpo", f"{name}.jsonl"),
            str(run.path("sft", "merged")),
            run.path("grpo", f"rollouts-{name}.jsonl"),
            samples=run.grpo_samples,
            seed=0,
            label="sft",
        )


def judge_rollouts(run: Run) -> None:
    for name in ("tasks", "replay_tasks"):
        _judge(
            run,
            run.path("grpo", f"{name}.jsonl"),
            run.path("grpo", f"rollouts-{name}.jsonl"),
            run.path("judgments", f"rollouts-{name}.jsonl"),
        )


def grpo_data(run: Run) -> None:
    """The round's groups: the scored rollouts of the fresh tasks, whose passing answers are the SFT model's own
    verified successes, and the replay groups, where each replay task's teacher success joins the SFT model's scored
    rollouts at reward 1, so solved prompts keep a positive example (Endogenous Forgetting in RL Post-Training,
    arXiv 2611.35529). Replay groups are cut to ``replay_share`` of the rows."""
    for name, positives in (("tasks", ()), ("replay_tasks", ("--positives", run.path("sft", "sft.jsonl")))):
        run.call(
            _python(
                "scripts/constraint_following/cli.py",
                "grpo",
                "--tasks",
                run.path("grpo", f"{name}.jsonl"),
                "--answers",
                run.path("grpo", f"rollouts-{name}.jsonl"),
                "--judgments",
                run.path("judgments", f"rollouts-{name}.jsonl"),
                *positives,
                "--out",
                run.path("grpo", f"rows-{name}.jsonl"),
            ),
            kind="local",
        )
    scored = read_jsonl(run.path("grpo", "rows-tasks.jsonl"))
    replayed = sorted(
        read_jsonl(run.path("grpo", "rows-replay_tasks.jsonl")), key=lambda row: _stable_order(row["task_id"])
    )
    kept = replayed[: _replay_count(run, len(scored))]
    count = write_jsonl(run.path("grpo", "rows.jsonl"), [*scored, *kept])
    print(f"wrote {count} groups to {run.path('grpo', 'rows.jsonl')}: {len(scored)} scored, {len(kept)} replay")


def grpo(run: Run) -> None:
    config = run.path("grpo", "config.yaml")
    config.write_text(_with_dataset(GRPO_RECIPE, run.path("grpo", "rows.jsonl")))
    run.call(
        _python(
            "scripts/training/grpo/offline.py",
            config,
            f"--model_name_or_path={run.path('sft', 'merged')}",
            f"--output_dir={run.path('grpo', 'run')}",
            "--report_to=none",
        ),
        kind="heavy",
    )


def merge_grpo(run: Run) -> None:
    _merge(run, _latest_checkpoint(run, run.path("grpo", "run")), run.path("final"))


def evaluate(run: Run) -> None:
    """``eval_samples`` answers per prompt from each model, for pass@k and the per-prompt transitions."""
    for split in _eval_splits(run):
        for name, model in _eval_models(run).items():
            _rollouts(
                run,
                run.inputs / f"{split}_tasks.jsonl",
                model,
                run.path("eval", split, f"{name}.jsonl"),
                samples=run.eval_samples,
                seed=0,
                label=name,
            )


def judge_eval(run: Run) -> None:
    for split in _eval_splits(run):
        for name in _eval_models(run):
            _judge(
                run,
                run.inputs / f"{split}_tasks.jsonl",
                run.path("eval", split, f"{name}.jsonl"),
                run.path("judgments", "eval", split, f"{name}.jsonl"),
            )


def score(run: Run) -> None:
    """Base vs SFT vs GRPO per split: strict and loose prompt- and instruction-level accuracy, faithfulness, pass@k,
    and the prompts each training stage learned or forgot."""
    ks = [k for k in (1, 4, 8) if k <= run.eval_samples]
    for split in _eval_splits(run):
        models = [
            flag
            for name in _eval_models(run)
            for flag in (
                "--model",
                name,
                run.path("eval", split, f"{name}.jsonl"),
                run.path("judgments", "eval", split, f"{name}.jsonl"),
            )
        ]
        run.call(
            _python(
                "scripts/constraint_following/cli.py",
                "report",
                "--tasks",
                run.inputs / f"{split}_tasks.jsonl",
                *models,
                "--ks",
                *ks,
                "--compare",
                "base:sft",
                "sft:grpo",
                "--json",
                run.path("eval", f"report-{split}.json"),
            ),
            kind="local",
        )


def upload(run: Run) -> None:
    """The released model (with both adapters beside it) and the data, each to its own Hub repo."""
    if run.hf_namespace is None:
        raise SystemExit("pass --hf_namespace <user or org> for the HuggingFace repos")
    private = [] if run.public else ["--private"]
    model_repo = f"{run.hf_namespace}/Inkling-2-Mini-constraints"
    data_repo = f"{run.hf_namespace}/inkling-2-mini-constraints-data"
    cards = run.path("cards")
    cards.mkdir(parents=True, exist_ok=True)
    (cards / "model.md").write_text(MODEL_CARD.format(base=BASE_MODEL, data_repo=data_repo))
    (cards / "dataset.md").write_text(DATASET_CARD.format(model_repo=model_repo))
    uploads = [
        (model_repo, "model", run.path("final"), "."),
        (model_repo, "model", _latest_checkpoint(run, run.path("sft", "run")), "adapters/sft"),
        (model_repo, "model", _latest_checkpoint(run, run.path("grpo", "run")), "adapters/grpo"),
        (model_repo, "model", cards / "model.md", "README.md"),
        (data_repo, "dataset", run.inputs, "tasks"),
        (data_repo, "dataset", run.path("sft"), "sft"),
        (data_repo, "dataset", run.path("grpo"), "grpo"),
        (data_repo, "dataset", run.path("eval"), "eval"),
        (data_repo, "dataset", run.path("judgments"), "judgments"),
        (data_repo, "dataset", cards / "dataset.md", "README.md"),
    ]
    excluded = ("*.yaml", "run/*", "merged/*", "optimizer.pt", "scheduler.pt", "rng_state*.pth", "README.md")
    for repo, repo_type, source, path_in_repo in uploads:
        excludes = [] if source.is_file() else [flag for pattern in excluded for flag in ("--exclude", pattern)]
        run.call(
            ["hf", "upload", repo, str(source), path_in_repo, "--repo-type", repo_type, *private, *excludes],
            kind="heavy",
        )


STEPS = {
    "estimate": Step(run=estimate),
    "policies": Step(run=policies, keys=("WHITECIRCLE_API_KEY",)),
    "teacher": Step(run=teacher),  # needs any one teacher's key: _keyed_teachers
    "judge-teacher": Step(run=judge_teacher, keys=("WHITECIRCLE_API_KEY",)),
    "sft-data": Step(run=sft_data),
    "sft": Step(run=sft, gpu=True),
    "merge-sft": Step(run=merge_sft, gpu=True),
    "grpo-tasks": Step(run=grpo_tasks),
    "rollouts": Step(run=rollouts, gpu=True),
    "judge-rollouts": Step(run=judge_rollouts, keys=("WHITECIRCLE_API_KEY",)),
    "grpo-data": Step(run=grpo_data),
    "grpo": Step(run=grpo, gpu=True),
    "merge-grpo": Step(run=merge_grpo, gpu=True),
    "eval": Step(run=evaluate, gpu=True),
    "judge-eval": Step(run=judge_eval, keys=("WHITECIRCLE_API_KEY",)),
    "score": Step(run=score),
    "upload": Step(run=upload, keys=("HF_TOKEN",)),
}


def _price(spec: str) -> tuple[str, tuple[float, float]]:
    model, prices = spec.rsplit("=", 1)
    prompt, completion = prices.split(",")
    return model, (float(prompt), float(completion))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=[*STEPS, "all"], help="one step, or every step in order")
    parser.add_argument("--work", type=Path, required=True, help="the run's directory (on a large volume)")
    parser.add_argument("--inputs", type=Path, help="documents and task files (default: <work>/data)")
    parser.add_argument("--dry_run", action="store_true", help="fixtures for every API and the model, train nothing")
    parser.add_argument(
        "--teacher",
        nargs=4,
        action="append",
        metavar=("NAME", "BASE_URL", "KEY_ENV", "MODEL"),
        help="an OpenAI-compatible teacher; repeat for several (default: DEFAULT_TEACHERS, each skipped without its key)",
    )
    parser.add_argument("--price", action="append", default=[], help="MODEL=IN,OUT USD per 1M tokens for the estimate")
    parser.add_argument("--teacher_max_tokens", type=int, default=8192, help="room for a reasoning teacher's thinking")
    parser.add_argument("--whitecircle_environment", help="the environment the faithfulness policies attach to")
    parser.add_argument("--whitecircle_region", choices=("us", "eu"), help="default: inferred from the key prefix")
    parser.add_argument("--grpo_per_document", type=int, default=1, help="fresh GRPO tasks per training document")
    parser.add_argument(
        "--replay_share",
        type=float,
        default=0.25,
        help="share of the GRPO round's prompts that replay a verified success",
    )
    parser.add_argument("--grpo_samples", type=int, default=8, help="rollouts per GRPO task")
    parser.add_argument("--eval_samples", type=int, default=8, help="answers per eval prompt, for pass@1/4/8")
    parser.add_argument("--rollout_batch_size", type=int, default=8)
    parser.add_argument(
        "--rollout_tokens_per_second", type=float, default=150.0, help="the estimate's HF generate throughput"
    )
    parser.add_argument("--hf_namespace", help="HuggingFace user or org of the uploaded repos")
    parser.add_argument("--public", action="store_true", help="create the HuggingFace repos public")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    inputs = args.inputs or args.work / "data"
    if args.dry_run and not inputs.exists():
        shutil.copytree(SAMPLE_DIR, inputs)
        print(f"[dry run] copied the sample documents and tasks into {inputs}")
    run = Run(
        work=args.work,
        inputs=inputs,
        dry_run=args.dry_run,
        teachers=tuple(
            Teacher(name=name, base_url=base_url, key=key, model=model) for name, base_url, key, model in args.teacher
        )
        if args.teacher
        else DEFAULT_TEACHERS,
        teacher_max_tokens=args.teacher_max_tokens,
        whitecircle_environment=args.whitecircle_environment or ("dry-run-environment" if args.dry_run else None),
        whitecircle_region=args.whitecircle_region,
        grpo_per_document=args.grpo_per_document,
        replay_share=args.replay_share,
        grpo_samples=args.grpo_samples,
        eval_samples=args.eval_samples,
        rollout_batch_size=args.rollout_batch_size,
        rollout_tokens_per_second=args.rollout_tokens_per_second,
        hf_namespace=args.hf_namespace or ("dry-run" if args.dry_run else None),
        public=args.public,
        prices={**PRICES, **dict(_price(spec) for spec in args.price)},
    )
    names = list(STEPS) if args.step == "all" else [args.step]
    if not args.dry_run:
        for name in names:
            for key in STEPS[name].keys:
                require_api_key(key)
    for name in names:
        print(f"=== {name}", flush=True)
        for sub in ("teacher", "judgments", "sft", "grpo", "eval"):
            run.path(sub).mkdir(parents=True, exist_ok=True)
        STEPS[name].run(run)


if __name__ == "__main__":
    main()
