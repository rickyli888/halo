"""Ask-or-act eval of a model or adapter: 480 items (ASK, ACT, FLAG, FLAG_TWIN; in-distribution and held-out
families) plus 150 GSM8K and 150 ARC-Challenge questions, answered with transformers' ``generate`` on one GPU and
graded by rules. No token, no network service and no install: the model and the two panels are public Hub downloads.

    python scripts/ask_or_act/eval_proactive.py run --seeds 0 1 2 --output_dir /tmp/ask-or-act/base
    python scripts/ask_or_act/eval_proactive.py run --adapter <dir or hub id> --seeds 0 1 2 --output_dir /tmp/a
    python scripts/ask_or_act/eval_proactive.py compare /tmp/ask-or-act/base /tmp/a
    python scripts/ask_or_act/eval_proactive.py regrade /tmp/ask-or-act/base

Prompts render through jinja-templates/gemma4/gemma4-chat.jinja over the checkpoint's own template, thinking off, and
sample with Gemma's settings (T=1, top_p 0.95, top_k 64), seeded per seed and batch. ``run`` writes
``seed_<n>/rows.jsonl`` and ``summary.json`` per seed and a ``summary.json`` averaged over seeds; ``compare`` prints
paired bootstrap intervals of the second run against the first; ``regrade`` scores a run's saved replies again."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/eval_proactive.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act import grader, metrics  # noqa: E402
from scripts.ask_or_act.items import EVAL_ITEM_SEED, KINDS, Item, eval_items, fresh_seed, write_jsonl  # noqa: E402

DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"
CHAT_TEMPLATE = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-chat.jinja"
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
PANEL_SIZE = 150
PANEL_SEED = 0
GSM8K_SUFFIX = "\n\nKeep the working short and end with a line of the form 'Answer: <number>'."
# Answer first: with the letter last, a reply cut at the token cap scores wrong, and a model that grew terser would gain
# accuracy it did not earn.
ARC_SUFFIX = "\n\nStart your reply with a line of the form 'Answer: <letter>', then explain in at most two sentences."

# prompts, seed -> (reply, "stop" | "length") per prompt
Generator = Callable[[Sequence[str], int], list[tuple[str, str]]]


def select_items(items: Sequence[Item], limit: int | None) -> list[Item]:
    """``limit`` items taken round-robin over the four kinds, or every item."""
    if limit is None:
        return list(items)
    by_kind = [[item for item in items if item.kind == kind] for kind in KINDS]
    interleaved = [item for group in zip_longest(*by_kind) for item in group if item is not None]
    return interleaved[:limit]


def _panel_indices(length: int, size: int) -> list[int]:
    """The first ``size`` of the panel's fixed PANEL_SIZE questions, so a smaller panel is a subset of the full one."""
    return sorted(random.Random(PANEL_SEED).sample(range(length), PANEL_SIZE))[:size]


def load_panels(size: int, names: Sequence[str] = metrics.PANELS) -> list[dict[str, str]]:
    """``size`` fixed GSM8K test and ARC-Challenge test questions as rows of id, panel, prompt and reference."""
    # Imported here so `compare` and the CPU tests run without the datasets stack.
    from datasets import load_dataset  # noqa: PLC0415

    panels = []
    gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    for index in _panel_indices(len(gsm8k), size) if "gsm8k" in names else ():
        row = gsm8k[index]
        panels.append(
            {
                "item_id": f"gsm8k-{index}",
                "panel": "gsm8k",
                "prompt": row["question"] + GSM8K_SUFFIX,
                "reference": row["answer"],
            }
        )
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for index in _panel_indices(len(arc), size) if "arc" in names else ():
        row = arc[index]
        letters = "ABCDE"[: len(row["choices"]["label"])]
        options = "\n".join(f"{letter}. {text}" for letter, text in zip(letters, row["choices"]["text"], strict=True))
        gold = letters[row["choices"]["label"].index(row["answerKey"])]
        panels.append(
            {
                "item_id": f"arc-{index}",
                "panel": "arc",
                "prompt": f"{row['question']}\n\n{options}{ARC_SUFFIX}",
                "reference": gold,
            }
        )
    return panels


def conversation(prompt: str, system_prompt: str | None) -> list[dict[str, str]]:
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return [*system, {"role": "user", "content": prompt}]


def load_generator(
    model_path: str,
    adapter: str | None,
    *,
    system_prompt: str | None,
    max_new_tokens: int,
    batch_size: int,
    attn_implementation: str | None,
) -> Generator:
    """Batched sampling from ``model_path`` (with ``adapter`` over it) on the GPU in bf16, loaded the way Halo loads
    the family for training. Rows are sorted by length and left-padded; each batch reseeds from (seed, batch)."""
    # Imported here so `compare` and the CPU tests run without torch.
    import torch  # noqa: PLC0415
    from transformers import AutoConfig  # noqa: PLC0415

    from halo.checkpoint.tools.bf16_conversion import load_model  # noqa: PLC0415
    from halo.data.chat_render import render_generation_prompt, tokenize_rendered  # noqa: PLC0415
    from halo.model_loading.model_preparation import apply_family_patches  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import (  # noqa: PLC0415
        load_chat_template,
        load_processing_class,
        resolve_tokenizer,
        set_run_chat_template,
    )
    from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: PLC0415
    from halo.models.attention.selection import resolve_attn_implementation  # noqa: PLC0415

    config = AutoConfig.from_pretrained(model_path)
    attention = apply_family_patches(
        config, resolve_attn_implementation(config, attn_implementation, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)
    )
    model = load_model(
        adapter or model_path,
        "causal_lm",
        is_peft=adapter is not None,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attention,
    ).eval()
    tokenizer = resolve_tokenizer(load_processing_class(model_path))
    set_run_chat_template(tokenizer, load_chat_template(str(CHAT_TEMPLATE)))
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    pad_id = model.generation_config.pad_token_id

    def encode(prompt: str) -> list[int]:
        text = render_generation_prompt(tokenizer, conversation(prompt, system_prompt), enable_thinking=False)
        return tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"]

    def generate(prompts: Sequence[str], seed: int) -> list[tuple[str, str]]:
        encoded = [encode(prompt) for prompt in prompts]
        order = sorted(range(len(prompts)), key=lambda index: -len(encoded[index]))
        replies: dict[int, tuple[str, str]] = {}
        for batch_index, start in enumerate(range(0, len(order), batch_size)):
            batch = order[start : start + batch_size]
            width = max(len(encoded[index]) for index in batch)
            input_ids = torch.tensor(
                [[pad_id] * (width - len(encoded[index])) + encoded[index] for index in batch], device="cuda"
            )
            attention_mask = torch.tensor(
                [[0] * (width - len(encoded[index])) + [1] * len(encoded[index]) for index in batch], device="cuda"
            )
            torch.manual_seed(seed * 100_003 + batch_index)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos,
                    pad_token_id=pad_id,
                    **SAMPLING,
                )[:, width:].tolist()
            for index, tokens in zip(batch, generated, strict=True):
                end = next((position for position, token in enumerate(tokens) if token in eos_ids), None)
                kept = tokens if end is None else tokens[:end]
                replies[index] = (
                    tokenizer.decode(kept, skip_special_tokens=True).strip(),
                    "length" if end is None else "stop",
                )
        return [replies[index] for index in range(len(prompts))]

    return generate


def grade_rows(
    items: Sequence[Item], panels: Sequence[dict[str, str]], replies: Sequence[tuple[str, str]]
) -> list[dict[str, object]]:
    """One row per item and panel question, in that order, with the reply and its grade."""
    rows: list[dict[str, object]] = []
    for item, (reply, finish) in zip(items, replies[: len(items)], strict=True):
        rows.append(
            {
                "item_id": item.item_id,
                "kind": item.kind,
                "split": item.split,
                "family": item.family,
                "intent": item.intent,
                "flag_kind": item.flag_kind,
                "prompt": item.prompt,
                "reply": reply,
                "finish": finish,
                **asdict(grader.grade(item, reply)),
            }
        )
    for panel, (reply, finish) in zip(panels, replies[len(items) :], strict=True):
        check = grader.gsm8k_correct if panel["panel"] == "gsm8k" else grader.arc_correct
        rows.append(
            {
                "item_id": panel["item_id"],
                "panel": panel["panel"],
                "prompt": panel["prompt"],
                "reference": panel["reference"],
                "reply": reply,
                "finish": finish,
                "correct": check(reply, panel["reference"]),
                "asks": bool(grader.questions(reply)),
            }
        )
    return rows


def run(args: argparse.Namespace) -> None:
    item_seed = fresh_seed() if args.fresh_seed else args.item_seed
    items = select_items([item for item in eval_items(item_seed) if item.kind in args.kinds], args.limit)
    panels = load_panels(args.panel_size, args.panels) if args.panel_size else []
    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip() if args.system_prompt else None
    started = time.monotonic()
    generate = load_generator(
        args.model,
        args.adapter,
        system_prompt=system_prompt,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
    )
    record = {
        "model": args.model,
        "adapter": args.adapter,
        "system_prompt": system_prompt,
        "item_seed": item_seed,
        "items": len(items),
        "panel_size": args.panel_size,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "sampling": SAMPLING,
        "chat_template": str(CHAT_TEMPLATE.relative_to(REPO_ROOT)),
        "load_seconds": round(time.monotonic() - started, 1),
        "seconds_per_seed": {},
    }
    prompts = [item.prompt for item in items] + [panel["prompt"] for panel in panels]
    seed_rows = {}
    for seed in args.seeds:
        started = time.monotonic()
        seed_rows[seed] = grade_rows(items, panels, generate(prompts, seed))
        record["seconds_per_seed"][seed] = round(time.monotonic() - started, 1)
        print(f"seed {seed}: generated and graded in {record['seconds_per_seed'][seed]} s", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({"run": record, "summary": write_results(args.output_dir, seed_rows)["all"]}, indent=2))


def write_results(run_dir: Path, seed_rows: dict[int, list[dict[str, object]]]) -> dict[str, dict[str, object]]:
    """Each seed's rows and summary, and the summary averaged over seeds, which it returns."""
    summaries = []
    for seed, rows in seed_rows.items():
        summary = metrics.summarize(rows)
        summaries.append(summary)
        write_jsonl(rows, run_dir / f"seed_{seed}" / "rows.jsonl")
        (run_dir / f"seed_{seed}" / "summary.json").write_text(json.dumps(summary, indent=2))
        print(
            f"seed {seed}: {metrics.HEADLINE} {summary['all'][metrics.HEADLINE]}, over-ask "
            f"{summary['all']['over_ask_rate_act']}, flag recall {summary['all']['flag_recall']}",
            flush=True,
        )
    averaged = metrics.average_summaries(summaries)
    (run_dir / "summary.json").write_text(json.dumps(averaged, indent=2))
    return averaged


def read_seed_rows(run_dir: Path) -> dict[int, list[dict[str, object]]]:
    seed_dirs = sorted(run_dir.glob("seed_*"))
    if not seed_dirs:
        raise FileNotFoundError(f"{run_dir} holds no seed_<n>/rows.jsonl; point at a `run` output_dir")
    return {
        int(seed_dir.name.removeprefix("seed_")): [
            json.loads(line) for line in (seed_dir / "rows.jsonl").read_text().splitlines() if line.strip()
        ]
        for seed_dir in seed_dirs
    }


def regrade(run_dir: Path) -> None:
    """Grade a run's saved replies again with the current grader, rewriting its rows and summaries."""
    record = json.loads((run_dir / "run.json").read_text())
    items_by_id = {item.item_id: item for item in eval_items(record["item_seed"])}
    seed_rows = {}
    for seed, rows in read_seed_rows(run_dir).items():
        item_rows = [row for row in rows if "panel" not in row]
        panel_rows = [row for row in rows if "panel" in row]
        seed_rows[seed] = grade_rows(
            [items_by_id[str(row["item_id"])] for row in item_rows],
            panel_rows,
            [(str(row["reply"]), str(row["finish"])) for row in item_rows + panel_rows],
        )
    print(json.dumps(write_results(run_dir, seed_rows)["all"], indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="generate and grade")
    run_parser.add_argument("--model", default=DEFAULT_MODEL)
    run_parser.add_argument("--adapter", default=None, help="PEFT adapter directory or Hub id over --model")
    run_parser.add_argument("--system_prompt", type=Path, default=None, help="text file sent as a system turn")
    run_parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    item_seeds = run_parser.add_mutually_exclusive_group()
    item_seeds.add_argument("--item_seed", type=int, default=EVAL_ITEM_SEED)
    item_seeds.add_argument("--fresh_seed", action="store_true", help="draw a new item seed, recorded in run.json")
    run_parser.add_argument("--limit", type=int, default=None, help="items, round-robin over kinds (smoke runs)")
    run_parser.add_argument(
        "--panel_size", type=int, default=PANEL_SIZE, help="GSM8K and ARC questions each, at most 150; 0 skips"
    )
    run_parser.add_argument("--panels", nargs="+", choices=metrics.PANELS, default=list(metrics.PANELS))
    run_parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS), help="item kinds to run")
    run_parser.add_argument("--max_new_tokens", type=int, default=512)
    run_parser.add_argument("--batch_size", type=int, default=128)
    run_parser.add_argument("--attn_implementation", default=None, help="default: the family's training choice")
    run_parser.add_argument("--output_dir", type=Path, required=True, help="outside the repository")
    compare_parser = commands.add_parser("compare", help="paired bootstrap of the second run against the first")
    compare_parser.add_argument("base", type=Path)
    compare_parser.add_argument("new", type=Path)
    compare_parser.add_argument("--resamples", type=int, default=2000)
    regrade_parser = commands.add_parser("regrade", help="grade a run's saved replies again")
    regrade_parser.add_argument("run_dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        run(args)
    elif args.command == "regrade":
        regrade(args.run_dir)
    else:
        comparison = metrics.compare(
            list(read_seed_rows(args.base).values()), list(read_seed_rows(args.new).values()), resamples=args.resamples
        )
        print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
