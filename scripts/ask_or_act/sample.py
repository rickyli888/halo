"""Offline GRPO data for ask-or-act. ``generate`` (vLLM image, one GPU) samples, per training prompt, ``--base``
completions from the plain prompt and ``--hinted`` with the item's hidden hint as a system turn, thinking off, with
Gemma's sampling settings. ``score`` (CPU) grades every completion with the rule reward and writes Halo's offline GRPO
rows (the plain prompt only: the hint never reaches training), plus the rule-passing completions for White Circle;
given that file scored by ``halo run score-offline-grpo``, it adds the checklist term to those completions.

    python3 scripts/ask_or_act/sample.py generate --pairs 670 --flags 330 --out_dir /outputs/samples/v1
    python scripts/ask_or_act/sample.py score --samples samples.jsonl --out grpo.jsonl --whitecircle_queue wc.jsonl
    python scripts/ask_or_act/sample.py score --samples samples.jsonl --out grpo.jsonl --whitecircle wc_scored.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/sample.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act import grader  # noqa: E402
from scripts.ask_or_act.eval_proactive import CHAT_TEMPLATE, DEFAULT_MODEL, SAMPLING  # noqa: E402
from scripts.ask_or_act.items import TRAIN, Item, generate, write_jsonl  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def generate_samples(args: argparse.Namespace) -> None:
    # Imported here: only the vLLM image has vllm, and `score` runs without it.
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    items = generate(TRAIN, pairs=args.pairs, flag_pairs=args.flags, seed=args.item_seed)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048, enable_prefix_caching=True, seed=args.seed)
    template = CHAT_TEMPLATE.read_text(encoding="utf-8")

    def sample(conversations: list[list[dict[str, str]]], n: int) -> list[list[tuple[str, str]]]:
        params = SamplingParams(
            n=n,
            temperature=SAMPLING["temperature"],
            top_p=SAMPLING["top_p"],
            top_k=SAMPLING["top_k"],
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        outputs = llm.chat(
            conversations, params, chat_template=template, chat_template_kwargs={"enable_thinking": False}
        )
        return [[(choice.text.strip(), choice.finish_reason) for choice in output.outputs] for output in outputs]

    plain = sample([[{"role": "user", "content": item.prompt}] for item in items], args.base)
    hinted = sample(
        [[{"role": "system", "content": item.hint}, {"role": "user", "content": item.prompt}] for item in items],
        args.hinted,
    )
    rows = (
        {
            "item": item.to_json(),
            "completions": [
                {"text": text, "finish": finish, "hinted": is_hinted}
                for is_hinted, group in ((False, base_group), (True, hint_group))
                for text, finish in group
            ],
        }
        for item, base_group, hint_group in zip(items, plain, hinted, strict=True)
    )
    write_jsonl(rows, args.out_dir / "samples.jsonl")


def _whitecircle_scores(path: Path) -> dict[tuple[str, str], float]:
    """(prompt text, completion text) -> checklist score, from a ``score-offline-grpo`` output whose only term is
    the White Circle checklist at weight 1."""
    scores = {}
    for row in _read_jsonl(path):
        prompt = row["prompt"][-1]["content"]
        for completion, value in zip(row["completions"], row["rewards"], strict=True):
            scores[(prompt, completion[-1]["content"])] = float(value)
    return scores


def score_rows(
    samples: Sequence[Mapping[str, object]], whitecircle: Mapping[tuple[str, str], float] | None = None
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The offline GRPO rows and, per prompt, the rule-passing completions White Circle should score."""
    groups, queue = [], []
    for sample in samples:
        item = Item.from_json(sample["item"])
        texts = [completion["text"] for completion in sample["completions"]]
        passing = [text for text in texts if grader.grade(item, text).success]
        rewards = [
            grader.reward(item, text, None if whitecircle is None else whitecircle.get((item.prompt, text)))
            for text in texts
        ]
        prompt = [{"role": "user", "content": item.prompt}]
        groups.append(
            {
                "prompt": prompt,
                "completions": [[{"role": "assistant", "content": text}] for text in texts],
                "rewards": rewards,
                "item_id": item.item_id,
                "kind": item.kind,
            }
        )
        if passing:
            queue.append({"prompt": prompt, "completions": [[{"role": "assistant", "content": t}] for t in passing]})
    return groups, queue


def score(args: argparse.Namespace) -> None:
    whitecircle = _whitecircle_scores(args.whitecircle) if args.whitecircle else None
    groups, queue = score_rows(_read_jsonl(args.samples), whitecircle)
    write_jsonl(groups, args.out)
    if args.whitecircle_queue:
        write_jsonl(queue, args.whitecircle_queue)
    tied = sum(len(set(group["rewards"])) == 1 for group in groups)
    print(f"{len(groups)} groups ({tied} tied), {sum(len(row['completions']) for row in queue)} for White Circle")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--model", default=DEFAULT_MODEL)
    generate_parser.add_argument("--pairs", type=int, default=670, help="ASK/ACT pairs")
    generate_parser.add_argument("--flags", type=int, default=330, help="FLAG/twin pairs")
    generate_parser.add_argument("--item_seed", type=int, default=1)
    generate_parser.add_argument("--seed", type=int, default=0)
    generate_parser.add_argument("--base", type=int, default=6)
    generate_parser.add_argument("--hinted", type=int, default=2)
    generate_parser.add_argument("--max_tokens", type=int, default=512)
    generate_parser.add_argument("--out_dir", type=Path, required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--samples", type=Path, required=True)
    score_parser.add_argument("--out", type=Path, required=True)
    score_parser.add_argument("--whitecircle_queue", type=Path, default=None)
    score_parser.add_argument("--whitecircle", type=Path, default=None, help="score-offline-grpo output to merge")
    args = parser.parse_args(argv)
    generate_samples(args) if args.command == "generate" else score(args)


if __name__ == "__main__":
    main()
