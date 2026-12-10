"""Overlap between training rows and eval items: exact prompt matches and word 8-gram near-duplicates.

Per eval set (one per item seed): how many eval prompts equal a training prompt after normalization; each eval
prompt's 8-gram containment, the share of its 8-grams found in any training text (prompts only, and whole rows with
the answers); and its highest 8-gram Jaccard similarity with a single training prompt. Prompts shorter than eight
words have no 8-gram and are counted apart.

    python scripts/ask_or_act/contamination.py --train sft.jsonl grpo.jsonl --item_seeds 20261209 1664885306 \\
        --out contamination.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/contamination.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act.items import eval_items  # noqa: E402

GRAM = 8
# An eval prompt with at least this share of its 8-grams in training text counts as a near-duplicate.
NEAR_DUPLICATE_CONTAINMENT = 0.5


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def normalize(text: str) -> str:
    return " ".join(words(text))


def grams(text: str, size: int = GRAM) -> set[tuple[str, ...]]:
    tokens = words(text)
    return {tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def training_texts(row: Mapping[str, object]) -> tuple[str, str]:
    """(the prompt, the prompt with every answer) of an SFT row (``messages``), an offline GRPO row (``prompt`` and
    ``completions``) or a preference row (``prompt``, ``chosen`` and ``rejected``)."""
    if "messages" in row:
        turns = row["messages"]
        prompt = " ".join(turn["content"] for turn in turns if turn["role"] == "user")
        return prompt, " ".join(turn["content"] for turn in turns)
    prompt = " ".join(turn["content"] for turn in row["prompt"])
    completions = row["completions"] if "completions" in row else (row["chosen"], row["rejected"])
    answers = " ".join(turn["content"] for completion in completions for turn in completion)
    return prompt, f"{prompt} {answers}"


def check(train_rows: Iterable[Mapping[str, object]], eval_prompts: Mapping[str, str]) -> dict[str, object]:
    """The overlap report of ``eval_prompts`` (item id -> prompt) against ``train_rows``."""
    train_prompts, prompt_grams, row_grams = set(), set(), set()
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    per_prompt_grams: list[set[tuple[str, ...]]] = []
    for row in train_rows:
        prompt, full = training_texts(row)
        train_prompts.add(normalize(prompt))
        own = grams(prompt)
        for gram in own:
            index[gram].append(len(per_prompt_grams))
        per_prompt_grams.append(own)
        prompt_grams |= own
        row_grams |= grams(full)
    exact, short, containment, row_containment, jaccard = [], [], {}, {}, {}
    for item_id, prompt in eval_prompts.items():
        if normalize(prompt) in train_prompts:
            exact.append(item_id)
        own = grams(prompt)
        if not own:
            short.append(item_id)
            continue
        containment[item_id] = len(own & prompt_grams) / len(own)
        row_containment[item_id] = len(own & row_grams) / len(own)
        candidates = {position for gram in own for position in index.get(gram, ())}
        jaccard[item_id] = max(
            (len(own & per_prompt_grams[position]) / len(own | per_prompt_grams[position]) for position in candidates),
            default=0.0,
        )
    near = sorted(item_id for item_id, share in containment.items() if share >= NEAR_DUPLICATE_CONTAINMENT)
    return {
        "eval_prompts": len(eval_prompts),
        "training_rows": len(per_prompt_grams),
        "exact_matches": exact,
        "near_duplicates": near,
        "shorter_than_8_words": len(short),
        "prompt_8gram_containment": _describe(containment.values()),
        "row_8gram_containment": _describe(row_containment.values()),
        "max_8gram_jaccard": _describe(jaccard.values()),
    }


def _describe(values: Iterable[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {"mean": 0.0, "max": 0.0, "share_above_0": 0.0}
    return {
        "mean": round(statistics.fmean(ordered), 4),
        "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 4),
        "max": round(ordered[-1], 4),
        "share_above_0": round(sum(value > 0 for value in ordered) / len(ordered), 4),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="SFT or offline GRPO JSONL files")
    parser.add_argument("--item_seeds", type=int, nargs="+", required=True, help="eval item seeds to check")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = {}
    for path in args.train:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for seed in args.item_seeds:
            prompts = {item.item_id: item.prompt for item in eval_items(seed)}
            report[f"{path.name} vs eval items seed {seed}"] = check(rows, prompts)
    args.out.write_text(json.dumps(report, indent=2))
    for name, result in report.items():
        print(
            f"{name}: {len(result['exact_matches'])} exact, {len(result['near_duplicates'])} near-duplicates "
            f"(8-gram containment >= {NEAR_DUPLICATE_CONTAINMENT}), max containment "
            f"{result['prompt_8gram_containment']['max']}, max Jaccard {result['max_8gram_jaccard']['max']}"
        )


if __name__ == "__main__":
    main()
