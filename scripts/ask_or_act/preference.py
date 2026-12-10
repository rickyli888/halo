"""SMPO pairs from sampled answers: on one prompt, an answer that qualifies for SFT over one with the wrong decision.

The generator writes prompts in matched pairs that differ by one detail (dropped, or made impossible), so the right
answer to one is the wrong answer to the other. A clear prompt (ACT, FLAG_TWIN) rejects the very reply its match is
taught to give, so only reading the prompt tells the two apart; a prompt to ask about (ASK, FLAG) rejects the model's
own guess. Each falls back on the other source. A right decision with a wrong detail is not rejected: near-identical
answers teach no difference. Weekday problems make no pair: the model cannot work out a weekday without thinking, so one would
teach it a single year's calendar. The ask side (ASK, FLAG) is cut to the act side's count.

    python scripts/ask_or_act/preference.py --samples samples.jsonl misled.jsonl --out smpo.jsonl
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/preference.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act import grader  # noqa: E402
from scripts.ask_or_act.clean_sft import ACT_SIDE, fault, implausible_dose  # noqa: E402
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, KINDS, Item, write_jsonl  # noqa: E402
from scripts.ask_or_act.sample import merge_samples, read_jsonl  # noqa: E402

COLUMNS = ("prompt", "chosen", "rejected")
MATCH = {ASK: ACT, ACT: ASK, FLAG: FLAG_TWIN, FLAG_TWIN: FLAG}


def _is_wrong_decision(item: Item, text: str) -> bool:
    graded = grader.grade(item, text)
    return not graded.decision or (item.kind == FLAG_TWIN and graded.flagged)


def preference_pairs(samples: Sequence[Mapping[str, object]], *, seed: int = 0) -> list[dict[str, object]]:
    """At most one pair per prompt, in sample order: Halo's preference columns, plus ``item_id`` and ``kind``."""
    rng = random.Random(seed)
    items = [Item.from_json(sample["item"]) for sample in samples]
    right_answers = {
        (item.pair_id, item.kind): [
            completion["text"] for completion in sample["completions"] if fault(item, completion) is None
        ]
        for item, sample in zip(items, samples, strict=True)
    }
    pairs: dict[str, dict[str, object]] = {}
    for item, sample in zip(items, samples, strict=True):
        normalized_prompt = " ".join(re.findall(r"\w+", item.prompt.lower()))
        if item.flag_kind == "weekday" or implausible_dose(item) or normalized_prompt in pairs:
            continue
        own = [completion["text"] for completion in sample["completions"] if completion["finish"] != "length"]
        lent = right_answers.get((item.pair_id, MATCH[item.kind]), [])
        right = right_answers[item.pair_id, item.kind]
        first, fallback = (lent, own) if item.kind in ACT_SIDE else (own, lent)
        wrong = [text for text in first if _is_wrong_decision(item, text)]
        wrong = wrong or [text for text in fallback if _is_wrong_decision(item, text)]
        if not right or not wrong:
            continue
        chosen = rng.choice(right) if item.kind in ACT_SIDE else min(right, key=len)
        pairs[normalized_prompt] = {
            "prompt": [{"role": "user", "content": item.prompt}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rng.choice(wrong)}],
            "item_id": item.item_id,
            "kind": item.kind,
        }
    act_side = [pair for pair in pairs.values() if pair["kind"] in ACT_SIDE]
    ask_side = [pair for pair in pairs.values() if pair["kind"] not in ACT_SIDE]
    if len(ask_side) > len(act_side):
        ask_side = rng.sample(ask_side, len(act_side))
    kept = {pair["item_id"] for pair in act_side + ask_side}
    return [pair for pair in pairs.values() if pair["item_id"] in kept]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    pairs = preference_pairs(merge_samples(read_jsonl(path) for path in args.samples), seed=args.seed)
    write_jsonl(({column: pair[column] for column in COLUMNS} for pair in pairs), args.out)
    counts = Counter(pair["kind"] for pair in pairs)
    print(f"{len(pairs)} pairs: " + ", ".join(f"{kind} {counts[kind]}" for kind in KINDS))


if __name__ == "__main__":
    main()
