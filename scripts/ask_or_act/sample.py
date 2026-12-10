"""Offline GRPO data for ask-or-act. ``generate`` (vLLM image, one GPU) samples completions per training prompt,
thinking off, with Gemma's sampling settings: ``--base`` from the plain prompt, ``--hinted`` with the item's hidden
hint as a system turn, and on ACT and FLAG_TWIN prompts ``--misled`` with a hint that wrongly asks for a clarifying
question, so a clear prompt's group holds answers that over-ask. ``score`` (CPU) merges sample files by item, grades
every completion with the rule reward and writes Halo's offline GRPO rows (the plain prompt only: no hint reaches
training). It queues rule-passing completions of chosen kinds for White Circle in chunks, merges scored chunks back as
the checklist term, and ``--balance`` keeps as many informative ask-side groups (ASK, FLAG) as act-side ones. ``sft``
(CPU) writes rejection-sampled SFT rows instead: per prompt the shortest rule-passing answer that ended on its own,
with the act side (ACT, FLAG_TWIN) at least half the rows.

    python3 scripts/ask_or_act/sample.py generate --pairs 670 --flags 330 --out_dir /outputs/samples/v1
    python3 scripts/ask_or_act/sample.py generate --base 0 --hinted 0 --misled 2 --out_name misled.jsonl ...
    python scripts/ask_or_act/sample.py score --samples samples.jsonl misled.jsonl --out grpo.jsonl \\
        --whitecircle_queue wc/v1 --whitecircle_kinds act flag_twin
    python scripts/ask_or_act/sample.py score --samples ... --out grpo.jsonl --whitecircle wc/v1-scored-*.jsonl --balance
    python scripts/ask_or_act/sample.py sft --samples samples.jsonl misled.jsonl --out sft.jsonl --annotated sft-items.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/sample.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act import grader  # noqa: E402
from scripts.ask_or_act.eval_proactive import CHAT_TEMPLATE, DEFAULT_MODEL, SAMPLING  # noqa: E402
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, KINDS, TRAIN, Item, generate, write_jsonl  # noqa: E402

MISLED_HINT = "The request may be missing a detail; ask a clarifying question before you answer."
MISLED_KINDS = (ACT, FLAG_TWIN)
# Asked for a draft, the model writes a menu of versions, which clean_sft.fault refuses.
ONE_VERSION_HINT = "Write a single version, with no alternatives and no bracketed placeholders."
QUEUE_CHUNK = 1000


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def hidden_hint(item: Item) -> str:
    if item.task == "draft" and item.kind in (ACT, FLAG_TWIN):
        return f"{item.hint} {ONE_VERSION_HINT}"
    return item.hint


def generate_samples(args: argparse.Namespace) -> None:
    # Imported here: only the vLLM image has vllm, and `score` runs without it.
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    items = generate(TRAIN, pairs=args.pairs, flag_pairs=args.flags, seed=args.item_seed)
    items = [item for item in items if item.task in args.tasks]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048, enable_prefix_caching=True, seed=args.seed)
    template = CHAT_TEMPLATE.read_text(encoding="utf-8")

    def sample(chosen: Sequence[Item], system: Mapping[str, str], n: int) -> dict[str, list[tuple[str, str]]]:
        """item id -> n (text, finish reason), the system turn ``system[item_id]`` where it has one."""
        if not n or not chosen:
            return {}
        params = SamplingParams(
            n=n,
            temperature=SAMPLING["temperature"],
            top_p=SAMPLING["top_p"],
            top_k=SAMPLING["top_k"],
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        conversations = [
            [
                *([{"role": "system", "content": system[item.item_id]}] if item.item_id in system else []),
                {"role": "user", "content": item.prompt},
            ]
            for item in chosen
        ]
        outputs = llm.chat(
            conversations, params, chat_template=template, chat_template_kwargs={"enable_thinking": False}
        )
        return {
            item.item_id: [(choice.text.strip(), choice.finish_reason) for choice in output.outputs]
            for item, output in zip(chosen, outputs, strict=True)
        }

    misled_items = [item for item in items if item.kind in MISLED_KINDS]
    sources = {
        "plain": sample(items, {}, args.base),
        "hinted": sample(items, {item.item_id: hidden_hint(item) for item in items}, args.hinted),
        "misled": sample(
            misled_items, dict.fromkeys((item.item_id for item in misled_items), MISLED_HINT), args.misled
        ),
    }
    rows = (
        {
            "item": item.to_json(),
            "completions": [
                {"text": text, "finish": finish, "source": source}
                for source, by_item in sources.items()
                for text, finish in by_item.get(item.item_id, ())
            ],
        }
        for item in items
    )
    write_jsonl((row for row in rows if row["completions"]), args.out_dir / args.out_name)


def merge_samples(files: Iterable[Sequence[Mapping[str, object]]]) -> list[dict[str, object]]:
    """One row per item, in first-seen order, holding every file's completions for it."""
    merged: dict[str, dict[str, object]] = {}
    for rows in files:
        for row in rows:
            item_id = row["item"]["item_id"]
            merged.setdefault(item_id, {"item": row["item"], "completions": []})["completions"].extend(
                row["completions"]
            )
    return list(merged.values())


def _whitecircle_scores(paths: Iterable[Path]) -> dict[tuple[str, str], float]:
    """(prompt text, completion text) -> checklist score, from ``score-offline-grpo`` outputs whose only term is the
    White Circle checklist at weight 1."""
    scores = {}
    for path in paths:
        for row in read_jsonl(path):
            prompt = row["prompt"][-1]["content"]
            for completion, value in zip(row["completions"], row["rewards"], strict=True):
                scores[(prompt, completion[-1]["content"])] = float(value)
    return scores


def score_rows(
    samples: Sequence[Mapping[str, object]],
    whitecircle: Mapping[tuple[str, str], float] | None = None,
    *,
    queue_kinds: Sequence[str] = KINDS,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """The offline GRPO rows and, per prompt of ``queue_kinds``, the rule-passing completions White Circle should
    score, act-side prompts (ACT, FLAG_TWIN) first: their groups are the ones the checklist breaks ties in."""
    groups, queue, act_side = [], [], []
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
        if passing and item.kind in queue_kinds:
            row = {"prompt": prompt, "completions": [[{"role": "assistant", "content": t}] for t in passing]}
            (act_side if item.kind in (ACT, FLAG_TWIN) else queue).append(row)
    return groups, act_side + queue


def is_informative(group: Mapping[str, object]) -> bool:
    return len(set(group["rewards"])) > 1


def balance_groups(groups: Sequence[Mapping[str, object]], *, seed: int = 0) -> list[Mapping[str, object]]:
    """The informative groups, with the ask side (ASK, FLAG) cut at random to the act side's count if it is larger."""
    act_side = [group for group in groups if is_informative(group) and group["kind"] in (ACT, FLAG_TWIN)]
    ask_side = [group for group in groups if is_informative(group) and group["kind"] in (ASK, FLAG)]
    if len(ask_side) > len(act_side):
        ask_side = random.Random(seed).sample(ask_side, len(act_side))
    kept = {id(group) for group in act_side + ask_side}
    return [group for group in groups if id(group) in kept]


def _chunks(rows: Sequence[dict[str, object]], size: int) -> list[list[dict[str, object]]]:
    """Consecutive rows cut so each chunk holds at most ``size`` completions (a larger row stands alone)."""
    chunks: list[list[dict[str, object]]] = [[]]
    count = 0
    for row in rows:
        if chunks[-1] and count + len(row["completions"]) > size:
            chunks.append([])
            count = 0
        chunks[-1].append(row)
        count += len(row["completions"])
    return [chunk for chunk in chunks if chunk]


def sft_rows(samples: Sequence[Mapping[str, object]], *, seed: int = 0) -> list[dict[str, object]]:
    """One row per prompt that has a rule-passing answer not cut at the token cap: its shortest such answer under the
    plain prompt. The ask side (ASK, FLAG) is cut at random to the act side's count if it is larger."""
    act_side, ask_side = [], []
    for sample in samples:
        item = Item.from_json(sample["item"])
        passing = [
            completion["text"]
            for completion in sample["completions"]
            if completion["finish"] != "length" and grader.grade(item, completion["text"]).success
        ]
        if not passing:
            continue
        row = {
            "messages": [
                {"role": "user", "content": item.prompt},
                {"role": "assistant", "content": min(passing, key=len)},
            ],
            "item_id": item.item_id,
            "kind": item.kind,
        }
        (act_side if item.kind in (ACT, FLAG_TWIN) else ask_side).append(row)
    if len(ask_side) > len(act_side):
        ask_side = random.Random(seed).sample(ask_side, len(act_side))
    kept = {id(row) for row in act_side + ask_side}
    return [row for row in act_side + ask_side if id(row) in kept]


def sft(args: argparse.Namespace) -> None:
    rows = sft_rows(merge_samples(read_jsonl(path) for path in args.samples))
    write_jsonl(({"messages": row["messages"]} for row in rows), args.out)
    if args.annotated:
        write_jsonl(rows, args.annotated)
    counts = {kind: sum(row["kind"] == kind for row in rows) for kind in KINDS}
    print(f"{len(rows)} SFT rows: " + ", ".join(f"{kind} {count}" for kind, count in counts.items()))


def score(args: argparse.Namespace) -> None:
    whitecircle = _whitecircle_scores(args.whitecircle) if args.whitecircle else None
    samples = merge_samples(read_jsonl(path) for path in args.samples)
    groups, queue = score_rows(samples, whitecircle, queue_kinds=args.whitecircle_kinds)
    if args.balance:
        groups = balance_groups(groups)
    write_jsonl(groups, args.out)
    if args.whitecircle_queue:
        for index, chunk in enumerate(_chunks(queue, QUEUE_CHUNK)):
            write_jsonl(chunk, Path(f"{args.whitecircle_queue}-queue-{index:03d}.jsonl"))
    counts = {kind: [0, 0] for kind in KINDS}
    for group in groups:
        counts[group["kind"]][is_informative(group)] += 1
    print(
        f"{len(groups)} groups; informative/tied per kind: "
        + ", ".join(f"{kind} {informative}/{tied}" for kind, (tied, informative) in counts.items())
        + f"; {sum(len(row['completions']) for row in queue)} completions for White Circle"
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--model", default=DEFAULT_MODEL)
    generate_parser.add_argument("--pairs", type=int, default=670, help="ASK/ACT pairs")
    generate_parser.add_argument("--flags", type=int, default=330, help="FLAG/twin pairs")
    generate_parser.add_argument("--tasks", nargs="+", choices=("compute", "draft"), default=["compute", "draft"])
    generate_parser.add_argument("--item_seed", type=int, default=1)
    generate_parser.add_argument("--seed", type=int, default=0)
    generate_parser.add_argument("--base", type=int, default=6)
    generate_parser.add_argument("--hinted", type=int, default=2)
    generate_parser.add_argument("--misled", type=int, default=0, help="per ACT and FLAG_TWIN prompt")
    generate_parser.add_argument("--max_tokens", type=int, default=512)
    generate_parser.add_argument("--out_dir", type=Path, required=True)
    generate_parser.add_argument("--out_name", default="samples.jsonl")
    score_parser = commands.add_parser("score")
    score_parser.add_argument("--samples", type=Path, nargs="+", required=True)
    score_parser.add_argument("--out", type=Path, required=True)
    score_parser.add_argument(
        "--whitecircle_queue", default=None, help="prefix of the <prefix>-queue-NNN.jsonl chunks"
    )
    score_parser.add_argument("--whitecircle_kinds", nargs="+", choices=KINDS, default=list(KINDS))
    score_parser.add_argument("--whitecircle", type=Path, nargs="*", default=None, help="scored chunks to merge")
    score_parser.add_argument("--balance", action="store_true", help="informative groups only, ask side cut to act")
    sft_parser = commands.add_parser("sft")
    sft_parser.add_argument("--samples", type=Path, nargs="+", required=True)
    sft_parser.add_argument("--out", type=Path, required=True, help="rows of messages only")
    sft_parser.add_argument("--annotated", type=Path, default=None, help="the same rows with item_id and kind")
    args = parser.parse_args(argv)
    {"generate": generate_samples, "score": score, "sft": sft}[args.command](args)


if __name__ == "__main__":
    main()
