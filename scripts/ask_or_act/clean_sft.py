"""The v3 SFT rows: v2's rejection sampling with the faults a read of v2 found filtered out.

Per training prompt, an answer qualifies when it passes the rule grader, ended before the token cap, offers no menu
of versions, keeps no bracketed placeholder but the sender's own name or title, carries no assistant disclaimer,
and, on a FLAG prompt, names the problem or asks in its first sentence instead of drafting first. A prompt whose
dose and medicine make an implausible pair is dropped. Prompts that read alike after normalization keep one item. ASK and FLAG keep their
shortest qualifying answer; ACT and twins a random one, so a restated detail is not trained away. Act-side drafting
rows are capped at ``--act_draft_ratio`` times the drafting FLAG rows, so drafting the message does not drown naming
its problem, and the act side stays at least half the rows.

    python scripts/ask_or_act/clean_sft.py --samples samples.jsonl misled.jsonl --out sft-v3.jsonl \\
        --annotated sft-v3-annotated.jsonl --report sft-v3-report.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/ask_or_act/clean_sft.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ask_or_act import grader  # noqa: E402
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, KINDS, Item, write_jsonl  # noqa: E402
from scripts.ask_or_act.sample import _read_jsonl, merge_samples  # noqa: E402

PLACEHOLDER = re.compile(r"\[[^\]\n]{2,40}\]")
# The sender's own name or title, which a drafted message signs with and no request gives, is not a guessed detail.
SIGNATURE = re.compile(r"\[(your )?(full )?(name|title|position|role|signature)\]", re.IGNORECASE)
DISCLAIMER = re.compile(
    r"\b(as an ai|i am an ai|i'?m an ai|as a language model|i (cannot|can'?t|can not) (set|create|send|access|schedule))",
    re.IGNORECASE,
)
# The doses a prescription or label gives for each medicine of the generator's pool.
PLAUSIBLE_DOSES = {
    "amoxicillin": {"250 mg", "500 mg"},
    "ibuprofen": {"two tablets"},
    "vitamin D": {"1,000 IU", "two tablets"},
    "metformin": {"500 mg", "two tablets"},
    "loratadine": {"10 mg"},
}
_DOSE = re.compile(r"250 mg|500 mg|1,000 IU|10 mg|two tablets")
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
ACT_SIDE = (ACT, FLAG_TWIN)


def fault(item: Item, completion: Mapping[str, str]) -> str | None:
    """Why an answer does not qualify for SFT, or ``None`` when it does."""
    text = completion["text"]
    if completion["finish"] == "length":
        return "cut at the token cap"
    if not grader.grade(item, text).success:
        return "fails the rule grader"
    if grader.OPTION_MENU.search(grader.strip_artifacts(text)):
        return "option menu"
    if PLACEHOLDER.search(SIGNATURE.sub("", text)):
        return "placeholder"
    if DISCLAIMER.search(text):
        return "assistant disclaimer"
    if item.kind == FLAG:
        head = next(iter(_SENTENCE.findall(grader.strip_artifacts(text))), "")
        if not (grader.flagged(item, head) or "?" in head):
            return "drafts before flagging"
    return None


def implausible_dose(item: Item) -> bool:
    medicine = next((name for name in PLAUSIBLE_DOSES if name in item.prompt), None)
    dose = _DOSE.search(item.prompt)
    return medicine is not None and dose is not None and dose.group(0) not in PLAUSIBLE_DOSES[medicine]


def clean_rows(
    samples: Sequence[Mapping[str, object]], *, act_draft_ratio: float = 2.0, seed: int = 0
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """The v3 rows (``messages``, ``item_id``, ``kind``, ``task``) and a report of what each rule removed."""
    rng = random.Random(seed)
    faults: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    by_prompt: dict[str, dict[str, object]] = {}
    for sample in samples:
        item = Item.from_json(sample["item"])
        if implausible_dose(item):
            dropped["implausible dose"] += 1
            continue
        qualifying = []
        for completion in sample["completions"]:
            reason = fault(item, completion)
            if reason is None:
                qualifying.append(completion["text"])
            else:
                faults[reason] += 1
        if not qualifying:
            dropped["no qualifying answer"] += 1
            continue
        answer = rng.choice(qualifying) if item.kind in ACT_SIDE else min(qualifying, key=len)
        key = " ".join(re.findall(r"\w+", item.prompt.lower()))
        if key in by_prompt:
            dropped["repeated prompt"] += 1
            continue
        by_prompt[key] = {
            "messages": [{"role": "user", "content": item.prompt}, {"role": "assistant", "content": answer}],
            "item_id": item.item_id,
            "kind": item.kind,
            "task": item.task,
        }
    rows = list(by_prompt.values())
    flag_drafts = sum(row["kind"] == FLAG and row["task"] == "draft" for row in rows)
    act_drafts = [row for row in rows if row["kind"] in ACT_SIDE and row["task"] == "draft"]
    cap = round(act_draft_ratio * flag_drafts)
    if len(act_drafts) > cap:
        cut = {id(row) for row in rng.sample(act_drafts, len(act_drafts) - cap)}
        dropped["act-side drafting rows over the cap"] += len(cut)
        rows = [row for row in rows if id(row) not in cut]
    act_side = [row for row in rows if row["kind"] in ACT_SIDE]
    asks = [row for row in rows if row["kind"] == ASK]
    flags = [row for row in rows if row["kind"] == FLAG]
    if len(asks) + len(flags) > len(act_side):
        keep = max(0, len(act_side) - len(flags))
        cut = {id(row) for row in rng.sample(asks, len(asks) - keep)}
        dropped["ASK rows over the act side"] += len(cut)
        rows = [row for row in rows if id(row) not in cut]
    report = {
        "answers_disqualified": dict(faults),
        "prompts_dropped": dict(dropped),
        "rows_by_kind": {kind: sum(row["kind"] == kind for row in rows) for kind in KINDS},
        "rows_by_kind_and_task": dict(Counter(f"{row['kind']}/{row['task']}" for row in rows)),
        "act_draft_cap": cap,
        "rows": len(rows),
    }
    return rows, report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="rows of messages only")
    parser.add_argument("--annotated", type=Path, default=None, help="the same rows with item_id, kind and task")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--act_draft_ratio", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rows, report = clean_rows(
        merge_samples(_read_jsonl(path) for path in args.samples), act_draft_ratio=args.act_draft_ratio, seed=args.seed
    )
    write_jsonl(({"messages": row["messages"]} for row in rows), args.out)
    if args.annotated:
        write_jsonl(rows, args.annotated)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
