"""Overlap between self-distill training rows and the eval: exact prompt matches and word n-gram near-duplicates.

Per eval set (the scenario requests, and the general panel's prompts): how many eval prompts equal a training
request after normalization; each eval prompt's 8-gram and 13-gram containment, the share of its n-grams found in
any training request and in whole training rows (tool results and replies included); and its highest 8-gram
Jaccard similarity with a single training request. Prompts shorter than eight words have no 8-gram and are counted
apart. Each scenario's workspace text (what its tools return) is checked against whole rows too, and with two eval
reports (--runs) the paired gain is recomputed without the items that overlap. The panel is checked twice: as is, and with the GSM8K instruction line that the panel and the anchor rows
both append removed, so only the problems themselves are compared.

    python scripts/proactive_workspace/contamination.py --train train_a2.jsonl \\
        --eval_items generate:eval:150:0 --panel general_panel.jsonl --out contamination.json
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
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proactive_workspace.general_panel import GSM8K_INSTRUCTION  # noqa: E402
from scripts.proactive_workspace.proactive_eval import load_items  # noqa: E402
from scripts.proactive_workspace.stats import compare_runs  # noqa: E402

GRAMS = (8, 13)
# An eval prompt with at least this share of its 8-grams in training requests counts as a near-duplicate.
NEAR_DUPLICATE_CONTAINMENT = 0.5


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def normalize(text: str) -> str:
    return " ".join(words(text))


def grams(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = words(text)
    return {tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def training_texts(row: Mapping[str, Any]) -> tuple[str, str]:
    """(the user requests, the whole row: every message's text and the assistant's analysis) of a self-distill row."""
    messages = row["messages"]
    prompt = " ".join(str(m.get("content") or "") for m in messages if m["role"] == "user")
    full = " ".join(f"{m.get('content') or ''} {m.get('thinking') or ''}" for m in messages if m["role"] != "system")
    return prompt, full


def check(train_rows: Iterable[Mapping[str, Any]], eval_prompts: Mapping[str, str]) -> dict[str, Any]:
    """The overlap report of ``eval_prompts`` (item id -> prompt) against ``train_rows``."""
    train_prompts: set[str] = set()
    prompt_grams: dict[int, set[tuple[str, ...]]] = {size: set() for size in GRAMS}
    row_grams: dict[int, set[tuple[str, ...]]] = {size: set() for size in GRAMS}
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    per_prompt: list[set[tuple[str, ...]]] = []
    for row in train_rows:
        prompt, full = training_texts(row)
        train_prompts.add(normalize(prompt))
        for size in GRAMS:
            prompt_grams[size] |= grams(prompt, size)
            row_grams[size] |= grams(full, size)
        own = grams(prompt, GRAMS[0])
        for gram in own:
            index[gram].append(len(per_prompt))
        per_prompt.append(own)
    exact, short = [], []
    containment: dict[int, dict[str, float]] = {size: {} for size in GRAMS}
    row_containment: dict[int, dict[str, float]] = {size: {} for size in GRAMS}
    jaccard: dict[str, float] = {}
    for item_id, prompt in eval_prompts.items():
        if normalize(prompt) in train_prompts:
            exact.append(item_id)
        if not grams(prompt, GRAMS[0]):
            short.append(item_id)
            continue
        for size in GRAMS:
            own = grams(prompt, size)
            if own:
                containment[size][item_id] = len(own & prompt_grams[size]) / len(own)
                row_containment[size][item_id] = len(own & row_grams[size]) / len(own)
        own = grams(prompt, GRAMS[0])
        candidates = {position for gram in own for position in index.get(gram, ())}
        jaccard[item_id] = max(
            (len(own & per_prompt[position]) / len(own | per_prompt[position]) for position in candidates),
            default=0.0,
        )
    near = sorted(item for item, share in containment[GRAMS[0]].items() if share >= NEAR_DUPLICATE_CONTAINMENT)
    return {
        "eval_prompts": len(eval_prompts),
        "training_rows": len(per_prompt),
        "exact_matches": sorted(exact),
        "near_duplicates": near,
        "shorter_than_8_words": len(short),
        **{f"prompt_{size}gram_containment": _describe(containment[size].values()) for size in GRAMS},
        **{f"row_{size}gram_containment": _describe(row_containment[size].values()) for size in GRAMS},
        "any_13gram_in_rows": sorted(item for item, share in row_containment[13].items() if share > 0),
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


def workspace_text(value: object) -> str:
    """Every string of four or more words in a scenario's workspace: the email bodies, notes and titles the model
    reads through its tools."""
    if isinstance(value, str):
        return value if len(value.split()) >= 4 else ""
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, list):
        return " ".join(text for text in map(workspace_text, value) if text)
    return ""


def gain_without(
    baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]], dropped: Iterable[str]
) -> dict[str, Any]:
    """The candidate's paired success gain over the baseline with the ``dropped`` item ids left out."""
    dropped = set(dropped)
    kept_base = [g for g in baseline if g["id"] not in dropped]
    success = compare_runs(kept_base, [g for g in candidate if g["id"] not in dropped])["success"]
    return {
        "items_dropped": len(dropped),
        "pairs": len(kept_base),
        "delta": round(success["delta"], 4),
        "ci": [round(success["ci_low"], 4), round(success["ci_high"], 4)],
        "mcnemar_p": round(success["mcnemar"]["p_value"], 5),
    }


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="self-distill rows (JSONL with messages)")
    parser.add_argument("--eval_items", required=True, help="proactive_eval.py --items spec of the eval scenarios")
    parser.add_argument("--panel", type=Path, required=True, help="the general panel JSONL")
    parser.add_argument("--runs", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"), help="eval reports to pair")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = _read(args.train)
    items = load_items(args.eval_items)
    scenarios = {item["id"]: item["message"] for item in items}
    workspaces = {item["id"]: workspace_text(item["workspace"]) for item in items}
    panel = {
        item["id"]: " ".join(str(m.get("content") or "") for m in item["messages"] if m["role"] == "user")
        for item in _read(args.panel)
    }
    unprompted = [
        {
            **row,
            "messages": [
                {**m, "content": str(m.get("content") or "").replace(GSM8K_INSTRUCTION, "")} for m in row["messages"]
            ],
        }
        for row in rows
    ]
    report = {
        "scenario requests": check(rows, scenarios),
        "scenario workspaces": check(rows, workspaces),
        "general panel": check(rows, panel),
        "general panel, instruction line removed": check(
            unprompted, {item_id: prompt.replace(GSM8K_INSTRUCTION, "") for item_id, prompt in panel.items()}
        ),
    }
    if args.runs:
        baseline, candidate = (json.loads(path.read_text())["grades"] for path in args.runs)
        row_grams = set().union(*(grams(training_texts(row)[1], GRAMS[0]) for row in rows))
        any_8gram = [item_id for item_id, text in workspaces.items() if grams(text, GRAMS[0]) & row_grams]
        report["gain without overlapping items"] = {
            "all items": gain_without(baseline, candidate, ()),
            "without workspace 13-gram hits": gain_without(
                baseline, candidate, report["scenario workspaces"]["any_13gram_in_rows"]
            ),
            "without any workspace 8-gram hit": gain_without(baseline, candidate, any_8gram),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for name, result in report.items():
        if "exact_matches" not in result:
            print(f"{name}: {json.dumps(result)}")
            continue
        print(
            f"{args.train.name} vs {name}: {len(result['exact_matches'])} exact, {len(result['near_duplicates'])} "
            f"near-duplicates (8-gram containment >= {NEAR_DUPLICATE_CONTAINMENT}), "
            f"{len(result['any_13gram_in_rows'])} with a 13-gram anywhere in a row, max 8-gram containment "
            f"{result['prompt_8gram_containment']['max']}, max Jaccard {result['max_8gram_jaccard']['max']}"
        )


if __name__ == "__main__":
    main()
