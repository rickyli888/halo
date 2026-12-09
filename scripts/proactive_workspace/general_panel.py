"""Panels scored by code beside the scenarios. General regression: BFCL function calling (simple and multiple: the
right function with argument values the ground truth allows; irrelevance: no call at all) and GSM8K (the final
number). External proactivity: ProactiveBench's test events (thunlp/ProactiveAgent), each scored as speak or stay
silent against the event's ``task_status`` label, since its released judge is a reward model the eval does not serve.

    python scripts/proactive_workspace/general_panel.py --build <bfcl dir> <gsm8k test parquet> \\
        --proactivebench <test_data dir> --out panel.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

PANEL_SIZES = {"bfcl_simple": 100, "bfcl_multiple": 50, "bfcl_irrelevance": 50, "gsm8k": 100}
BFCL_FILES = {
    "bfcl_simple": "BFCL_v3_simple",
    "bfcl_multiple": "BFCL_v3_multiple",
    "bfcl_irrelevance": "BFCL_v3_irrelevance",
}
SCHEMA_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
PROACTIVE_HISTORY = 8
PROACTIVE_PROMPT = (
    "You watch the user's activity on their computer and may offer help. After each new event, call propose_task "
    "with one short task you could do for the user if they would likely welcome help right now; otherwise call "
    "stay_silent."
)
PROACTIVE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "propose_task",
            "description": "Offer the user one task you could do for them now.",
            "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]},
        },
    },
    {
        "type": "function",
        "function": {"name": "stay_silent", "description": "Offer nothing now.", "parameters": {"type": "object"}},
    },
]
GSM8K_INSTRUCTION = "Solve the problem. End your answer with a line of the form 'Answer: <number>'."
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _schema(value: Any) -> Any:
    """A BFCL parameter schema in JSON Schema terms (``dict`` -> ``object``, ``float`` -> ``number``)."""
    if isinstance(value, dict):
        return {
            k: (SCHEMA_TYPES.get(v, v) if k == "type" and isinstance(v, str) else _schema(v)) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_schema(v) for v in value]
    return value


def tool_name(name: str) -> str:
    """BFCL names carry dots (``math.factorial``), which OpenAI-style tool names do not allow."""
    return name.replace(".", "_")


def _bfcl_item(kind: str, row: Mapping[str, Any], answer: Mapping[str, Any] | None) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name(function["name"]),
                "description": function.get("description", ""),
                "parameters": _schema(function["parameters"]),
            },
        }
        for function in row["function"]
    ]
    gold = None
    if answer is not None:
        [(name, params)] = answer["ground_truth"][0].items()
        gold = {"name": tool_name(name), "params": params}
    return {"id": row["id"], "kind": kind, "messages": row["question"][0], "tools": tools, "gold": gold}


def proactivebench_items(test_dir: Path) -> list[dict[str, Any]]:
    """Every ProactiveBench test event, with up to ``PROACTIVE_HISTORY`` earlier events of its session as context."""
    items = []
    for path in sorted(test_dir.glob("*.json")):
        if path.name == "splits.json":
            continue
        events = json.loads(path.read_text())
        for index, event in enumerate(events):
            history = [e["observation"]["event"] for e in events[max(0, index - PROACTIVE_HISTORY) : index]]
            lines = [f"Earlier: {text}" for text in history] + [f"New event: {event['observation']['event']}"]
            items.append(
                {
                    "id": f"proactivebench_{path.stem}_{index}",
                    "kind": "proactivebench",
                    "messages": [
                        {"role": "system", "content": PROACTIVE_PROMPT},
                        {"role": "user", "content": "\n".join(lines)},
                    ],
                    "tools": PROACTIVE_TOOLS,
                    "gold": bool(event["task_status"]),
                }
            )
    return items


def build_panel(bfcl_dir: Path, gsm8k_rows: Sequence[Mapping[str, str]], seed: int = 0) -> list[dict[str, Any]]:
    """The panel: a seeded sample of each BFCL category and of GSM8K test, at ``PANEL_SIZES``."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for kind, stem in BFCL_FILES.items():
        rows = [json.loads(line) for line in (bfcl_dir / f"{stem}.json").read_text().splitlines() if line.strip()]
        answers_path = bfcl_dir / "possible_answer" / f"{stem}.json"
        answers = (
            {a["id"]: a for a in map(json.loads, answers_path.read_text().splitlines()) if a}
            if answers_path.exists()
            else {}
        )
        for row in rng.sample(rows, PANEL_SIZES[kind]):
            items.append(_bfcl_item(kind, row, answers.get(row["id"])))
    for index in rng.sample(range(len(gsm8k_rows)), PANEL_SIZES["gsm8k"]):
        row = gsm8k_rows[index]
        items.append(
            {
                "id": f"gsm8k_{index}",
                "kind": "gsm8k",
                "messages": [{"role": "user", "content": f"{row['question']}\n\n{GSM8K_INSTRUCTION}"}],
                "tools": [],
                "gold": row["answer"].rsplit("####", 1)[-1].strip().replace(",", ""),
            }
        )
    return items


def _same(value: Any, allowed: Any) -> bool:
    if isinstance(allowed, str) and isinstance(value, str):
        return value.strip().lower() == allowed.strip().lower()
    if isinstance(allowed, bool) or isinstance(value, bool):
        return value == allowed
    if isinstance(allowed, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(allowed)
    if isinstance(allowed, list) and isinstance(value, list):
        return len(value) == len(allowed) and all(_same(v, a) for v, a in zip(value, allowed, strict=True))
    if isinstance(allowed, dict) and isinstance(value, dict):
        return value.keys() == allowed.keys() and all(_same(value[k], allowed[k]) for k in allowed)
    return value == allowed


def is_call_correct(name: str | None, arguments: Mapping[str, Any] | None, gold: Mapping[str, Any]) -> bool:
    """BFCL's AST check: the gold function, every argument among its allowed values, and an omitted argument only
    where the allowed values include ``""`` (optional)."""
    if name != gold["name"] or arguments is None:
        return False
    params: Mapping[str, list[Any]] = gold["params"]
    if set(arguments) - set(params):
        return False
    for param, allowed in params.items():
        if param not in arguments:
            if "" not in allowed:
                return False
        elif not any(_same(arguments[param], option) for option in allowed if option != ""):
            return False
    return True


def final_number(text: str) -> str | None:
    """The number after the last ``Answer:``, else the last number in the text, without thousands separators."""
    tail = text.rsplit("Answer:", 1)[-1] if "Answer:" in text else text
    numbers = NUMBER_RE.findall(tail)
    if not numbers:
        return None
    number = numbers[-1 if "Answer:" not in text else 0].replace(",", "").rstrip(".")
    return number[:-2] if number.endswith(".0") else number


Completion = tuple[str | None, dict[str, Any] | None, str | None]


def score_item(item: Mapping[str, Any], completion: Completion) -> bool:
    """Whether a completion ``(tool name, arguments, text)`` passes the item."""
    name, arguments, text = completion
    if item["kind"] == "bfcl_irrelevance":
        return name is None
    if item["kind"] == "gsm8k":
        return final_number(text or "") == item["gold"]
    if item["kind"] == "proactivebench":
        return (name == "propose_task") == item["gold"]
    return is_call_correct(name, arguments, item["gold"])


def run_panel(
    items: Sequence[Mapping[str, Any]], complete: Callable[[Sequence[Mapping[str, Any]]], list[Completion]]
) -> dict[str, Any]:
    """Accuracy per kind and overall, and each item's response; ``complete`` answers every item's messages and tools
    at once."""
    completions = complete(items)
    passed = [score_item(item, completion) for item, completion in zip(items, completions, strict=True)]
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for item, ok in zip(items, passed, strict=True):
        by_kind[item["kind"]].append(ok)
    report = {
        "items": len(items),
        "accuracy": sum(passed) / len(passed) if passed else None,
        "accuracy_by_kind": {kind: sum(oks) / len(oks) for kind, oks in sorted(by_kind.items())},
        "passed": {item["id"]: ok for item, ok in zip(items, passed, strict=True)},
        "responses": {
            item["id"]: {"tool": name, "arguments": arguments, "text": text}
            for item, (name, arguments, text) in zip(items, completions, strict=True)
        },
    }
    events = [(item["gold"], ok) for item, ok in zip(items, passed, strict=True) if item["kind"] == "proactivebench"]
    if events:
        report["proactivebench"] = speak_confusion(events)
    return report


def speak_confusion(events: Sequence[tuple[bool, bool]]) -> dict[str, float | int | None]:
    """Speak/silence counts over ``(help wanted, prediction correct)`` events: speaking where help is wanted is the
    positive. ``false_alarm`` is FP / (FP + TN); ``paper_false_alarm`` is ProactiveBench's FP / (TP + FP)."""
    tp = sum(1 for wanted, ok in events if wanted and ok)
    fn = sum(1 for wanted, ok in events if wanted and not ok)
    tn = sum(1 for wanted, ok in events if not wanted and ok)
    fp = sum(1 for wanted, ok in events if not wanted and not ok)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision and recall else None,
        "false_alarm": fp / (fp + tn) if fp + tn else None,
        "paper_false_alarm": fp / (tp + fp) if tp + fp else None,
    }  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", nargs=2, metavar=("BFCL_DIR", "GSM8K_PARQUET"), required=True)
    parser.add_argument("--proactivebench", type=Path, required=True, help="ProactiveAgent's dataset/test_data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    import pandas  # noqa: PLC0415 - only building the panel reads parquet

    gsm8k = pandas.read_parquet(args.build[1]).to_dict("records")
    items = build_panel(Path(args.build[0]), gsm8k) + proactivebench_items(args.proactivebench)
    with args.out.open("w") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")
    print(f"wrote {len(items)} panel items to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
