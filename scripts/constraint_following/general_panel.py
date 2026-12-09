"""A general regression panel beside the constraint eval: GSM8K (the final number), MMLU (the option letter) and IFEval
(Google's instruction checkers, strict and loose). ``generate`` answers the panel's rows through an OpenAI-compatible
server with the eval's settings and needs only the standard library; ``score`` needs ``lm_eval`` for IFEval.

    python scripts/constraint_following/general_panel.py generate --panel panel.jsonl --out answers.jsonl \\
        --base_url http://localhost:8000/v1 --model policy
    python scripts/constraint_following/general_panel.py score --panel panel.jsonl --answers base.jsonl final.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/general_panel.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following.cli import read_jsonl, write_jsonl  # noqa: E402

ANSWER_LINE = re.compile(r"Answer:\s*\**\s*([^\n*]+)", re.IGNORECASE)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
REQUEST_TIMEOUT_S = 900


def _answer(args: argparse.Namespace, row: Mapping) -> dict:
    body = {
        "model": args.model,
        "messages": row["messages"],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
    }
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        completion = json.load(response)
    choice = completion["choices"][0]
    return {
        "id": row["id"],
        "response": choice["message"]["content"],
        "finish_reason": choice.get("finish_reason"),
        "usage": completion.get("usage"),
    }


def _generate(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.panel)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        answers = list(pool.map(lambda row: _answer(args, row), rows))
    print(f"wrote {write_jsonl(args.out, answers)} answers to {args.out}")


def _final_answer(response: str | None) -> str | None:
    """The text after the reply's last ``Answer:``."""
    matches = ANSWER_LINE.findall(response or "")
    return matches[-1].strip() if matches else None


def is_correct_number(response: str | None, expected: str) -> bool:
    """Whether the reply's final ``Answer:`` holds the expected number (commas and a trailing ``.0`` ignored)."""
    final = _final_answer(response)
    numbers = NUMBER.findall(final or "")
    return bool(numbers) and float(numbers[0].replace(",", "")) == float(expected)


def is_correct_letter(response: str | None, expected: str) -> bool:
    """Whether the reply's final ``Answer:`` starts with the expected option letter."""
    final = _final_answer(response)
    return bool(final) and final.lstrip("( ").upper()[:1] == expected


def _ifeval_passes(row: Mapping, response: str | None) -> tuple[bool, bool]:
    """IFEval's prompt-level strict and loose verdicts, from lm_eval's copy of Google's checkers."""
    from lm_eval.tasks.ifeval.utils import process_results  # noqa: PLC0415 - scoring-only dependency

    document = {
        **row["ifeval"],
        "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in row["ifeval"]["kwargs"]],
    }
    result = process_results(document, [response or ""])
    return result["prompt_level_strict_acc"], result["prompt_level_loose_acc"]


def score_panel(panel: Sequence[Mapping], answers: Mapping[str, str | None]) -> dict[str, float]:
    """Accuracy per set (IFEval strict and loose at prompt level), each a share of the set's rows."""
    outcomes: dict[str, list[float]] = {"gsm8k": [], "mmlu": [], "ifeval_strict": [], "ifeval_loose": []}
    for row in panel:
        response = answers.get(row["id"])
        if row["set"] == "gsm8k":
            outcomes["gsm8k"].append(is_correct_number(response, row["answer"]))
        elif row["set"] == "mmlu":
            outcomes["mmlu"].append(is_correct_letter(response, row["answer"]))
        else:
            strict, loose = _ifeval_passes(row, response)
            outcomes["ifeval_strict"].append(strict)
            outcomes["ifeval_loose"].append(loose)
    return {name: statistics.fmean(values) for name, values in outcomes.items() if values}


def _score(args: argparse.Namespace) -> None:
    panel = read_jsonl(args.panel)
    for path in args.answers:
        answers = {row["id"]: row["response"] for row in read_jsonl(path)}
        scores = score_panel(panel, answers)
        print(f"{path.stem}: " + "  ".join(f"{name} {100 * value:.1f}" for name, value in scores.items()))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="answer the panel through an OpenAI-compatible endpoint")
    generate.add_argument("--panel", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--base_url", required=True)
    generate.add_argument("--model", required=True)
    generate.add_argument("--reasoning_effort", default="low")
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--max_tokens", type=int, default=4096)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--workers", type=int, default=64)
    generate.set_defaults(handler=_generate)
    score = commands.add_parser("score", help="accuracy of answer files on the panel")
    score.add_argument("--panel", type=Path, required=True)
    score.add_argument("--answers", type=Path, nargs="+", required=True)
    score.set_defaults(handler=_score)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
