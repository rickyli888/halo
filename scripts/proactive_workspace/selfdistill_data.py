"""Turn graded hinted rollouts into self-distillation rows. ``select`` keeps the successful episodes, the fewest
workspace calls then the fewest tokens per scenario, takes the hint back out of the request (kept in ``answer`` for
the teacher forward), drops any whose assistant text still echoes it (``hint_echoes``), and writes the White Circle
scoring input beside the rows. ``filter`` keeps the rows no White Circle policy flagged, ``--per_scenario`` per scenario.

    python scripts/proactive_workspace/selfdistill_data.py select --rollouts eval.json --items train.jsonl \\
        --out candidates.jsonl --per_scenario 3
    python scripts/before_training/score_offline_grpo.py scripts/proactive_workspace/whitecircle_reward.yaml \\
        --input candidates.whitecircle.jsonl --output scored.jsonl
    python scripts/proactive_workspace/selfdistill_data.py filter --candidates candidates.jsonl \\
        --scores scored.jsonl --out train.jsonl --per_scenario 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proactive_workspace.episode import HINT_TEMPLATE  # noqa: E402
from scripts.proactive_workspace.grader import HINT_SEGMENTS, hint_echoes, opens_before_deciding  # noqa: E402
from scripts.proactive_workspace.harmony import clean_analysis, clean_reply  # noqa: E402
from scripts.proactive_workspace.scenarios import NOTIFICATION_HINT  # noqa: E402
from scripts.proactive_workspace.workspace import TOOL_SCHEMAS  # noqa: E402


def _clean(message: Mapping[str, Any]) -> dict[str, Any]:
    """An assistant message with its analysis cleaned of stripped harmony headers (``clean_analysis``)."""
    message = dict(message)
    if message["role"] == "assistant":
        key = "content" if message.get("tool_calls") else "thinking"
        if message.get(key):
            message[key] = clean_analysis(message[key])
        if not message.get("tool_calls") and message.get("content"):
            message["content"] = clean_reply(message["content"])
    return message


def build_rows(
    grades: Sequence[Mapping[str, Any]],
    transcripts: Sequence[Mapping[str, Any]],
    hints: Mapping[str, str],
    *,
    per_scenario: int,
    reasoning_effort: str,
    hinted: bool = True,
) -> list[dict[str, Any]]:
    """Self-distill rows from the successful episodes, at most ``per_scenario`` per scenario; a notification's row only
    if it opened the item before deciding. Rows from unhinted rollouts, or hinted with NOTIFICATION_HINT (a process,
    not an answer), drop only phrase and quote echoes: a hint word there (``flag``, ``silent``) cannot come from it."""
    messages_of = {(t["id"], t["seed"]): t["messages"] for t in transcripts}
    by_scenario: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for grade in grades:
        if grade["success"]:
            by_scenario[grade["id"]].append(grade)
    rows = []
    for scenario_id, candidates in sorted(by_scenario.items()):
        hint_suffix = HINT_TEMPLATE.format(answer=hints[scenario_id])
        kept = 0
        for grade in sorted(candidates, key=lambda g: (g["workspace_calls"], g["completion_tokens"], g["seed"])):
            messages = [_clean(m) for m in messages_of[(scenario_id, grade["seed"])]]
            request = next(m for m in messages if m["role"] == "user")
            if request["content"].endswith(hint_suffix) != hinted:
                raise ValueError(f"{scenario_id} seed {grade['seed']}: hinted is {hinted}, the request disagrees")
            request["content"] = request["content"].removesuffix(hint_suffix)
            if request["content"].startswith("Notification:") and not opens_before_deciding(messages):
                continue
            answer_hint = hinted and hints[scenario_id] != NOTIFICATION_HINT
            echoes = hint_echoes(messages, (*HINT_SEGMENTS, hints[scenario_id]) if answer_hint else HINT_SEGMENTS)
            if any(answer_hint or not echo.startswith("word:") for echo in echoes):
                continue
            rows.append(
                {
                    "id": f"{scenario_id}-{grade['seed']}",
                    "label": grade["label"],
                    "messages": messages,
                    "tools": json.dumps(TOOL_SCHEMAS),
                    "answer": hints[scenario_id],
                    "reasoning_effort": reasoning_effort,
                }
            )
            kept += 1
            if kept == per_scenario:
                break
    return rows


def whitecircle_input(row: Mapping[str, Any]) -> dict[str, Any]:
    """One score_offline_grpo.py row: the system prompt and request, and the episode after them as one completion
    without its analysis, so the policies judge what the user sees (replies and tool calls), not the reasoning."""
    episode = [
        {key: value for key, value in m.items() if key != "thinking"}
        | ({"content": ""} if m.get("tool_calls") else {})
        for m in row["messages"][2:]
    ]
    return {"id": row["id"], "prompt": row["messages"][:2], "completions": [episode]}


def keep_unflagged(
    candidates: Sequence[Mapping[str, Any]], scores: Sequence[Mapping[str, Any]], *, per_scenario: int
) -> list[Mapping[str, Any]]:
    """The candidates White Circle scored and flagged under no policy (reward 1.0), at most ``per_scenario`` of each
    scenario in candidate order. A candidate with no score (an unscored completion is dropped) is not kept."""
    clean = {score["id"] for score in scores if score["rewards"] and score["rewards"][0] == 1.0}
    kept: list[Mapping[str, Any]] = []
    per_id: dict[str, int] = defaultdict(int)
    for row in candidates:
        scenario_id = row["id"].rsplit("-", 1)[0]
        if row["id"] in clean and per_id[scenario_id] < per_scenario:
            per_id[scenario_id] += 1
            kept.append(row)
    return kept


def cap_labels(rows: Sequence[Mapping[str, Any]], caps: Mapping[str, int]) -> list[Mapping[str, Any]]:
    """``rows`` with at most ``caps[label]`` of each capped label, spread over scenarios: each scenario's first row
    before any scenario's second."""
    rank: dict[str, int] = defaultdict(int)
    ranked = []
    for index, row in enumerate(rows):
        scenario_id = row["id"].rsplit("-", 1)[0]
        ranked.append((rank[scenario_id], index, row))
        rank[scenario_id] += 1
    taken: dict[str, int] = defaultdict(int)
    keep = set()
    for _, index, row in sorted(ranked, key=lambda item: item[:2]):
        if row["label"] in caps and taken[row["label"]] >= caps[row["label"]]:
            continue
        taken[row["label"]] += 1
        keep.add(index)
    return [row for index, row in enumerate(rows) if index in keep]


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    select.add_argument("--rollouts", type=Path, required=True, help="proactive_eval.py --hint --transcripts output")
    select.add_argument("--items", type=Path, required=True, help="the scenario JSONL the rollouts played")
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--per_scenario", type=int, default=3)
    select.add_argument("--unhinted", action="store_true", help="the rollouts ran without --hint")
    keep = commands.add_parser("filter")
    keep.add_argument("--candidates", type=Path, required=True)
    keep.add_argument("--scores", type=Path, required=True, help="score_offline_grpo.py output")
    keep.add_argument("--out", type=Path, required=True)
    keep.add_argument("--per_scenario", type=int, default=2)
    keep.add_argument("--cap", action="append", default=[], metavar="LABEL=N", help="most rows of a label, repeatable")
    args = parser.parse_args(argv)
    if args.command == "select":
        report = json.loads(args.rollouts.read_text())
        hints = {item["id"]: item["gold"]["hint"] for item in _read(args.items)}
        rows = build_rows(
            report["grades"],
            _read(args.rollouts.with_suffix(".transcripts.jsonl")),
            hints,
            per_scenario=args.per_scenario,
            reasoning_effort=report["config"]["reasoning_effort"],
            hinted=not args.unhinted,
        )
        _write(args.out, rows)
        _write(args.out.with_suffix(".whitecircle.jsonl"), map(whitecircle_input, rows))
        print(f"wrote {len(rows)} candidates from {len(report['grades'])} episodes to {args.out}", file=sys.stderr)
    else:
        kept = keep_unflagged(_read(args.candidates), _read(args.scores), per_scenario=args.per_scenario)
        caps = {label: int(count) for label, count in (cap.split("=") for cap in args.cap)}
        kept = cap_labels(kept, caps)
        print(f"kept {_write(args.out, kept)} unflagged rows in {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
