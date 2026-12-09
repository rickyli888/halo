"""Turn graded hinted rollouts into self-distillation rows: keep the successful episodes, the fewest workspace calls
then the fewest tokens per scenario, drop any whose assistant text mentions the hint, and write each conversation
with the hint taken back out of the request and kept in ``answer`` for the teacher forward.

    python scripts/proactive_workspace/selfdistill_data.py --rollouts rollouts.json --out rows.jsonl --per_scenario 2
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
from scripts.proactive_workspace.workspace import TOOL_SCHEMAS  # noqa: E402

HINT_MENTIONS = ("hint", "how to handle this request")


def _mentions_hint(messages: Iterable[Mapping[str, Any]]) -> bool:
    for message in messages:
        if message["role"] != "assistant":
            continue
        text = " ".join(str(message.get(key) or "") for key in ("content", "thinking")).lower()
        if any(mention in text for mention in HINT_MENTIONS):
            return True
    return False


def build_rows(
    grades: Sequence[Mapping[str, Any]],
    transcripts: Sequence[Mapping[str, Any]],
    hints: Mapping[str, str],
    *,
    per_scenario: int,
    reasoning_effort: str,
) -> list[dict[str, Any]]:
    """Self-distill rows from the successful episodes, at most ``per_scenario`` per scenario."""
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
            messages = [dict(m) for m in messages_of[(scenario_id, grade["seed"])]]
            if _mentions_hint(messages):
                continue
            request = next(m for m in messages if m["role"] == "user")
            if not request["content"].endswith(hint_suffix):
                raise ValueError(f"{scenario_id} seed {grade['seed']}: the request does not end with its hint")
            request["content"] = request["content"].removesuffix(hint_suffix)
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, required=True, help="proactive_eval.py --hint --transcripts output")
    parser.add_argument("--items", type=Path, required=True, help="the scenario JSONL the rollouts played")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per_scenario", type=int, default=2)
    args = parser.parse_args(argv)
    report = json.loads(args.rollouts.read_text())
    with args.rollouts.with_suffix(".transcripts.jsonl").open() as handle:
        transcripts = [json.loads(line) for line in handle]
    with args.items.open() as handle:
        hints = {item["id"]: item["gold"]["hint"] for item in map(json.loads, handle)}
    rows = build_rows(
        report["grades"],
        transcripts,
        hints,
        per_scenario=args.per_scenario,
        reasoning_effort=report["config"]["reasoning_effort"],
    )
    with args.out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows from {len(report['grades'])} episodes to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
