"""Offline-GRPO groups from branched rollouts, rewarded by the workspace grader plus White Circle."""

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

from scripts.proactive_workspace.anchor_rows import HEADER_TEXT_RE  # noqa: E402
from scripts.proactive_workspace.workspace import TOOL_SCHEMAS  # noqa: E402

Branch = Mapping[str, Any]


def _analysis(turn: Mapping[str, Any]) -> str:
    return (turn["content"] if turn.get("tool_calls") else turn["thinking"]) or ""


def decision_turn(branch: Branch) -> dict[str, Any] | None:
    tail = branch["messages"][branch["prompt_messages"] :]
    if not tail:
        return None
    turn = tail[0]
    if (
        not _analysis(turn).strip()
        or HEADER_TEXT_RE.search(_analysis(turn))
        or not (turn.get("tool_calls") or turn["content"])
    ):
        return None
    return turn


def branch_id(branch: Branch) -> str:
    grade = branch["grade"]
    return f"{grade['id']}-{grade['seed']}-{branch['branch']}"


def group_branches(branches: Iterable[Branch]) -> dict[tuple[str, int], list[Branch]]:
    groups: dict[tuple[str, int], list[Branch]] = defaultdict(list)
    for branch in branches:
        if decision_turn(branch) is not None:
            groups[branch["grade"]["id"], branch["grade"]["seed"]].append(branch)
    return {key: group for key, group in groups.items() if any(b["grade"]["success"] for b in group)}


def whitecircle_input(branch: Branch) -> dict[str, Any]:
    visible = [
        {key: value for key, value in message.items() if key != "thinking"}
        | ({"content": ""} if message.get("tool_calls") else {})
        for message in branch["messages"]
    ]
    cut = branch["prompt_messages"]
    return {"id": branch_id(branch), "prompt": visible[:cut], "completions": [visible[cut:]]}


def build_groups(
    groups: Iterable[Sequence[Branch]], scores: Mapping[str, float], *, reasoning_effort: str
) -> list[dict[str, Any]]:
    rows = []
    for group in groups:
        scored = [branch for branch in group if branch_id(branch) in scores]
        rewards = [float(b["grade"]["success"]) + scores[branch_id(b)] for b in scored]
        if len(set(rewards)) < 2:
            continue
        first = scored[0]
        rows.append(
            {
                "prompt": first["messages"][: first["prompt_messages"]],
                "completions": [[decision_turn(branch)] for branch in scored],
                "rewards": rewards,
                "tools": json.dumps(TOOL_SCHEMAS),
                "reasoning_effort": reasoning_effort,
            }
        )
    return rows


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select")
    build = commands.add_parser("build")
    for command in (select, build):
        command.add_argument("--branches", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    build.add_argument("--scores", type=Path, required=True)
    build.add_argument("--reasoning_effort", default="medium")
    args = parser.parse_args(argv)
    groups = group_branches(_read(args.branches))
    if args.command == "select":
        rows = [whitecircle_input(branch) for group in groups.values() for branch in group]
    else:
        scores = {row["id"]: row["rewards"][0] for row in _read(args.scores)}
        rows = build_groups(groups.values(), scores, reasoning_effort=args.reasoning_effort)
    with args.out.open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"wrote {len(rows)} rows from {len(groups)} groups", file=sys.stderr)


if __name__ == "__main__":
    main()
