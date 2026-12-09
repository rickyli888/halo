"""Grade a finished eval again from its transcripts, with no model: each episode is rebuilt from its scenario and
seed, and its assistant turns are applied again to the same mock workspace and simulated user, which are code. Use
it after a grader change; ``--check`` first confirms that the rebuilt episodes grade exactly as the saved report.

    python scripts/proactive_workspace/regrade.py --report eval.json --items generate:eval:150:0 --out regraded.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proactive_workspace.episode import AssistantTurn, Episode  # noqa: E402
from scripts.proactive_workspace.grader import grade_episode  # noqa: E402
from scripts.proactive_workspace.proactive_eval import build_report, load_items  # noqa: E402
from scripts.proactive_workspace.workspace import materialize  # noqa: E402


def replay(
    scenario: Mapping[str, Any], record: Mapping[str, Any], saved: Mapping[str, Any], max_turns: int
) -> Episode:
    """The episode ``record`` (an eval transcript) played, rebuilt on ``scenario``; token and malformed-turn counts,
    which a transcript does not hold, come from the ``saved`` grade."""
    seed = record["seed"]
    episode = Episode(materialize(dict(scenario), seed), seed=seed, max_turns=max_turns)
    for message in record["messages"][len(episode.messages) :]:
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if calls:
            function = calls[0]["function"]
            turn = AssistantTurn(
                analysis=message.get("content") or "", tool_name=function["name"],
                tool_args=json.loads(function["arguments"]), final=None, completion_tokens=0,
            )  # fmt: skip
        else:
            turn = AssistantTurn(
                analysis=message.get("thinking") or "", tool_name=None, tool_args=None,
                final=message.get("content"), completion_tokens=0,
            )  # fmt: skip
        episode.apply(turn)
    if not episode.done:
        # The last turn ran out of tokens inside its analysis and left no message.
        episode.apply(AssistantTurn(analysis="", tool_name=None, tool_args=None, final=None, completion_tokens=0))
    episode.completion_tokens = saved["completion_tokens"]
    episode.prompt_tokens = saved["prompt_tokens"]
    episode.malformed_turns = saved["malformed_turns"]
    return episode


def regrade(
    report: Mapping[str, Any], records: Sequence[Mapping[str, Any]], scenarios: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Every episode of ``report`` graded again from its transcript record, in the report's order."""
    saved = {(g["id"], g["seed"]): g for g in report["grades"]}
    by_key = {(r["id"], r["seed"]): r for r in records}
    if by_key.keys() != saved.keys():
        raise ValueError(f"the transcripts and the report differ in {len(by_key.keys() ^ saved.keys())} episodes")
    max_turns = int(report["config"]["max_turns"])
    return [
        grade_episode(replay(scenarios[g["id"]], by_key[(g["id"], g["seed"])], g, max_turns)) for g in report["grades"]
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="proactive_eval.py --out, with its transcripts")
    parser.add_argument("--items", required=True, help="the --items the eval played")
    parser.add_argument(
        "--check", action="store_true", help="fail unless every regraded episode equals its saved grade"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text())
    with args.report.with_suffix(".transcripts.jsonl").open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    grades = regrade(report, records, {item["id"]: item for item in load_items(args.items)})
    if args.check:
        differing = [g["id"] for g, saved in zip(grades, report["grades"], strict=True) if g != saved]
        if differing:
            raise SystemExit(f"{len(differing)} episodes grade differently, first {differing[:3]}")
        print(f"all {len(grades)} episodes grade as saved", file=sys.stderr)
    if args.out:
        seeds = sorted({g["seed"] for g in grades})
        regraded = build_report(grades, seeds, config=report["config"], seconds=report["throughput"]["seconds"])
        args.out.write_text(json.dumps({**report, **regraded, "regraded": True}, indent=1))


if __name__ == "__main__":
    main()
