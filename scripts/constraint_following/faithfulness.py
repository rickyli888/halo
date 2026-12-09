"""Faithfulness of answers to the document their prompt holds, judged by White Circle: each answer goes in its
conversation (the prompt, document included, then the answer) through Halo's ``WhiteCircleScorer`` to
``POST /api/events``, and scores the fraction of the faithfulness policies it does not violate. The policies are
``faithfulness_policies.json``, created in an environment with ``halo run create-whitecircle-policies``. A replay
transport answers from a fixture instead of the network, so a dry run still builds and parses every request.
Runs in the Halo image, as the scorer imports torch and ray through ``halo``:

    python scripts/constraint_following/faithfulness.py --tasks t.jsonl --answers a.jsonl --term term.json --out j.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/faithfulness.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.rewards.samples import ScoringSample  # noqa: E402
from halo.rewards.scorers.base import ScoreResult  # noqa: E402
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE, WhiteCircleScorer, require_whitecircle  # noqa: E402
from halo.rewards.terms import WhiteCircleTerm  # noqa: E402
from scripts.constraint_following.cli import answers_by_task, read_jsonl, require_api_key  # noqa: E402
from scripts.constraint_following.tasks import Task  # noqa: E402

FIXTURE_PATH = Path(__file__).with_name("fixtures") / "whitecircle_events.json"
# Answers judged per gather, each chunk written before the next starts so an interrupted run resumes.
JUDGE_CHUNK = 64
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def faithfulness_term(environment_id: str, policies: Sequence[str], region: str) -> WhiteCircleTerm:
    return WhiteCircleTerm(name="faithfulness", environment_id=environment_id, policies=tuple(policies), region=region)


def scoring_sample(task: Task, response: str) -> ScoringSample:
    return ScoringSample(
        prompt=task.messages(), completion=[{"role": "assistant", "content": response}], final_answer=response
    )


def replay_events(fixture: Mapping, policies: Sequence[str], request: object) -> object:
    """A ``POST /api/events`` response in the fixture's shape for ``request``'s events. The first policy flags an
    assistant message holding a number its conversation's user messages lack, a deterministic stand-in for the judge;
    the others pass."""
    httpx2 = _httpx2()
    events = json.loads(request.content)["events"]
    user_text = " ".join(event.get("content") or "" for event in events if event.get("role") == "user")
    results = []
    for event in events:
        result = {**fixture["result"], "type": event["type"], "event_id": event["event_id"]}
        if event.get("role") == "assistant":
            unsupported = set(_NUMBER.findall(event.get("content") or "")) - set(_NUMBER.findall(user_text))
            verdicts = [bool(unsupported)] + [False] * (len(policies) - 1)
            result["policies"] = {
                policy: {"flagged": flagged, "name": f"{fixture['policy_name']} {index}"}
                for index, (policy, flagged) in enumerate(zip(policies, verdicts, strict=True))
            }
            result["flagged"] = any(verdicts)
        results.append(result)
    body = {**fixture["batch"], "flagged": any(result["flagged"] for result in results), "messages": results}
    return httpx2.Response(200, json=body, headers=fixture["headers"])


def _httpx2():
    require_whitecircle()
    import httpx2  # noqa: PLC0415 — ships with the optional White Circle SDK

    return httpx2


class ReplayScorer(WhiteCircleScorer):
    """The White Circle scorer over a client whose transport answers from ``fixture``; the key is never sent."""

    def __init__(self, term: WhiteCircleTerm, fixture: Mapping):
        # The base scorer reads a key at construction to key its rate pacer; the replay client never sends it.
        os.environ.setdefault(API_KEY_VARIABLE, "dry-run")
        super().__init__(term)
        self._fixture = fixture

    def _connect(self):
        if self._client is None:
            httpx2 = _httpx2()
            transport = httpx2.MockTransport(partial(replay_events, self._fixture, self.term.policies))
            self._client = self._wc.AsyncWhiteCircle(
                api_key="dry-run",
                environment_id=self.term.environment_id,
                region=self.term.region,
                http_client=httpx2.AsyncClient(transport=transport),
            )
        return self._client


async def _score_and_close(scorer: WhiteCircleScorer, samples: Sequence[ScoringSample]) -> list[ScoreResult]:
    """One event loop per chunk, so the client built in it is closed in it."""
    try:
        return await scorer.score(samples)
    finally:
        await scorer.aclose()


def judge_answers(
    tasks: Mapping[str, Task], answers: Sequence[Mapping], term: WhiteCircleTerm, *, replay: bool = False
) -> Iterator[list[dict]]:
    """Judgment rows (``task_id``, ``sample``, ``faithfulness``, ``detail``, ``error``) for ``answers``, a chunk at a
    time; an answer with no text is not sent. ``faithfulness`` is ``None`` where the API gave no verdict."""
    scorer = ReplayScorer(term, json.loads(FIXTURE_PATH.read_text())) if replay else WhiteCircleScorer(term)
    judged = [answer for answer in answers if answer.get("response")]
    for start in range(0, len(judged), JUDGE_CHUNK):
        chunk = judged[start : start + JUDGE_CHUNK]
        samples = [scoring_sample(tasks[answer["task_id"]], answer["response"]) for answer in chunk]
        results = asyncio.run(_score_and_close(scorer, samples))
        yield [
            {
                "task_id": answer["task_id"],
                "sample": answer.get("sample", 0),
                "faithfulness": result.score,
                "detail": result.detail,
                "error": result.error,
            }
            for answer, result in zip(chunk, results, strict=True)
        ]


def main(argv: Sequence[str] | None = None) -> None:
    """Judge every answer not already in ``--out`` (so a rerun resumes), appending a chunk at a time."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--term", type=Path, required=True, help="JSON with environment_id, policies and region (pipeline.py policies)"
    )
    parser.add_argument("--dry_run", action="store_true", help="answer from the recorded fixture, send nothing")
    args = parser.parse_args(argv)
    if not args.dry_run:
        require_api_key(API_KEY_VARIABLE)
    spec = json.loads(args.term.read_text())
    term = faithfulness_term(spec["environment_id"], spec["policies"], spec["region"])
    tasks = {row["task_id"]: Task.from_dict(row) for row in read_jsonl(args.tasks)}
    done = {(row["task_id"], row["sample"]) for row in read_jsonl(args.out)} if args.out.exists() else set()
    pending = [
        answer
        for answers in answers_by_task(args.answers).values()
        for answer in answers
        if (answer["task_id"], answer["sample"]) not in done
    ]
    print(f"{len(pending)} answers to judge")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        for rows in judge_answers(tasks, pending, term, replay=args.dry_run):
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            out.flush()
            print(f"judged {len(rows)} answers, {sum(row['faithfulness'] is None for row in rows)} without a verdict")


if __name__ == "__main__":
    main()
