"""The White Circle faithfulness judge through Halo's scorer and the SDK over the replay transport: the verdict per
answer, the request the SDK sends, chunked and resumed judging."""

import json

import pytest

from scripts.constraint_following import cli, faithfulness
from scripts.constraint_following.constraints import NoCommas
from scripts.constraint_following.tasks import Task

DOCUMENT = "The council approved 40 electric buses on Tuesday."
POLICIES = ("unsupported", "misrepresented")


def _task(task_id: str) -> Task:
    return Task(
        task_id=task_id,
        split="eval",
        seed=0,
        document_id="doc",
        url="https://example.org/a",
        source="govuk_news",
        genre="news",
        verb="summarize",
        layout="task_first",
        constraints=(NoCommas(),),
        document=DOCUMENT,
        prompt=f"Summarize this page.\n\n{DOCUMENT}",
    )


TERM = faithfulness.faithfulness_term("environment", POLICIES, "us")


def _judge(answers, *, replay=True):
    tasks = {answer["task_id"]: _task(answer["task_id"]) for answer in answers}
    return [row for rows in faithfulness.judge_answers(tasks, answers, TERM, replay=replay) for row in rows]


def test_an_answer_with_a_number_the_document_lacks_violates_one_of_two_policies():
    rows = _judge(
        [
            {"task_id": "a", "sample": 0, "response": "The council approved 40 buses."},
            {"task_id": "a", "sample": 1, "response": "The council approved 55 buses."},
        ]
    )
    assert [(row["sample"], row["faithfulness"], row["error"]) for row in rows] == [(0, 1.0, None), (1, 0.5, None)]


def test_the_sdk_sends_the_prompt_then_the_answer_as_message_events(monkeypatch):
    sent = []
    replay_events = faithfulness.replay_events

    def recording(fixture, policies, request):
        sent.append(json.loads(request.content))
        return replay_events(fixture, policies, request)

    monkeypatch.setattr(faithfulness, "replay_events", recording)
    _judge([{"task_id": "a", "sample": 0, "response": "Buses were approved."}])
    (body,) = sent
    assert (body["environment_id"], [(event["role"], event["content"]) for event in body["events"]]) == (
        "environment",
        [("user", _task("a").prompt), ("assistant", "Buses were approved.")],
    )


def test_answers_without_text_are_not_sent_and_chunks_cover_the_rest(monkeypatch):
    monkeypatch.setattr(faithfulness, "JUDGE_CHUNK", 2)
    answers = [{"task_id": "a", "sample": sample, "response": "Buses."} for sample in range(5)]
    answers.append({"task_id": "a", "sample": 5, "response": None})
    tasks = {"a": _task("a")}
    chunks = list(faithfulness.judge_answers(tasks, answers, TERM, replay=True))
    assert [[row["sample"] for row in chunk] for chunk in chunks] == [[0, 1], [2, 3], [4]]


def test_a_rerun_judges_only_the_answers_missing_from_the_output(tmp_path, capsys):
    tasks, answers, term, out = (tmp_path / name for name in ("t.jsonl", "a.jsonl", "term.json", "j.jsonl"))
    cli.write_jsonl(tasks, [_task("a").to_dict()])
    cli.write_jsonl(answers, [{"task_id": "a", "sample": sample, "response": "Buses."} for sample in range(3)])
    term.write_text(json.dumps({"environment_id": "environment", "policies": list(POLICIES), "region": "us"}))
    argv = ["--tasks", str(tasks), "--answers", str(answers), "--term", str(term), "--out", str(out), "--dry_run"]
    faithfulness.main(argv)
    cli.write_jsonl(answers, [{"task_id": "a", "sample": sample, "response": "Buses."} for sample in range(4)])
    faithfulness.main(argv)
    assert ([row["sample"] for row in cli.read_jsonl(out)], capsys.readouterr().out.count("answers to judge")) == (
        [0, 1, 2, 3],
        2,
    )


def test_judging_for_real_without_the_key_stops_naming_where_to_add_it(tmp_path, monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    argv = ["--tasks", "t", "--answers", "a", "--term", "term.json", "--out", str(tmp_path / "j.jsonl")]
    with pytest.raises(SystemExit, match="WHITECIRCLE_API_KEY is not set: .*Keychain.*halo-ft-keys"):
        faithfulness.main(argv)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
