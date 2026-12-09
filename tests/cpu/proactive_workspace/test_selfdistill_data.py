"""Self-distill rows from hinted rollouts: successes only, the cheapest first, the hint moved out of the request."""

import json

import pytest

from scripts.proactive_workspace.episode import HINT_TEMPLATE, AssistantTurn, Episode, play_oracle
from scripts.proactive_workspace.grader import grade_episode
from scripts.proactive_workspace.scenarios import build_scenario
from scripts.proactive_workspace.selfdistill_data import build_rows
from scripts.proactive_workspace.workspace import materialize


def hinted_oracle(seed: int) -> tuple[dict, dict]:
    item = materialize(build_scenario("ACT", 1, "train", 0), seed)
    episode = Episode(item, seed=seed, hint=True)
    for call in item["gold"]["oracle"]:
        episode.apply(
            AssistantTurn(analysis="", tool_name=call["name"], tool_args=call["args"], final=None, completion_tokens=5)
        )
    episode.apply(AssistantTurn(analysis="", tool_name=None, tool_args=None, final="Added.", completion_tokens=5))
    return grade_episode(episode), {"id": item["id"], "seed": seed, "messages": episode.messages}


def test_rows_keep_the_cheapest_successes_and_strip_the_hint():
    (cheap, cheap_t), (costly, costly_t) = hinted_oracle(0), hinted_oracle(1)
    costly["workspace_calls"] += 1
    failed = {**hinted_oracle(2)[0], "success": False}
    hint = build_scenario("ACT", 1, "train", 0)["gold"]["hint"]
    rows = build_rows(
        [costly, failed, cheap], [cheap_t, costly_t], {cheap["id"]: hint}, per_scenario=1, reasoning_effort="medium"
    )
    assert [row["id"] for row in rows] == [f"{cheap['id']}-0"]
    request = next(m for m in rows[0]["messages"] if m["role"] == "user")
    assert HINT_TEMPLATE.format(answer=hint) not in request["content"]
    assert rows[0]["answer"] == hint
    assert {tool["function"]["name"] for tool in json.loads(rows[0]["tools"])} >= {"add_todo", "stay_silent"}


def test_a_reply_that_mentions_the_hint_is_dropped():
    grade, transcript = hinted_oracle(0)
    transcript["messages"][-1]["content"] = "Following the hint, I added it."
    hint = build_scenario("ACT", 1, "train", 0)["gold"]["hint"]
    assert build_rows([grade], [transcript], {grade["id"]: hint}, per_scenario=2, reasoning_effort="low") == []


def test_an_unhinted_transcript_is_refused():
    item = materialize(build_scenario("ACT", 1, "train", 0), 0)
    episode = play_oracle(item, seed=0)
    grade = grade_episode(episode)
    with pytest.raises(ValueError, match="hint"):
        build_rows(
            [grade],
            [{"id": item["id"], "seed": 0, "messages": episode.messages}],
            {item["id"]: item["gold"]["hint"]},
            per_scenario=1,
            reasoning_effort="medium",
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
