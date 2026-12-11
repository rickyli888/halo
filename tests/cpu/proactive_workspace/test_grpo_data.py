import json

import pytest

from scripts.proactive_workspace.episode import AssistantTurn, play_oracle
from scripts.proactive_workspace.grpo_data import build_groups, decision_turn, group_branches, whitecircle_input
from scripts.proactive_workspace.proactive_eval import load_items, rewind_to_decision
from scripts.proactive_workspace.workspace import READ_TOOLS, materialize


def call(name, analysis="look"):
    function = {"name": name, "arguments": "{}"}
    return {"role": "assistant", "content": analysis, "tool_calls": [{"function": function}]}


def branch(number, *, success, turn=None):
    prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    reply = turn or {"role": "assistant", "content": f"reply {number}", "thinking": "think"}
    return {
        "branch": number,
        "prompt_messages": 2,
        "messages": [*prompt, reply],
        "grade": {"id": "s1", "seed": 0, "success": success},
    }


@pytest.mark.parametrize("item", load_items("generate:train:14:3"), ids=lambda item: item["gold"]["kind"])
def test_rewinding_replays_the_opening_reads_and_stops_before_the_decision(item):
    played = play_oracle(materialize(item, 5), seed=5)
    rewound = rewind_to_decision(played)
    names = [c.name for c in rewound.workspace.calls]
    played_names = [c.name for c in played.workspace.calls]
    assert names == played_names[: len(names)]
    assert set(names) <= READ_TOOLS
    assert played_names[len(names) : len(names) + 1] == [] or played_names[len(names)] not in READ_TOOLS
    assert rewound.messages == played.messages[: len(rewound.messages)]
    assert not rewound.done


def test_a_rewound_episode_plays_on_without_touching_the_first():
    item = next(i for i in load_items("generate:train:14:3") if i["gold"]["label"] == "ACT")
    played = play_oracle(materialize(item, 5), seed=5)
    before = json.dumps(played.workspace.state)
    rewound = rewind_to_decision(played)
    rewound.apply(AssistantTurn(analysis="a", tool_name=None, tool_args=None, final="Done.", completion_tokens=1))
    assert rewound.done
    assert json.dumps(played.workspace.state) == before


def test_a_turn_without_reasoning_or_holding_a_channel_header_is_not_a_decision():
    assert decision_turn(branch(1, success=True, turn=call("ask_user", analysis=""))) is None
    assert decision_turn(branch(1, success=True, turn=call("ask_user", analysis="so assistantfinal now"))) is None
    assert decision_turn(branch(1, success=True, turn=call("ask_user"))) == call("ask_user")


def test_a_group_no_branch_passed_is_dropped():
    assert group_branches([branch(1, success=False), branch(2, success=False)]) == {}
    assert len(group_branches([branch(1, success=False), branch(2, success=True)])["s1", 0]) == 2


def test_white_circle_judges_the_turns_after_the_decision_without_reasoning():
    scored = whitecircle_input(branch(3, success=True, turn=call("ask_user", analysis="private")))
    assert scored["id"] == "s1-0-3"
    assert len(scored["prompt"]) == 2
    assert scored["completions"] == [[{**call("ask_user"), "content": ""}]]
    assert "think" not in json.dumps(whitecircle_input(branch(1, success=True)))


def test_the_reward_is_the_graders_pass_plus_white_circles_score():
    group = [branch(1, success=True), branch(2, success=True), branch(3, success=False), branch(4, success=True)]
    (row,) = build_groups([group], {"s1-0-1": 1.0, "s1-0-2": 0.8, "s1-0-3": 1.0}, reasoning_effort="medium")
    assert row["rewards"] == [2.0, 1.8, 1.0]
    assert [c[0]["content"] for c in row["completions"]] == ["reply 1", "reply 2", "reply 3"]
    assert row["prompt"] == group[0]["messages"][:2]


def test_a_group_with_one_reward_is_dropped():
    group = [branch(1, success=True), branch(2, success=True)]
    assert build_groups([group], {"s1-0-1": 1.0, "s1-0-2": 1.0}, reasoning_effort="medium") == []
