"""Anchor rows: panel-clean GSM8K train prompts, and only correct replies in a real final channel."""

import json

import pytest

from scripts.proactive_workspace.anchor_rows import accept, anchor_row, build_prompts

PROBLEM = "Ann has 3 apples and buys 4 more at the market near the station on the corner of the old town square."


def test_build_prompts_drops_a_problem_that_shares_a_long_run_with_the_panel():
    problems = [
        {"question": PROBLEM, "answer": "3 + 4 = 7\n#### 7"},
        {"question": "Bo reads 5 pages a day for 6 days.", "answer": "#### 30"},
    ]
    panel = [{"messages": [{"role": "user", "content": f"Here: {PROBLEM} Answer it."}]}]
    prompts, dropped = build_prompts(problems, panel, count=1, tools_share=1.0, seed=0)
    assert dropped == 1
    assert prompts[0]["gold"] == "30"
    assert {tool["function"]["name"] for tool in prompts[0]["tools"]} >= {"stay_silent"}


@pytest.mark.parametrize(
    ("message", "accepted"),
    [
        ({"content": "So 7.\n\nAnswer: 7", "reasoning_content": "3 + 4 = 7."}, True),
        ({"content": "Answer: 8", "reasoning_content": "3 + 4 = 7."}, False),
        ({"content": "", "reasoning_content": "3 + 4 = 7. assistant finalAnswer: 7"}, False),
        ({"content": "Answer: 7", "reasoning_content": "Done.assistantfinal"}, False),
        ({"content": "Answer: 7", "tool_calls": [{"function": {"name": "add_todo"}}]}, False),
    ],
)
def test_accept_keeps_only_correct_replies_in_a_real_final_channel(message, accepted):
    assert accept({"gold": "7"}, message) is accepted


def test_anchor_row_keeps_the_reasoning_and_hints_the_answer():
    prompt = {"id": "anchor-gsm8k-0", "messages": [{"role": "user", "content": "q"}], "tools": [], "gold": "7"}
    row = anchor_row(prompt, {"content": "Answer: 7", "reasoning_content": "3 + 4."}, "medium")
    assert row["messages"][-1] == {"role": "assistant", "content": "Answer: 7", "thinking": "3 + 4."}
    assert json.loads(row["tools"]) == []
    assert row["answer"].endswith("the answer is 7.")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
