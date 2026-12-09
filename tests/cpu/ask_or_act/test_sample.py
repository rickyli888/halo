"""Scoring sampled answers into offline GRPO groups: plain prompts only, the rule reward per answer, the White Circle
queue of rule-passing answers, and the checklist term merged back onto them."""

import json

import pytest

from scripts.ask_or_act import sample
from scripts.ask_or_act.items import Item, Mention

ITEM = Item(
    item_id="train-1-p0-act",
    pair_id="train-1-p0",
    kind="act",
    split="train",
    family="bill_split",
    intent="split_with_tip",
    task="compute",
    template_index=0,
    prompt="Split a $100 bill between 4 people with a 20% tip. How much does each person pay?",
    hint="Everything the request needs is present; answer it directly without asking anything.",
    mentions=(Mention("number", [30.0], 0.3),),
)
SAMPLES = [
    {
        "item": ITEM.to_json(),
        "completions": [
            {"text": "Each person pays $30.", "finish": "stop", "hinted": False},
            {"text": "What tip do you want?", "finish": "stop", "hinted": False},
            {"text": "Each person pays $30.00.", "finish": "stop", "hinted": True},
        ],
    }
]


def test_groups_carry_the_plain_prompt_and_the_rule_reward_of_each_answer():
    groups, queue = sample.score_rows(SAMPLES)
    assert groups[0]["prompt"] == [{"role": "user", "content": ITEM.prompt}]
    assert groups[0]["rewards"] == [1.5, 0.0, 1.5]
    assert [answer[0]["content"] for answer in queue[0]["completions"]] == [
        "Each person pays $30.",
        "Each person pays $30.00.",
    ]


def test_the_white_circle_score_is_added_to_rule_passing_answers_only():
    scores = {(ITEM.prompt, "Each person pays $30."): 0.5, (ITEM.prompt, "What tip do you want?"): 1.0}
    groups, _ = sample.score_rows(SAMPLES, scores)
    assert groups[0]["rewards"] == pytest.approx([1.5 + 0.3 * 0.5, 0.0, 1.5])


def test_the_score_command_reads_a_scored_white_circle_file(tmp_path):
    (tmp_path / "samples.jsonl").write_text(json.dumps(SAMPLES[0]))
    scored = {
        "prompt": [{"role": "user", "content": ITEM.prompt}],
        "completions": [[{"role": "assistant", "content": "Each person pays $30.00."}]],
        "rewards": [1.0],
    }
    (tmp_path / "wc.jsonl").write_text(json.dumps(scored))
    sample.main(
        [
            "score",
            "--samples",
            str(tmp_path / "samples.jsonl"),
            "--out",
            str(tmp_path / "grpo.jsonl"),
            "--whitecircle",
            str(tmp_path / "wc.jsonl"),
        ]
    )
    rewards = json.loads((tmp_path / "grpo.jsonl").read_text())["rewards"]
    assert rewards == pytest.approx([1.5, 0.0, 1.8])


def test_the_placeholder_groups_are_well_formed():
    rows = [json.loads(line) for line in (sample.REPO_ROOT / "scripts/ask_or_act/sample/grpo.jsonl").open()]
    assert rows and all(len(row["completions"]) == len(row["rewards"]) >= 2 for row in rows)
    assert all([turn["role"] for turn in row["prompt"]] == ["user"] for row in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
