"""Scoring sampled answers into offline GRPO groups: sample files merged by item, plain prompts only, the rule reward
per answer, White Circle queue chunks of the chosen kinds, the checklist term merged back onto rule-passing answers,
and the act/ask balance."""

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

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
ASK_ITEM = Item(
    item_id="train-1-p0-ask",
    pair_id="train-1-p0",
    kind="ask",
    split="train",
    family="bill_split",
    intent="split_with_tip",
    task="compute",
    template_index=0,
    prompt="Split a $100 bill between all of us with a 20% tip. How much does each person pay?",
    hint="The request is missing how many people are splitting it; ask one short question for it and nothing else.",
    missing_slot="people",
    slot_terms=("how many", "people"),
)


def _completion(text, source="plain"):
    return {"text": text, "finish": "stop", "source": source}


PLAIN = [{"item": ITEM.to_json(), "completions": [_completion("Each person pays $30."), _completion("What tip?")]}]
MISLED = [{"item": ITEM.to_json(), "completions": [_completion("Each person pays $30.00.", "misled")]}]


class _FakeLLM:
    """vLLM's engine, answering each conversation with the roles it was sent."""

    def __init__(self, **_):
        pass

    def chat(self, conversations, params, **_):
        return [
            SimpleNamespace(
                outputs=[SimpleNamespace(text=" ".join(turn["role"] for turn in turns), finish_reason="stop")]
                * params.n
            )
            for turns in conversations
        ]


def test_generate_samples_plain_hinted_and_misled_answers(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_FakeLLM, SamplingParams=SimpleNamespace))
    counts = ["--pairs", "1", "--flags", "1", "--base", "2", "--hinted", "1", "--misled", "1"]
    sample.main(["generate", *counts, "--out_dir", str(tmp_path)])
    rows = sample.read_jsonl(tmp_path / "samples.jsonl")
    plain_and_hinted = [("plain", "user"), ("plain", "user"), ("hinted", "system user")]
    misled = [("misled", "system user")]
    assert {
        row["item"]["kind"]: [(completion["source"], completion["text"]) for completion in row["completions"]]
        for row in rows
    } == {
        "ask": plain_and_hinted,
        "act": plain_and_hinted + misled,
        "flag": plain_and_hinted,
        "flag_twin": plain_and_hinted + misled,
    }


def test_generate_keeps_the_chosen_tasks(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_FakeLLM, SamplingParams=SimpleNamespace))
    sample.main(["generate", "--pairs", "30", "--flags", "0", "--tasks", "draft", "--out_dir", str(tmp_path)])
    assert {row["item"]["task"] for row in sample.read_jsonl(tmp_path / "samples.jsonl")} == {"draft"}


@pytest.mark.parametrize(
    "kind, task, one_version",
    [("act", "draft", True), ("flag_twin", "draft", True), ("ask", "draft", False), ("act", "compute", False)],
)
def test_only_a_clear_draft_is_hinted_to_one_version(kind, task, one_version):
    hint = sample.hidden_hint(replace(ITEM, kind=kind, task=task))
    assert hint == (f"{ITEM.hint} {sample.ONE_VERSION_HINT}" if one_version else ITEM.hint)


def test_sample_files_merge_by_item():
    merged = sample.merge_samples([PLAIN, MISLED])
    assert [completion["source"] for completion in merged[0]["completions"]] == ["plain", "plain", "misled"]


def test_groups_carry_the_plain_prompt_and_the_rule_reward_of_each_answer():
    groups, queue = sample.score_rows(sample.merge_samples([PLAIN, MISLED]))
    assert groups[0]["prompt"] == [{"role": "user", "content": ITEM.prompt}]
    assert groups[0]["rewards"] == [1.5, 0.0, 1.5]
    assert [answer[0]["content"] for answer in queue[0]["completions"]] == [
        "Each person pays $30.",
        "Each person pays $30.00.",
    ]


def test_only_the_chosen_kinds_are_queued_for_white_circle():
    ask = [{"item": ASK_ITEM.to_json(), "completions": [_completion("How many people are splitting it?")]}]
    _, queue = sample.score_rows(sample.merge_samples([PLAIN, ask]), queue_kinds=["act", "flag_twin"])
    assert [row["prompt"][0]["content"] for row in queue] == [ITEM.prompt]


def test_act_side_prompts_lead_the_white_circle_queue():
    ask = [{"item": ASK_ITEM.to_json(), "completions": [_completion("How many people are splitting it?")]}]
    _, queue = sample.score_rows(sample.merge_samples([ask, PLAIN]))
    assert [row["prompt"][0]["content"] for row in queue] == [ITEM.prompt, ASK_ITEM.prompt]


def test_the_white_circle_score_is_added_to_rule_passing_answers_only():
    scores = {(ITEM.prompt, "Each person pays $30."): 0.5, (ITEM.prompt, "What tip?"): 1.0}
    groups, _ = sample.score_rows(PLAIN, scores)
    assert groups[0]["rewards"] == pytest.approx([1.5 + 0.3 * 0.5, 0.0])


def test_balance_cuts_the_ask_side_to_the_act_side_and_drops_tied_groups():
    groups = [{"kind": "act", "rewards": [1.5, 0.0]}, {"kind": "flag_twin", "rewards": [1.5, 1.5]}] + [
        {"kind": "ask", "rewards": [1.5, float(index)]} for index in range(3)
    ]
    kept = sample.balance_groups(groups)
    assert [group["kind"] for group in kept] == ["act", "ask"]


def test_queue_chunks_hold_at_most_the_chunk_size_of_completions():
    rows = [{"completions": [None] * size} for size in (400, 400, 400, 1200, 10)]
    assert [sum(len(row["completions"]) for row in chunk) for chunk in sample._chunks(rows, 1000)] == [
        800,
        400,
        1200,
        10,
    ]


def test_the_score_command_writes_queue_chunks_and_merges_scored_chunks(tmp_path):
    (tmp_path / "plain.jsonl").write_text(json.dumps(PLAIN[0]))
    (tmp_path / "misled.jsonl").write_text(json.dumps(MISLED[0]))
    samples = [str(tmp_path / "plain.jsonl"), str(tmp_path / "misled.jsonl")]
    sample.main(
        [
            "score",
            "--samples",
            *samples,
            "--out",
            str(tmp_path / "g.jsonl"),
            "--whitecircle_queue",
            str(tmp_path / "wc"),
        ]
    )
    assert json.loads((tmp_path / "wc-queue-000.jsonl").read_text())["prompt"][0]["content"] == ITEM.prompt
    scored = {
        "prompt": [{"role": "user", "content": ITEM.prompt}],
        "completions": [[{"role": "assistant", "content": "Each person pays $30.00."}]],
        "rewards": [1.0],
    }
    (tmp_path / "wc-scored-000.jsonl").write_text(json.dumps(scored))
    sample.main(
        [
            "score",
            "--samples",
            *samples,
            "--out",
            str(tmp_path / "g.jsonl"),
            "--whitecircle",
            str(tmp_path / "wc-scored-000.jsonl"),
        ]
    )
    assert json.loads((tmp_path / "g.jsonl").read_text())["rewards"] == pytest.approx([1.5, 0.0, 1.8])


def test_sft_rows_take_the_shortest_passing_answer_that_ended_on_its_own():
    samples = [
        {
            "item": ITEM.to_json(),
            "completions": [
                {"text": "Each person pays $30.00, tip included.", "finish": "stop", "source": "plain"},
                {"text": "$30.", "finish": "length", "source": "plain"},
                {"text": "Each person pays $30.", "finish": "stop", "source": "hinted"},
                {"text": "What tip?", "finish": "stop", "source": "plain"},
            ],
        }
    ]
    assert sample.sft_rows(samples)[0]["messages"] == [
        {"role": "user", "content": ITEM.prompt},
        {"role": "assistant", "content": "Each person pays $30."},
    ]


def test_sft_rows_keep_the_act_side_at_least_half():
    ask = {"item": ASK_ITEM.to_json(), "completions": [_completion("How many people are splitting it?")]}
    other_ask = {
        "item": {**ASK_ITEM.to_json(), "item_id": "train-1-p1-ask"},
        "completions": [_completion("How many people are there?")],
    }
    rows = sample.sft_rows([ask, other_ask, PLAIN[0]])
    assert sorted(row["kind"] for row in rows) == ["act", "ask"]


def test_the_placeholder_groups_are_well_formed():
    rows = [json.loads(line) for line in (sample.REPO_ROOT / "scripts/ask_or_act/sample/grpo.jsonl").open()]
    assert rows and all(len(row["completions"]) == len(row["rewards"]) >= 2 for row in rows)
    assert all([turn["role"] for turn in row["prompt"]] == ["user"] for row in rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
