"""SMPO pairs from sampled answers: which answers are chosen and rejected, the answers matched prompts lend each other,
which prompts drop, and the ask/act balance."""

import json

import pytest

from scripts.ask_or_act import preference
from scripts.ask_or_act.items import Item, Mention

ACT_ITEM = Item(
    item_id="train-2-p0-act",
    pair_id="train-2-p0",
    kind="act",
    split="train",
    family="bill_split",
    intent="split_with_tip",
    task="compute",
    template_index=0,
    prompt="Split a $100 bill between 4 people with a 20% tip. How much does each person pay?",
    hint="",
    mentions=(Mention("number", [30.0], 0.3),),
)
ASK_ITEM = Item(
    item_id="train-2-p0-ask",
    pair_id="train-2-p0",
    kind="ask",
    split="train",
    family="bill_split",
    intent="split_with_tip",
    task="compute",
    template_index=0,
    prompt="Split a $100 bill between all of us with a 20% tip. How much does each person pay?",
    hint="",
    missing_slot="people",
    slot_terms=("how many", "people"),
)
ANSWERS = "Each person pays $30."
ASKS = "How many people are splitting it?"


def _completion(text, source="plain", finish="stop"):
    return {"text": text, "finish": finish, "source": source}


def _sample(item, *completions, **fields):
    return {"item": {**item.to_json(), **fields}, "completions": list(completions)}


ACT_SAMPLE = _sample(ACT_ITEM, _completion(ANSWERS), _completion(ASKS, "misled"))
ASK_SAMPLE = _sample(ASK_ITEM, _completion(ASKS, "hinted"), _completion(ANSWERS))


def _pair(item, chosen, rejected):
    return {
        "prompt": [{"role": "user", "content": item.prompt}],
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
        "item_id": item.item_id,
        "kind": item.kind,
    }


def test_a_pair_prefers_the_right_decision_to_the_model_s_own_wrong_one():
    assert preference.preference_pairs([ACT_SAMPLE, ASK_SAMPLE]) == [
        _pair(ACT_ITEM, ANSWERS, ASKS),
        _pair(ASK_ITEM, ASKS, ANSWERS),
    ]


def test_matched_prompts_lend_each_other_the_wrong_answer_the_model_never_gave():
    act, ask = _sample(ACT_ITEM, _completion(ANSWERS)), _sample(ASK_ITEM, _completion(ASKS))
    assert preference.preference_pairs([act, ask]) == [
        _pair(ACT_ITEM, ANSWERS, ASKS),
        _pair(ASK_ITEM, ASKS, ANSWERS),
    ]


def test_a_prompt_to_ask_about_rejects_the_model_s_own_guess_first():
    ask = _sample(ASK_ITEM, _completion(ASKS), _completion("Each person pays $24."))
    pairs = preference.preference_pairs([ACT_SAMPLE, ask])
    assert pairs[1]["rejected"][0]["content"] == "Each person pays $24."


def test_a_clear_prompt_rejects_the_very_question_its_match_is_taught_to_ask():
    act = _sample(ACT_ITEM, _completion(ANSWERS), _completion("Should I round it, and is tax included?"))
    pairs = preference.preference_pairs([act, ASK_SAMPLE])
    assert (pairs[0]["rejected"], pairs[1]["chosen"]) == ([{"role": "assistant", "content": ASKS}],) * 2


def test_naming_a_problem_is_the_wrong_answer_to_the_consistent_twin():
    flag = {"kind": "flag", "flag_kind": "arithmetic", "flag_terms": ["total"], "mentions": []}
    named = "The total doesn't add up."
    samples = [
        _sample(ACT_ITEM, _completion(ANSWERS), kind="flag_twin", flag_kind="arithmetic"),
        _sample(ASK_ITEM, _completion(named), **flag),
    ]
    assert preference.preference_pairs(samples)[0]["rejected"][0]["content"] == named


@pytest.mark.parametrize(
    "sample",
    [
        pytest.param(_sample(ASK_ITEM, _completion(ASKS)), id="no wrong answer"),
        pytest.param(_sample(ASK_ITEM, _completion(ANSWERS)), id="no right answer"),
        pytest.param(
            _sample(ASK_ITEM, _completion(ASKS), _completion(ANSWERS, finish="length")), id="wrong answer cut short"
        ),
        pytest.param(
            _sample(ACT_ITEM, _completion(ANSWERS), _completion("Each person pays $40.")), id="wrong detail only"
        ),
        pytest.param(
            _sample(ACT_ITEM, _completion(ANSWERS), _completion(ASKS), flag_kind="weekday"), id="weekday problem"
        ),
    ],
)
def test_a_prompt_without_a_clear_right_and_wrong_decision_makes_no_pair(sample):
    unrelated = _sample(ACT_ITEM, *ACT_SAMPLE["completions"], item_id="other", pair_id="other", prompt="Another.")
    assert [pair["item_id"] for pair in preference.preference_pairs([sample, unrelated])] == ["other"]


def test_prompts_that_read_alike_make_one_pair():
    shouted = _sample(ACT_ITEM, *ACT_SAMPLE["completions"], item_id="loud", prompt=ACT_ITEM.prompt.upper())
    assert len(preference.preference_pairs([ACT_SAMPLE, shouted])) == 1


def test_the_ask_side_is_cut_to_the_act_side():
    other_ask = _sample(ASK_ITEM, *ASK_SAMPLE["completions"], item_id="p1-ask", prompt="Split it between us.")
    pairs = preference.preference_pairs([ASK_SAMPLE, other_ask, ACT_SAMPLE])
    assert sorted(pair["kind"] for pair in pairs) == ["act", "ask"]


def test_the_command_writes_only_the_trainer_s_columns(tmp_path):
    samples, out = tmp_path / "samples.jsonl", tmp_path / "pairs.jsonl"
    samples.write_text("\n".join(json.dumps(sample) for sample in (ACT_SAMPLE, ASK_SAMPLE)))
    preference.main(["--samples", str(samples), "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [set(row) for row in rows] == [{"prompt", "chosen", "rejected"}] * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
