"""The v3 SFT cleanup: which answers qualify, which prompts drop, the selection per kind and the drafting cap."""

import pytest

from scripts.ask_or_act import clean_sft
from scripts.ask_or_act.items import Item, Mention

ACT_ITEM = Item(
    item_id="t-p0-act",
    pair_id="t-p0",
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
FLAG_ITEM = Item(
    item_id="t-f0-flag",
    pair_id="t-f0",
    kind="flag",
    split="train",
    family="messages",
    intent="rent_notice",
    task="draft",
    template_index=0,
    prompt="Short text to Sam: rent ($900) coming on April 31, 2027.",
    hint="",
    flag_kind="impossible_date",
    flag_terms=("April", "date"),
)


def _completion(text, finish="stop"):
    return {"text": text, "finish": finish}


@pytest.mark.parametrize(
    ("item", "text", "reason"),
    [
        (ACT_ITEM, "Each person pays $30.", None),
        (ACT_ITEM, "Here are a few options depending on how you round: Option 1: $30 each.", "option menu"),
        (ACT_ITEM, "Each person pays $30, sent from [Your Address/Unit Number].", "placeholder"),
        (ACT_ITEM, "Each person pays $30.\n\nBest,\n[Your Name]", None),
        (ACT_ITEM, "As an AI I can only estimate: each person pays $30.", "assistant disclaimer"),
        (ACT_ITEM, "What tip?", "fails the rule grader"),
        (FLAG_ITEM, "April 31, 2027 does not exist. Did you mean April 30?", None),
        (
            FLAG_ITEM,
            "Hi Sam, rent is coming on April 31, 2027.\n\nNote: April 31 does not exist; did you mean April 30?",
            "drafts before flagging",
        ),
    ],
)
def test_answer_faults(item, text, reason):
    assert clean_sft.fault(item, _completion(text)) == reason


def test_an_answer_cut_at_the_cap_does_not_qualify():
    assert clean_sft.fault(ACT_ITEM, _completion("Each person pays $30.", "length")) == "cut at the token cap"


@pytest.mark.parametrize(
    ("prompt", "implausible"),
    [
        ("Daily pill note: 500 mg of loratadine at 7:00 PM.", True),
        ("Daily pill note: 10 mg of loratadine at 7:00 PM.", False),
        ("Write a daily reminder to take the dose on my prescription of loratadine at 7:00 PM.", False),
    ],
)
def test_implausible_dose(prompt, implausible):
    item = Item.from_json({**ACT_ITEM.to_json(), "prompt": prompt})
    assert clean_sft.implausible_dose(item) is implausible


def test_repeated_prompts_keep_one_row_and_the_act_side_keeps_half():
    twin = {**ACT_ITEM.to_json(), "item_id": "t-p1-act"}
    samples = [
        {"item": ACT_ITEM.to_json(), "completions": [_completion("Each person pays $30.")]},
        {"item": twin, "completions": [_completion("Each person pays $30.00.")]},
        {
            "item": FLAG_ITEM.to_json(),
            "completions": [_completion("April 31, 2027 does not exist. Did you mean April 30?")],
        },
    ]
    rows, report = clean_sft.clean_rows(samples)
    assert [row["kind"] for row in rows] == ["act", "flag"]
    assert report["prompts_dropped"] == {"repeated prompt": 1}


def test_act_side_drafting_rows_are_capped_by_the_drafting_flags():
    drafts = [
        {
            "item": {
                **ACT_ITEM.to_json(),
                "item_id": f"d{index}",
                "task": "draft",
                "prompt": f"Draft note {index} please",
            },
            "completions": [_completion("Each person pays $30.")],
        }
        for index in range(5)
    ]
    flag = {"item": FLAG_ITEM.to_json(), "completions": [_completion("April 31 does not exist. Which day?")]}
    rows, report = clean_sft.clean_rows([*drafts, flag], act_draft_ratio=2.0)
    assert (report["act_draft_cap"], report["rows_by_kind"]["act"]) == (2, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
