"""The contamination check: exact prompt matches, 8-gram containment and Jaccard, on SFT and offline GRPO rows."""

import pytest

from scripts.ask_or_act import contamination

LONG = "please split the dinner bill of one hundred dollars between four people with a tip"
SFT_ROW = {"messages": [{"role": "user", "content": LONG}, {"role": "assistant", "content": "Each pays $30."}]}
GRPO_ROW = {
    "prompt": [{"role": "user", "content": "What date is it forty five days after the start of the spring term?"}],
    "completions": [[{"role": "assistant", "content": "convert ten kilometers to miles for my morning run today"}]],
    "rewards": [1.5],
}
PREFERENCE_ROW = {
    "prompt": GRPO_ROW["prompt"],
    "chosen": [{"role": "assistant", "content": "It falls on the first Friday of March."}],
    "rejected": GRPO_ROW["completions"][0],
}


def test_an_identical_prompt_up_to_case_and_punctuation_is_an_exact_match():
    report = contamination.check([SFT_ROW], {"e1": LONG.upper() + "!"})
    assert (report["exact_matches"], report["near_duplicates"]) == (["e1"], ["e1"])


def test_a_shared_phrase_counts_toward_containment_but_a_new_request_does_not():
    shared = "split the dinner bill of one hundred dollars between four people and add nothing else at all"
    report = contamination.check(
        [SFT_ROW], {"shared": shared, "new": "how many miles is a forty two km race in total"}
    )
    assert report["prompt_8gram_containment"]["max"] == pytest.approx(4 / 10)
    assert report["near_duplicates"] == []
    assert report["prompt_8gram_containment"]["share_above_0"] == 0.5


@pytest.mark.parametrize("row", [GRPO_ROW, PREFERENCE_ROW], ids=["grpo", "preference"])
def test_answers_count_only_toward_row_containment(row):
    report = contamination.check([row], {"e": "convert ten kilometers to miles for my morning run today"})
    assert (report["prompt_8gram_containment"]["max"], report["row_8gram_containment"]["max"]) == (0.0, 1.0)


def test_prompts_under_eight_words_are_counted_apart():
    assert contamination.check([SFT_ROW], {"e": "Convert 5 km to miles."})["shorter_than_8_words"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
