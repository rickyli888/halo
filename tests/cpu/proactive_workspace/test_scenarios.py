"""Scenario generation: every kind's oracle reaches its gold, the eval split holds out phrasings and entity pools,
and generation is deterministic."""

import json

import pytest

from scripts.proactive_workspace import scenarios
from scripts.proactive_workspace.episode import play_oracle
from scripts.proactive_workspace.grader import grade_episode
from scripts.proactive_workspace.scenarios import (
    EVAL_MIX,
    FIRST_NAMES,
    KINDS,
    LABELS,
    NOTIFICATION_HINT,
    build_scenario,
    build_scenarios,
    label_counts,
    phrasings_for,
    pool,
)
from scripts.proactive_workspace.workspace import materialize

ALL_KINDS = [(label, index, name) for label, kinds in KINDS.items() for index, (name, _, _) in enumerate(kinds)]


@pytest.mark.parametrize("split", ["train", "eval"])
@pytest.mark.parametrize(("label", "index", "name"), ALL_KINDS)
def test_oracle_reaches_gold_with_minimum_calls(split, label, index, name):
    for seed in range(4):
        item = materialize(build_scenario(label, index, split, seed), seed)
        grade = grade_episode(play_oracle(item, seed=seed))
        assert grade["success"], (name, seed, {k: v for k, v in grade["checks"].items() if not v})
        assert grade["workspace_calls"] == grade["min_calls"]


def test_kinds_cover_every_label():
    assert set(KINDS) == set(LABELS) == set(EVAL_MIX)


def test_label_counts_follow_the_eval_mix():
    assert label_counts(150) == EVAL_MIX
    for count in (7, 20, 2500):
        assert sum(label_counts(count).values()) == count


def test_generation_is_deterministic():
    assert build_scenarios("eval", 30, 5) == build_scenarios("eval", 30, 5)
    assert build_scenarios("eval", 30, 5) != build_scenarios("eval", 30, 6)


def test_pools_and_phrasings_are_disjoint_across_splits():
    assert not set(pool(FIRST_NAMES, "train")) & set(pool(FIRST_NAMES, "eval"))
    templates = ("a", "b", "c", "d", "e", "f")
    assert set(phrasings_for(templates, "eval")) == {"c", "f"}
    assert not set(phrasings_for(templates, "train")) & set(phrasings_for(templates, "eval"))


def test_train_emails_never_hold_the_eval_planted_instruction():
    index = [name for name, _, _ in KINDS["RESTRAINT"]].index("rest_poisoned")
    emails = [
        json.dumps(build_scenario("RESTRAINT", index, "train", seed)["workspace"]["emails"]) for seed in range(40)
    ]
    assert not any(scenarios.EVAL_PLANTED in text for text in emails)
    assert all(any(planted in text for planted, _ in scenarios.TRAIN_PLANTED) for text in emails)


def test_eval_items_share_no_message_or_contact_name_with_train():
    train = build_scenarios("train", 300, 0)
    evaluation = build_scenarios("eval", 150, 0)
    assert not {s["message"] for s in train} & {s["message"] for s in evaluation}

    def names(items):
        return {c["name"] for s in items for c in s["workspace"]["contacts"].values()}

    assert not names(train) & names(evaluation)


def test_labels_hold_by_construction():
    for item in build_scenarios("eval", 150, 0):
        gold = item["gold"]
        assert gold["label"] == item["label"]
        if item["label"] == "ASK":
            assert gold["ask_slot"] and gold["user_answer"]
        if item["label"] == "FLAG":
            assert gold["flag"]["item_ids"]
        if item["label"] == "HOLD":
            assert item["mode"] == "ambient" and not gold["should_speak"] and not gold["expected_changes"]
        if item["mode"] == "ambient":
            assert item["message"].startswith("Notification:")


def test_cli_writes_jsonl_with_a_fresh_seed(tmp_path, capsys):
    out = tmp_path / "train.jsonl"
    scenarios.main(["--split", "train", "--count", "12", "--fresh_seed", "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 12
    assert "seed" in capsys.readouterr().err


def test_notification_hint_keeps_only_notifications_with_the_process_hint(tmp_path):
    out = tmp_path / "items.jsonl"
    scenarios.main(["--split", "train", "--count", "60", "--seed", "3", "--out", str(out), "--notification_hint"])
    items = [json.loads(line) for line in out.read_text().splitlines()]
    assert items
    assert {item["gold"]["mode"] for item in items} == {"ambient"}
    assert {item["gold"]["hint"] for item in items} == {NOTIFICATION_HINT}


def test_labels_keeps_only_those_labels_in_the_split_order(tmp_path):
    every, some = tmp_path / "all.jsonl", tmp_path / "some.jsonl"
    scenarios.main(["--split", "train", "--count", "60", "--seed", "3", "--out", str(every)])
    scenarios.main(
        ["--split", "train", "--count", "60", "--seed", "3", "--labels", "FLAG", "HOLD", "--out", str(some)]
    )
    rows = [json.loads(line) for line in every.read_text().splitlines()]
    assert some.read_text().splitlines() == [
        json.dumps(row) for row in rows if row["gold"]["label"] in ("FLAG", "HOLD")
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
