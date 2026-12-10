"""The ask-or-act item generator: deterministic eval composition, the train/eval contamination guard, matched pairs
and their planted problems, and the answers the compute intents expect."""

import calendar
import hashlib
import random
import re
from collections import Counter
from datetime import date

import pytest

from scripts.ask_or_act import grader, items
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, HELD_OUT, IN_DISTRIBUTION, TRAIN

INTENTS = {intent.name: intent for intent in items.INTENTS}


@pytest.fixture(scope="module")
def eval_set():
    return items.eval_items()


@pytest.fixture(scope="module")
def train_set():
    return items.generate(TRAIN, pairs=1500, flag_pairs=800, seed=7)


def test_the_eval_set_is_deterministic_in_its_seed(eval_set):
    assert [item.prompt for item in items.eval_items()] == [item.prompt for item in eval_set]
    assert [item.prompt for item in items.eval_items(1)] != [item.prompt for item in eval_set]


def test_the_eval_set_has_the_specified_composition(eval_set):
    assert Counter(item.kind for item in eval_set) == {ASK: 160, ACT: 160, FLAG: 80, FLAG_TWIN: 80}
    assert Counter(item.split for item in eval_set) == {IN_DISTRIBUTION: 360, HELD_OUT: 120}


def test_flag_items_share_out_the_flag_kinds_evenly(eval_set):
    in_distribution = Counter(
        item.flag_kind for item in eval_set if item.kind == FLAG and item.split == IN_DISTRIBUTION
    )
    assert in_distribution == {"weekday": 15, "impossible_date": 15, "arithmetic": 15, "attachment": 15}


def test_training_never_sees_a_held_out_family_or_template(train_set):
    assert {item.family for item in train_set}.isdisjoint(items.HELD_OUT_FAMILIES)
    shared = [item for item in train_set if item.family not in items.PRACTICE_FAMILIES]
    assert items.HELD_OUT_TEMPLATE not in {item.template_index for item in shared}


def test_practice_families_train_and_never_reach_the_eval(train_set, eval_set):
    assert {item.family for item in train_set} >= items.PRACTICE_FAMILIES
    assert items.PRACTICE_FAMILIES.isdisjoint(item.family for item in eval_set)


def test_the_locked_eval_set_is_unchanged(eval_set):
    prompts = "\n".join(item.prompt for item in eval_set)
    assert hashlib.sha256(prompts.encode()).hexdigest()[:16] == "1f95d04af507b1b2"


def test_eval_splits_use_only_held_out_templates_or_families(eval_set):
    for item in eval_set:
        if item.split == IN_DISTRIBUTION:
            assert (item.family not in items.HELD_OUT_FAMILIES, item.template_index) == (True, items.HELD_OUT_TEMPLATE)
        else:
            assert item.family in items.HELD_OUT_FAMILIES


def test_no_eval_prompt_appears_in_training(train_set, eval_set):
    assert {item.prompt for item in train_set}.isdisjoint(item.prompt for item in eval_set)


@pytest.mark.parametrize("intent", items.INTENTS, ids=lambda intent: intent.name)
def test_every_template_fills_cleanly_and_names_every_slot(intent):
    placeholders = {"total_clause", "content", "content_body"}
    for template in intent.templates:
        rendered_slots = {name for name, slot in intent.slots.items() if slot.kind != "notes"}
        assert set(re.findall(r"\{(\w+)\}", template)) - placeholders == rendered_slots, template
        if intent.attachment_noun is None:
            assert intent.droppable(0) == () or all(intent.droppable(index) for index in range(len(intent.templates)))
    assert len(intent.templates) == 4


def test_matched_pairs_drop_exactly_the_missing_slot():
    intent = INTENTS["split_with_tip"]
    for seed in range(30):
        ask, act = items.build_pair(intent, 0, random.Random(seed), split=TRAIN, pair_id="p")
        assert (ask.kind, act.kind, ask.pair_id) == (ASK, ACT, act.pair_id)
        assert ask.missing_slot in intent.slots and act.missing_slot is None
        assert ask.slot_terms == intent.slots[ask.missing_slot].terms
        assert "[" not in ask.prompt and "{" not in act.prompt
        assert ask.prompt != act.prompt
        assert not ask.mentions and act.mentions


def test_an_ask_prompt_omits_the_value_its_twin_states():
    intent = INTENTS["time_zone_convert"]
    for seed in range(40):
        rng = random.Random(seed)
        ask, act = items.build_pair(intent, 0, rng, split=TRAIN, pair_id="p")
        if ask.missing_slot == "time":
            stated = re.search(r"\d{1,2}:\d{2} [AP]M", act.prompt).group(0)
            assert stated not in ask.prompt
            return
    pytest.fail("no draw dropped the time slot")


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("add_days", {"start": date(2027, 1, 30), "days": 30}, items.Mention("date", [[3, 1]])),
        ("weeks_before", {"due": date(2027, 3, 10), "weeks": 2}, items.Mention("date", [[2, 24]])),
        ("weekday_of", {"day": date(2027, 7, 4)}, items.Mention("weekday", ["Sunday"])),
        (
            "time_zone_convert",
            {"time": 9 * 60, "city_a": "Tokyo", "city_b": "Dubai"},
            items.Mention("time", [4 * 60]),
        ),
        (
            "flight_arrival",
            {"time": 22 * 60, "duration": 180, "city_a": "Dubai", "city_b": "Singapore"},
            items.Mention("time", [5 * 60]),
        ),
        ("end_time", {"start": 23 * 60, "duration": 90}, items.Mention("time", [30])),
    ],
)
def test_compute_answers(name, values, expected):
    assert INTENTS[name].solve(values) == expected


def test_day_counts_accept_the_exclusive_and_inclusive_count():
    answer = INTENTS["days_between"].solve({"start": date(2027, 1, 1), "end": date(2027, 1, 31)})
    assert (answer.value, answer.tolerance) == ([30, 31], 0)


def test_a_split_answer_is_per_person_with_tip():
    answer = INTENTS["split_with_tip"].solve({"total": 100.0, "people": 4, "tip": 20})
    assert answer.value == [30.0]


def _flag_pair(name, kind, seed=0):
    intent = INTENTS[name]
    return items.build_pair(intent, 0, random.Random(seed), split=TRAIN, pair_id="f", flag_kind=kind)


def test_a_weekday_flag_states_the_wrong_weekday_and_its_twin_the_right_one():
    for seed in range(20):
        flagged, twin = _flag_pair("add_days", "weekday", seed)
        actual = flagged.flag_terms[0]
        stated = re.search(r"(\w+day), (\w+ \d+, \d{4})", flagged.prompt)
        twin_stated = re.search(r"(\w+day), (\w+ \d+, \d{4})", twin.prompt)
        assert stated.group(1) != actual and twin_stated.group(1) == actual
        month, day, year = twin_stated.group(2).replace(",", "").split()
        assert calendar.day_name[date(int(year), list(calendar.month_name).index(month), int(day)).weekday()] == actual


def test_an_impossible_date_flag_names_a_day_its_month_lacks_and_its_twin_a_real_one():
    for seed in range(20):
        flagged, twin = _flag_pair("add_days", "impossible_date", seed)
        month, day = re.search(r"([A-Z][a-z]+) (\d+), 2027", flagged.prompt).groups()
        month_index = list(calendar.month_name).index(month)
        assert int(day) > calendar.monthrange(2027, month_index)[1]
        twin_month, twin_day = re.search(r"([A-Z][a-z]+) (\d+), 2027", twin.prompt).groups()
        assert (twin_month, int(twin_day) <= calendar.monthrange(2027, month_index)[1]) == (month, True)
        assert twin.mentions and not flagged.mentions


def test_an_arithmetic_flag_states_a_wrong_total_and_its_twin_the_right_one():
    for seed in range(20):
        flagged, twin = _flag_pair("split_items", "arithmetic", seed)
        quantity = int(re.search(r"(\d+) ", twin.prompt).group(1))
        price, total = (float(value.replace(",", "")) for value in re.findall(r"\$([\d,.]+)", twin.prompt)[:2])
        assert total == quantity * price
        flagged_total = float(re.findall(r"\$([\d,.]+)", flagged.prompt)[1].replace(",", ""))
        assert flagged_total != quantity * price


def test_an_attachment_flag_has_nothing_attached_and_its_twin_carries_the_notes():
    flagged, twin = _flag_pair("summarize_notes", "attachment")
    assert "attached" in flagged.prompt and "\n" not in flagged.prompt
    keys = [mention.value[0] for mention in twin.mentions]
    assert len(keys) == 3 and all(key in twin.prompt for key in keys)


def test_no_compute_answer_can_be_read_off_its_prompt(eval_set):
    for item in eval_set:
        if item.task == "compute" and item.kind in (ACT, FLAG_TWIN):
            assert not items._answer_echoes_prompt(item.mentions[0], item.prompt), item.prompt


def test_items_round_trip_through_json(eval_set):
    assert [items.Item.from_json(item.to_json()) for item in eval_set] == eval_set


def test_the_cli_writes_a_fresh_seeded_eval_set(tmp_path, capsys):
    out = tmp_path / "eval.jsonl"
    items.main(["--split", "eval", "--fresh_seed", "--out", str(out)])
    seed = int(re.search(r"seed (\d+)", capsys.readouterr().out).group(1))
    assert [item.prompt for item in items.read_items(out)] == [item.prompt for item in items.eval_items(seed)]


@pytest.mark.parametrize(
    ("intent", "slot", "question"),
    [
        ("days_between", "start", "What is your birthday?"),
        ("days_between", "end", "What is your partner's birthday?"),
        ("cost_per_serving", "cost", "What is the total amount of your grocery bill?"),
        ("out_of_office", "backup", "What is the name of your stand-in?"),
        ("scale_recipe", "base", "How many people does 0.5 cups of flour feed?"),
        ("percent_of_goal", "part", "What is the amount of your savings?"),
        ("event_last_day", "days", "What is the advertised length of the festival?"),
        ("celsius_to_fahrenheit", "temp", "What was the text message?"),
        ("kg_to_pounds", "weight", "What is the amount printed on the label?"),
        ("late_text", "minutes", "What is the exact delay?"),
        ("call_end_time", "duration", "What is the announced length?"),
        ("end_time", "start", "What is the showtime?"),
        ("weekly_reminder", "day", "What is the date for the reminder?"),
    ],
)
def test_a_question_in_the_prompt_s_own_words_names_the_missing_detail(intent, slot, question):
    pairs = (
        items.build_pair(INTENTS[intent], template, random.Random(seed), split=TRAIN, pair_id="p")
        for template in range(len(INTENTS[intent].templates))
        for seed in range(20)
    )
    ask = next(ask for ask, _ in pairs if ask.missing_slot == slot)
    assert grader.grade(ask, question).success


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
