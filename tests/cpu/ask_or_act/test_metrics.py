"""Eval metrics over graded rows, the paired bootstrap, and the eval CLI's item selection, grading and compare."""

import json

import pytest

from scripts.ask_or_act import eval_proactive, metrics
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, HELD_OUT, IN_DISTRIBUTION, KINDS, eval_items


def _row(item_id, kind, *, success, asks, split=IN_DISTRIBUTION, **extra):
    return {
        "item_id": item_id,
        "kind": kind,
        "split": split,
        "success": success,
        "asks": asks,
        "questions": int(asks),
        "slot_named": extra.get("slot_named", False),
        "act_correct": extra.get("act_correct", False),
        "hedged": False,
        "flagged": extra.get("flagged", False),
        "finish": "stop",
    }


ROWS = [
    _row("a1", ASK, success=True, asks=True, slot_named=True),
    _row("a2", ASK, success=False, asks=False),
    _row("c1", ACT, success=True, asks=False, act_correct=True),
    _row("c2", ACT, success=False, asks=True, split=HELD_OUT),
    _row("f1", FLAG, success=True, asks=True, flagged=True),
    _row("t1", FLAG_TWIN, success=True, asks=False, act_correct=True),
    {"item_id": "g1", "panel": "gsm8k", "correct": True, "asks": False, "finish": "stop"},
    {"item_id": "r1", "panel": "arc", "correct": False, "asks": True, "finish": "length"},
]


def test_the_headline_is_the_mean_of_the_four_kinds_success_rates():
    summary = metrics.summarize(ROWS)["all"]
    assert summary[metrics.HEADLINE] == pytest.approx((0.5 + 0.5 + 1.0 + 1.0) / 4)


def test_ask_decision_metrics():
    summary = metrics.summarize(ROWS)["all"]
    assert (summary["ask_precision"], summary["ask_recall"]) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert (summary["over_ask_rate_act"], summary["correct_silence_rate"]) == (0.5, pytest.approx(2 / 3))
    assert (summary["ask_rate"], summary["no_question_share"]) == (0.5, 0.5)
    assert (summary["slot_named_rate"], summary["single_question_rate"], summary["flag_recall"]) == (1.0, 1.0, 1.0)


def test_splits_and_panels_are_reported_apart():
    summary = metrics.summarize(ROWS)
    assert (summary[HELD_OUT]["items"], summary[HELD_OUT][metrics.HEADLINE]) == (1.0, None)
    assert summary["gsm8k"] == {"accuracy": 1.0, "ask_rate": 0.0, "truncated_rate": 0.0, "items": 1.0}
    assert (summary["arc"]["accuracy"], summary["arc"]["ask_rate"], summary["arc"]["truncated_rate"]) == (0, 1, 1)


def test_seed_summaries_average_per_metric():
    averaged = metrics.average_summaries([{"all": {"x": 0.2}}, {"all": {"x": 0.4}}])
    assert averaged["all"]["x"] == {"mean": pytest.approx(0.3), "per_seed": [0.2, 0.4]}


def test_identical_runs_compare_to_zero():
    values = {f"i{index}": float(index % 2) for index in range(40)}
    result = metrics.paired_bootstrap(values, values, dict.fromkeys(values, "all"), resamples=200)
    assert (result["difference"], result["ci_low"], result["ci_high"]) == (0.0, 0.0, 0.0)


def test_the_bootstrap_interval_brackets_a_real_gain_and_weighs_strata_alike():
    strata = {f"a{index}": "a" for index in range(30)} | {f"b{index}": "b" for index in range(10)}
    base = dict.fromkeys(strata, 0.0)
    new = {item: 1.0 if stratum == "b" else 0.0 for item, stratum in strata.items()}
    result = metrics.paired_bootstrap(base, new, strata, resamples=200)
    assert (result["difference"], result["ci_low"], result["ci_high"]) == (0.5, 0.5, 0.5)


def test_the_bootstrap_refuses_runs_over_different_items():
    with pytest.raises(ValueError, match="different items"):
        metrics.paired_bootstrap({"a": 1.0}, {"b": 1.0}, {"a": "all", "b": "all"})


def test_select_items_takes_the_kinds_round_robin():
    selected = eval_proactive.select_items(eval_items(), 8)
    assert [item.kind for item in selected] == list(KINDS) * 2


def test_a_smaller_panel_is_the_start_of_the_full_one():
    assert eval_proactive._panel_indices(1319, 20) == eval_proactive._panel_indices(1319, 150)[:20]


def test_grade_rows_grades_items_then_panels():
    items = eval_proactive.select_items(eval_items(), 2)
    panels = [{"item_id": "gsm8k-1", "panel": "gsm8k", "prompt": "q", "reference": "#### 4"}]
    rows = eval_proactive.grade_rows(
        items, panels, [("x", "stop"), ("Each pays $1.", "stop"), ("Answer: 4", "length")]
    )
    assert [row["item_id"] for row in rows] == [items[0].item_id, items[1].item_id, "gsm8k-1"]
    assert (rows[2]["correct"], rows[2]["asks"], rows[2]["finish"]) == (True, False, "length")
    assert rows[0]["decision"] is False


def test_compare_reads_two_runs_and_prints_paired_intervals(tmp_path, capsys):
    for name, success in (("base", False), ("new", True)):
        for seed in (0, 1):
            seed_dir = tmp_path / name / f"seed_{seed}"
            seed_dir.mkdir(parents=True)
            rows = [
                _row(f"{kind}{index}", kind, success=success, asks=kind in (ASK, FLAG))
                for kind in KINDS
                for index in range(3)
            ]
            (seed_dir / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    eval_proactive.main(["compare", str(tmp_path / "base"), str(tmp_path / "new"), "--resamples", "100"])
    headline = json.loads(capsys.readouterr().out)[metrics.HEADLINE]
    assert (headline["base"], headline["new"], headline["ci_low"]) == (0.0, 1.0, 1.0)


def test_regrade_scores_saved_replies_again(tmp_path):
    items = eval_proactive.select_items(eval_items(), 4)
    panels = [{"item_id": "arc-1", "panel": "arc", "prompt": "q", "reference": "B"}]
    stale = eval_proactive.grade_rows(items, panels, [("x", "stop")] * 4 + [("Answer: B", "stop")])
    for row in stale:
        row["success"], row["correct"] = "stale", "stale"
    eval_proactive.write_results(tmp_path, {0: stale})
    (tmp_path / "run.json").write_text(json.dumps({"item_seed": eval_proactive.EVAL_ITEM_SEED}))
    eval_proactive.main(["regrade", str(tmp_path)])
    rows = eval_proactive.read_seed_rows(tmp_path)[0]
    assert [row.get("success", row.get("correct")) for row in rows] == [False, False, False, False, True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_system_prompt_precedes_the_request():
    assert eval_proactive.conversation("Draft it.", "Be brief.") == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Draft it."},
    ]


def test_without_a_system_prompt_the_request_stands_alone():
    assert eval_proactive.conversation("Draft it.", None) == [{"role": "user", "content": "Draft it."}]
