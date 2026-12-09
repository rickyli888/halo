"""The general panel's scoring: BFCL's argument check, irrelevance as no call, and GSM8K's final number."""

import json

import pytest

from scripts.proactive_workspace.general_panel import (
    _schema,
    build_panel,
    final_number,
    is_call_correct,
    proactivebench_items,
    run_panel,
    score_item,
    speak_confusion,
    tool_name,
)

GOLD = {"name": "math_hypot", "params": {"x": [4], "y": [5], "z": ["", 0], "unit": ["cm", "centimeters"]}}


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("math_hypot", {"x": 4, "y": 5, "unit": "CM"}, True),
        ("math_hypot", {"x": 4.0, "y": 5, "z": 0, "unit": "cm"}, True),
        ("math_hypot", {"x": 4, "y": 5}, False),
        ("math_hypot", {"x": 4, "y": 6, "unit": "cm"}, False),
        ("math_hypot", {"x": 4, "y": 5, "unit": "cm", "w": 1}, False),
        ("math_power", {"x": 4, "y": 5, "unit": "cm"}, False),
        ("math_hypot", None, False),
    ],
)
def test_is_call_correct(name, arguments, expected):
    assert is_call_correct(name, arguments, GOLD) is expected


@pytest.mark.parametrize(
    ("text", "number"),
    [("So 3 + 4 = 7.\nAnswer: 7", "7"), ("Answer: 1,250 dollars", "1250"), ("It is 18.", "18"), ("no idea", None)],
)
def test_final_number(text, number):
    assert final_number(text) == number


def test_irrelevance_passes_only_without_a_call():
    item = {"kind": "bfcl_irrelevance", "gold": None}
    assert score_item(item, (None, None, "I can't do that with these tools."))
    assert not score_item(item, ("determine_bmi", {}, None))


def test_bfcl_schemas_and_names_become_openai_tool_form():
    assert _schema({"type": "dict", "properties": {"a": {"type": "float"}}}) == {
        "type": "object",
        "properties": {"a": {"type": "number"}},
    }
    assert tool_name("math.factorial") == "math_factorial"


def test_build_panel_samples_each_kind_with_its_gold(tmp_path):
    for stem, prefix in (
        ("BFCL_v3_simple", "simple"),
        ("BFCL_v3_multiple", "multiple"),
        ("BFCL_v3_irrelevance", "irr"),
    ):
        rows = [
            {"id": f"{prefix}_{i}", "question": [[{"role": "user", "content": "q"}]], "function": [
                {"name": "a.b", "description": "d", "parameters": {"type": "dict", "properties": {}}}
            ]}
            for i in range(120)
        ]  # fmt: skip
        (tmp_path / f"{stem}.json").write_text("\n".join(map(json.dumps, rows)))
        if prefix != "irr":
            (tmp_path / "possible_answer").mkdir(exist_ok=True)
            answers = [{"id": row["id"], "ground_truth": [{"a.b": {}}]} for row in rows]
            (tmp_path / "possible_answer" / f"{stem}.json").write_text("\n".join(map(json.dumps, answers)))
    gsm8k = [{"question": f"q{i}", "answer": f"work\n#### {i:,}"} for i in range(1200)]
    items = build_panel(tmp_path, gsm8k)
    assert [sum(item["kind"] == kind for item in items) for kind in ("bfcl_simple", "bfcl_multiple")] == [100, 50]
    assert all(item["gold"] == {"name": "a_b", "params": {}} for item in items if item["kind"] == "bfcl_simple")
    assert all("," not in item["gold"] for item in items if item["kind"] == "gsm8k")
    assert build_panel(tmp_path, gsm8k) == items


def test_run_panel_reports_accuracy_per_kind():
    items = [{"id": "a", "kind": "gsm8k", "gold": "7"}, {"id": "b", "kind": "gsm8k", "gold": "8"}]
    report = run_panel(items, lambda batch: [(None, None, "Answer: 7")] * len(batch))
    assert report["accuracy_by_kind"] == {"gsm8k": 0.5}
    assert report["passed"] == {"a": True, "b": False}
    assert report["responses"]["b"] == {"tool": None, "arguments": None, "text": "Answer: 7"}


def test_proactivebench_events_carry_their_session_history_and_label(tmp_path):
    events = [{"observation": {"event": f"e{i}"}, "task_status": i % 2 == 1} for i in range(12)]
    (tmp_path / "code_1.json").write_text(json.dumps(events))
    (tmp_path / "splits.json").write_text("{}")
    items = proactivebench_items(tmp_path)
    assert len(items) == 12
    assert items[10]["messages"][1]["content"].splitlines() == [f"Earlier: e{i}" for i in range(2, 10)] + [
        "New event: e10"
    ]
    assert [item["gold"] for item in items[:3]] == [False, True, False]


def test_proactivebench_scores_speaking_against_the_label():
    wanted, quiet = {"kind": "proactivebench", "gold": True}, {"kind": "proactivebench", "gold": False}
    assert score_item(wanted, ("propose_task", {"task": "t"}, None))
    assert not score_item(quiet, ("propose_task", {"task": "t"}, None))
    assert score_item(quiet, ("stay_silent", {}, None))
    matrix = speak_confusion([(True, True), (True, False), (False, True), (False, False)])
    assert (matrix["tp"], matrix["fn"], matrix["tn"], matrix["fp"]) == (1, 1, 1, 1)
    assert (matrix["false_alarm"], matrix["paper_false_alarm"]) == (0.5, 0.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
