"""Harmony completion parsing, with the special tokens kept (HF decode) and stripped (harmony-disabled vLLM)."""

import pytest

from scripts.proactive_workspace.harmony import (
    balanced_json,
    clean_analysis,
    clean_reply,
    coerce_arguments,
    parse_completion,
    resolve_tool_name,
)
from scripts.proactive_workspace.workspace import TOOL_NAMES


def test_tool_call_with_recipient_in_the_channel_header():
    text = (
        "<|channel|>analysis<|message|>Check the calendar.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.list_events <|constrain|>json<|message|>{"date": "2027-03-02"}<|call|>'
    )
    turn = parse_completion(text, TOOL_NAMES, completion_tokens=40)
    assert (turn.tool_name, turn.tool_args, turn.final) == ("list_events", {"date": "2027-03-02"}, None)
    assert turn.analysis == "Check the calendar."
    assert turn.completion_tokens == 40


def test_tool_call_with_recipient_in_the_role_header():
    text = ' to=functions.read_email<|channel|>commentary json<|message|>{"email_id": "msg_0a0a0a"}<|call|>'
    turn = parse_completion(text, TOOL_NAMES)
    assert (turn.tool_name, turn.tool_args) == ("read_email", {"email_id": "msg_0a0a0a"})


def test_final_answer_after_analysis():
    text = "<|channel|>analysis<|message|>Easy.<|end|><|start|>assistant<|channel|>final<|message|>It is at 10:00.<|return|>"
    turn = parse_completion(text, TOOL_NAMES)
    assert (turn.tool_name, turn.final, turn.analysis) == (None, "It is at 10:00.", "Easy.")


def test_only_the_first_call_is_kept():
    text = (
        "<|channel|>commentary to=functions.list_todos json<|message|>{}<|call|>"
        '<|start|>assistant<|channel|>commentary to=functions.add_todo json<|message|>{"title": "x"}<|call|>'
    )
    assert parse_completion(text, TOOL_NAMES).tool_name == "list_todos"


def test_a_header_without_json_is_malformed():
    turn = parse_completion("<|channel|>commentary to=functions.list_todos json<|message|>oops<|call|>", TOOL_NAMES)
    assert turn.malformed and turn.tool_name is None and turn.final is None


def test_analysis_only_completion_has_no_call_and_no_final():
    turn = parse_completion("<|channel|>analysis<|message|>Thinking and thinking", TOOL_NAMES)
    assert (turn.tool_name, turn.final, turn.malformed) == (None, None, False)


@pytest.mark.parametrize(
    ("text", "name", "args"),
    [
        (
            'analysisLook it up.assistantcommentary to=functions.find_contact json{"name": "Avery"}',
            "find_contact",
            {"name": "Avery"},
        ),
        (
            "analysisx.assistantcommentary to=functions.find_contactjson json{'name': 'Avery'}",
            "find_contact",
            {"name": "Avery"},
        ),
    ],
)
def test_stripped_tool_call(text, name, args):
    turn = parse_completion(text, TOOL_NAMES)
    assert (turn.tool_name, turn.tool_args) == (name, args)


def test_stripped_final_does_not_split_on_finally():
    turn = parse_completion("analysisI will finally answer.assistantfinalDone at 9.", TOOL_NAMES)
    assert turn.final == "Done at 9."


def test_balanced_json_respects_braces_inside_strings():
    assert balanced_json('x {"a": "}{", "b": {"c": 1}} tail', 0) == '{"a": "}{", "b": {"c": 1}}'
    assert balanced_json('{"a": 1', 0) is None


def test_coerce_arguments_never_raises():
    assert coerce_arguments('{"a": 1}') == {"a": 1}
    assert coerce_arguments("{'a': True, (1, 2): None}") == {"a": True, "(1, 2)": None}
    assert coerce_arguments("{not json") == {"_raw": "{not json"}
    assert coerce_arguments("[1, 2]") == {"_raw": "[1, 2]"}


def test_resolve_tool_name_strips_a_glued_suffix_only_onto_a_declared_name():
    assert resolve_tool_name("list_eventsjson", TOOL_NAMES) == "list_events"
    assert resolve_tool_name("made_up", TOOL_NAMES) == "made_up"


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ("analysisRead the email.assistantanalysis", "Read the email."),
        ("analysisOne.\n\nassistantanalysisTwo.", "One.\n\nTwo."),
        ("analysisPlan.assistantcommentaryChecking.", "Plan.\n\nChecking."),
        ("No headers here.", "No headers here."),
        ("analysisanalysis: No conflict. Create it.assistant", "No conflict. Create it."),
        ("analysisanalysis Now draft.assistantanalysisanalysis Done", "Now draft.\n\nDone"),
        ("analysisanalysisIt failed. Retry.", "It failed. Retry."),
        ("analysisanalysis6: 7/06? Check.", "6: 7/06? Check."),
        ("analysisPay it.assistant\n", "Pay it."),
        ("analysisanalysisOctober 26.assistantassistant", "October 26."),
        ("analysisRun add_todo.\n\nassistant", "Run add_todo."),
        ("analysisUse find_contact.\n\nassistantanalysisassistant", "Use find_contact."),
        ("analysisAnalysis of the email shows a date.", "Analysis of the email shows a date."),
    ],
)
def test_clean_analysis_drops_stripped_harmony_headers(text, clean):
    assert clean_analysis(text) == clean


@pytest.mark.parametrize(
    ("text", "clean"),
    [("Booked for October 26.assistant", "Booked for October 26."), ("Ask the assistant", "Ask the assistant")],
)
def test_clean_reply_drops_a_glued_header(text, clean):
    assert clean_reply(text) == clean


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
