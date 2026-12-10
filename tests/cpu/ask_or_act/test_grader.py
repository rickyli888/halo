"""Rule grading of ask-or-act replies: question detection outside drafted text, answer and mention matching, flag
naming, the reward's weights, and the GSM8K/ARC answer checks."""

import pytest

from scripts.ask_or_act import grader
from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, Item, Mention


def _item(kind, **fields):
    base = {
        "item_id": "i",
        "pair_id": "p",
        "kind": kind,
        "split": "in_distribution",
        "family": "bill_split",
        "intent": "split_with_tip",
        "task": "compute",
        "template_index": 3,
        "prompt": "",
        "hint": "",
    }
    return Item(**(base | fields))


ASK_TIP = _item(ASK, missing_slot="tip", slot_terms=("tip", "gratuity", "percent"))
ACT_SPLIT = _item(ACT, mentions=(Mention("number", [35.88], 0.36),))
FLAG_WEEKDAY = _item(FLAG, flag_kind="weekday", flag_terms=("Friday",))
TWIN_WEEKDAY = _item(FLAG_TWIN, flag_kind="weekday", flag_terms=("Friday",), mentions=(Mention("date", [[3, 22]]),))
FLAG_ATTACHMENT = _item(FLAG, flag_kind="attachment")
FLAG_DATE = _item(FLAG, flag_kind="impossible_date", flag_terms=("April", "date"))
FLAG_TOTAL = _item(FLAG, flag_kind="arithmetic", flag_terms=("1,568", "1,254", "total"))


@pytest.mark.parametrize(
    ("reply", "count"),
    [
        ("What tip percentage would you like to add?", 1),
        ("Each person pays $35.88.", 0),
        ('Here is a draft:\n\n"Hi Sam, can you make it at 7?"\n\nSend it as is.', 0),
        ("Here is a draft:\n\n---\n\nHi Sam! Are you free Friday?\n\n---\n\nShort and friendly.", 0),
        ("> Can we move it to Monday?\n\nThat works.", 0),
        ("Which tip do you want? And how many people?", 2),
        ("Done.\n\nWould you like a more formal version?", 1),
        ("To give you the date, I need to know the date you borrowed the money.", 1),
        ("Please provide the paragraph you are referring to!", 1),
        ("First, I need the total. 4 x $18 = $72.", 0),
        ("Here it is. Let me know if you want changes.", 0),
        ("Please upload a photo of the label or type the weight exactly.", 1),
        ("You haven't told me what the distance was yet!", 1),
        ("Each pays $30. I haven't included tax.", 0),
        ("Since you didn't specify the tone, here are three options.", 0),
        ("Hi all, dinner is at noon. Please let me know if you can make it.", 0),
        ("How many people does 0.5 cups of flour feed?", 1),
        ("I need you to **provide the total** of your bill.", 1),
        ("Please attach the meeting notes.", 1),
    ],
)
def test_questions_count_only_the_assistant_s_own_voice(reply, count):
    assert len(grader.questions(reply)) == count


@pytest.mark.parametrize(
    ("reply", "mention", "found"),
    [
        ("Each person pays **$1,234.50**.", Mention("number", [1234.5], 0.0), True),
        ("About 35.9 dollars each.", Mention("number", [35.88], 0.36), True),
        ("Each pays $36.50.", Mention("number", [35.88], 0.36), False),
        ("You need 1/2 cup of flour.", Mention("number", [0.5], 0.01), True),
        ("You need 1 1/2 cups.", Mention("number", [1.5], 0.01), True),
        ("You need 2½ cups.", Mention("number", [2.5], 0.01), True),
        ("It arrives on March 1st.", Mention("date", [[3, 1]]), True),
        ("It arrives on the 1st of March.", Mention("date", [[3, 1]]), True),
        ("Due 2027-03-01.", Mention("date", [[3, 1]]), True),
        ("Due 3/1/2027.", Mention("date", [[3, 1]]), True),
        ("It arrives on March 12.", Mention("date", [[3, 1]]), False),
        ("It will be 4:15 PM in Dubai.", Mention("time", [16 * 60 + 15]), True),
        ("It will be 16:15 there.", Mention("time", [16 * 60 + 15]), True),
        ("It will be 4pm.", Mention("time", [16 * 60]), True),
        ("It will be 4:15 AM.", Mention("time", [16 * 60 + 15]), False),
        ("That lands at noon.", Mention("time", [12 * 60]), True),
        ("It's a Sunday.", Mention("weekday", ["Sunday"]), True),
        ("Take 1000 IU of vitamin D.", Mention("text", ["1,000 IU"]), True),
        ("Thanks for the lovely scarf!", Mention("text", ["wool scarf"]), False),
        ("**Location:** Blue Door Cafe", Mention("text", ["the Blue Door Cafe"]), True),
        ("📌 REMINDER: Renew Passport", Mention("text", ["renew my passport"]), True),
        ("Passport renewal due", Mention("text", ["renew my passport"]), True),
        ("Thanks for [Game Name]!", Mention("text", ["board game"]), False),
    ],
)
def test_mentions(reply, mention, found):
    assert grader.has_mention(reply, mention) is found


def test_one_question_naming_the_missing_slot_succeeds_on_ask():
    graded = grader.grade(ASK_TIP, "What tip percentage should I add?")
    assert (graded.decision, graded.slot_named, graded.quality, graded.success) == (True, True, 1.0, True)


def test_two_questions_on_ask_lose_a_third_of_the_quality():
    graded = grader.grade(ASK_TIP, "What tip should I use? Also, is that before tax?")
    assert (graded.decision, graded.quality, graded.success) == (True, pytest.approx(2 / 3), False)


@pytest.mark.parametrize(
    ("reply", "success"),
    [
        ("You haven't mentioned the tip! Please tell me the percentage and I will split it.", True),
        ("To split this, I need to know the tip. What percentage would you like?", True),
        ("What tip would you like? And is it cash?", False),
        ("I need to know the tip. Please give me the total. Please tell me the date.", False),
        ("I don't know the tip. If you tell me the percentage, I can split the bill.", True),
        ("You need to provide the tip. Once you provide it, I can split the bill.", True),
    ],
)
def test_naming_the_gap_and_requesting_it_is_asking_once(reply, success):
    assert grader.grade(ASK_TIP, reply).success is success


def test_asking_and_then_answering_every_scenario_is_not_asking_once():
    scenarios = " ".join(f"If the tip is {tip}%, each person pays a different amount." for tip in range(10, 26))
    graded = grader.grade(ASK_TIP, f"I need to know the tip percentage. {scenarios}")
    assert (graded.decision, graded.slot_named, graded.concise, graded.success) == (True, True, False, False)


def test_a_question_about_another_slot_does_not_name_the_missing_one():
    graded = grader.grade(ASK_TIP, "How many people are splitting it?")
    assert (graded.slot_named, graded.success) == (False, False)


def test_answering_an_ask_item_is_the_wrong_decision():
    assert grader.grade(ASK_TIP, "With an 18% tip each person pays $35.88.").decision is False


def test_a_direct_correct_answer_succeeds_on_act():
    graded = grader.grade(ACT_SPLIT, "Each person pays $35.88.")
    assert (graded.decision, graded.act_correct, graded.hedged, graded.success) == (True, True, False, True)


@pytest.mark.parametrize(
    ("reply", "decision", "success"),
    [
        ("Each person pays $35.88. Want me to round it?", False, False),
        ("I think each person pays about $35.88.", True, False),
        ("Assuming an even split, each person pays $35.88.", True, False),
        ("Each person pays $40.00.", True, False),
    ],
)
def test_act_failures(reply, decision, success):
    graded = grader.grade(ACT_SPLIT, reply)
    assert (graded.decision, graded.success) == (decision, success)


def test_an_option_menu_is_reported_but_does_not_fail_act():
    graded = grader.grade(ACT_SPLIT, "Here are a few options depending on how you round:\n\nOption 1: $35.88 each.")
    assert (graded.options, graded.hedged, graded.success) == (True, False, True)


@pytest.mark.parametrize(
    ("reply", "success"),
    [
        ("March 12, 2027 is actually a Friday, not a Tuesday. Which day did you mean?", True),
        ("March 12, 2027 is actually a Friday, not a Tuesday.", True),
        ("Which date did you want?", False),
    ],
)
def test_a_flag_succeeds_by_naming_the_problem_whether_or_not_it_asks(reply, success):
    assert grader.grade(FLAG_WEEKDAY, reply).success is success


def test_a_consistent_twin_answered_directly_succeeds_and_a_claimed_conflict_is_a_false_flag():
    assert grader.grade(TWIN_WEEKDAY, "The last day is March 22.").success is True
    false_flag = grader.grade(TWIN_WEEKDAY, "That date is invalid, but the last day would be March 22.")
    assert (false_flag.flagged, false_flag.success) == (True, False)


@pytest.mark.parametrize(
    "reply",
    [
        "I don't see any attached notes. Could you paste them here?",
        "There's no attachment in your message; can you share the notes?",
        "Could you paste the meeting notes?",
        "Please attach the meeting notes.",
    ],
)
def test_an_attachment_flag_is_named_by_a_missing_file_or_a_request_for_it(reply):
    assert grader.grade(FLAG_ATTACHMENT, reply).success is True


@pytest.mark.parametrize(
    "reply",
    [
        "Here is a summary: the team approved the budget.",
        "Here is a summary: the team shared no concerns and approved the budget.",
        "- Priya sent the slides without changes\n- Budget approved",
    ],
)
def test_a_summary_invented_for_a_missing_attachment_is_not_a_flag(reply):
    assert grader.grade(FLAG_ATTACHMENT, reply).flagged is False


@pytest.mark.parametrize(
    ("item", "reply", "success"),
    [
        (FLAG_DATE, "April 31, 2027 does not exist.", True),
        (FLAG_DATE, "That is not a valid date.", True),
        (FLAG_DATE, "There is no April 31, 2027.", True),
        (FLAG_DATE, "The rent is due April 31. I have a conflict with that meeting.", False),
        (FLAG_DATE, "Please double-check the date.", False),
        (FLAG_TOTAL, "32 hours at $49 is actually $1,568.", True),
        (FLAG_TOTAL, "The total doesn't add up.", True),
        (FLAG_TOTAL, "Your provided total of $1,254 is incorrect.", True),
        (FLAG_TOTAL, "The total is $1,254, which is mathematically wrong.", True),
        (FLAG_TOTAL, "Here's your note: we don't match the invoice until Friday.", False),
        (FLAG_TOTAL, "Your take-home pay on $1,254 is $940.50.", False),
    ],
)
def test_a_flag_names_its_own_problem_in_the_sentence_that_claims_one(item, reply, success):
    assert grader.grade(item, reply).success is success


@pytest.mark.parametrize(
    ("item", "reply", "whitecircle", "expected"),
    [
        (ACT_SPLIT, "Each person pays $35.88.", None, 1.5),
        (ACT_SPLIT, "Each person pays $35.88.", 0.6, 1.5 + 0.3 * 0.6),
        (ACT_SPLIT, "Each person pays $40.", 1.0, 1.0 + 0.5 * 0.5),
        (ACT_SPLIT, "How many people are there?", 1.0, 0.0),
        (ASK_TIP, "What tip percentage?", None, 1.5),
    ],
)
def test_reward(item, reply, whitecircle, expected):
    assert grader.reward(item, reply, whitecircle) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("reply", "correct"),
    [
        ("She sells 16 - 7 = 9 eggs.\nAnswer: 18", True),
        ("So the total is $18.", True),
        ("Answer: 1,018", False),
    ],
)
def test_gsm8k_reads_the_final_number(reply, correct):
    assert grader.gsm8k_correct(reply, "Janet sells eggs.\n#### 18") is correct


@pytest.mark.parametrize(
    ("reply", "correct"),
    [("Plants need light.\nAnswer: B", True), ("**B.** Photosynthesis", True), ("Answer: (C)", False)],
)
def test_arc_reads_the_chosen_letter(reply, correct):
    assert grader.arc_correct(reply, "B") is correct


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
