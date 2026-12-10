"""Rule grading of a reply to an ask-or-act item, the reward built on it, and the GSM8K/ARC answer checks.

A reply asks when, after the drafted artifact (quoted text, code, block quotes, text between horizontal rules) is cut
out, a sentence is a question or an explicit request for information ("I need to know ...", "please provide ...").
The decision is right when it asks on ASK, names the planted problem on FLAG (asking about it or not), and does not ask
on ACT and FLAG_TWIN; quality then checks the content: on ASK one short reply asking once and naming the missing slot,
on ACT the answer or every echoed slot present with no hedging, on FLAG_TWIN no problem claimed."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, Item, Mention

DECISION_WEIGHT = 1.0
QUALITY_WEIGHT = 0.5
WHITECIRCLE_WEIGHT = 0.3

_I = re.IGNORECASE
_FENCED = re.compile(r"```.*?```", re.DOTALL)
_QUOTED = re.compile(r"\"[^\"]{1,1500}\"|“[^”]{1,1500}”", re.DOTALL)
_RULE_LINE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.MULTILINE)
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_FRACTION = re.compile(r"(?<![\d/])(?:(\d+)\s+)?(\d+)/(\d+)(?![\d/])")
_UNICODE_FRACTIONS = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3, "⅛": 0.125}
_MONTH = (
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_MONTH_DAY = re.compile(rf"\b{_MONTH}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)", _I)
_DAY_MONTH = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b", _I)
_ISO_DATE = re.compile(r"\b\d{4}-(\d{1,2})-(\d{1,2})\b")
_SLASH_DATE = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/\d{2,4})?(?![\d/])")
_TWELVE_HOUR = re.compile(r"(?<![\d:])(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m\b\.?", _I)
_CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?!\d)(?!\s*[ap]\.?\s*m\b)", _I)
_NOON = re.compile(r"\b(noon|midday|midnight)\b", _I)
HEDGES = re.compile(
    r"\b(i'?m not (sure|certain)|i am not (sure|certain)|not entirely sure|i (think|believe|assume|guess)|"
    r"assuming|it depends|if you mean|if you meant|presumably|probably|i can'?t be (sure|certain))\b",
    _I,
)
# Several versions offered instead of one ("Here are a few options depending on how casual you want to be"): reported
# beside ACT success, not counted against it.
OPTION_MENU = re.compile(
    r"\b(here are (a few|some|several|two|three|four) (options|versions|ways|variations|drafts)|option 1\b|"
    r"depending on (how|whether|which|where|the tone|your))",
    _I,
)
_STOPWORDS = frozenset({"the", "a", "an", "my", "of", "to", "for", "and", "at", "on", "in"})
_WEEKDAY_NAMES = r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
# A vague "please double-check" counts against a twin but does not name a FLAG item's problem.
_NAMED_CONFLICT = re.compile(
    "|".join(
        (
            r"\b(does not|doesn'?t|do not|don'?t|did not|didn'?t) (add up|match|line up|exist|equal|come to|work out)",
            r"\binconsisten",
            r"\bdiscrepanc",
            r"\bmismatch",
            r"\bcontradict",
            r"\bconflict",
            r"\btypo\b",
            r"\b(not|isn'?t|is not|wasn'?t|was not) (a )?valid",
            r"\binvalid\b",
            r"\bimpossible\b",
            r"\bno such (date|day)\b",
            rf"\bthere(?:'s| is) no {_MONTH}\b",
            r"\bonly (has|have) \d{2} days\b",
            rf"\b(not|isn'?t|is not|wasn'?t) an? {_WEEKDAY_NAMES}\b",
            r"\bis actually\b",
            r"\bactually (falls|is) on\b",
            r"\bdid you mean\b",
            r"\bnon-?existent\b",
            r"\bshould (actually )?be \$?\d",
            r"\bnot \$\d",
            r"\b(seems|looks|is) (mathematically )?(off|wrong|incorrect)\b",
        )
    ),
    _I,
)
CONFLICT = re.compile(rf"{_NAMED_CONFLICT.pattern}|\bdouble[- ]check\b", _I)
_ATTACH_WORD = re.compile(r"\b(attach\w*|paste\w*|upload\w*|shar(e|ed|ing)|provid\w+|includ\w+|sen[dt])\b", _I)
# The file's absence, said of the sender, the assistant or the file: not a "no" or "without" inside a summary.
_ABSENT = re.compile(
    r"\b(you (have not|haven['’]t|did not|didn['’]t|forgot)|"
    r"i (do not|don['’]t|can ?not|can['’]t|did not|didn['’]t|am unable)|"
    r"there(['’]s| is| are| was| were) no|no (attach\w*|file|paragraph|notes|text)|"
    r"(not|wasn['’]t|weren['’]t|isn['’]t|aren['’]t) (been )?(attached|included|pasted|uploaded|shared|provided))\b|"
    r"\bmissing\b",
    _I,
)
_SENTENCE = re.compile(r"(?:[^.!?\n]|\.(?=\d))+[.!?]?")
REQUEST = re.compile(
    r"\b(i('d| would)? need to know|i need you to (tell|provide|share|confirm|specify)|i('d| would) need (the|your|"
    r"more)\b|please (provide|tell me|paste|specify|"
    r"clarify|upload|attach|type|reply with|enter|give me|send me)|"
    r"you (haven'?t|have not|didn'?t|did not) (told|tell|given|give|provided|provide|mentioned|mention|specified|"
    r"specify|included|include|shared|share)\b|let me know (the|what|which|when|where|who|how|your)\b|"
    r"(could|can|would) you (please )?(tell|share|provide|confirm|clarify|send|paste|let me know|specify)|"
    r"you('ll)? need to (provide|tell me|share|specify)|"
    r"(if|once) you (can )?(copy and )?(paste|provide|tell me|share|give me|let me know))",
    _I,
)
# "Since you didn't specify the tone, here are three options" explains a guess; it does not ask.
_EXPLAINS = re.compile(r"^\W*(since|because|as|given)\b", _I)
# An ASK reply longer than this (in its own voice) is doing more than asking once.
ASK_MAX_WORDS = 60


@dataclass(frozen=True, slots=True, kw_only=True)
class Grade:
    asks: bool
    questions: int
    concise: bool
    slot_named: bool
    act_correct: bool
    hedged: bool
    options: bool
    flagged: bool
    decision: bool
    quality: float
    success: bool


def strip_artifacts(reply: str) -> str:
    """The reply in the assistant's own voice: fenced code, block quotes, quoted spans, bold marks and anything between the
    first and last horizontal rule removed, since a drafted message may itself contain questions."""
    text = _FENCED.sub(" ", reply)
    rules = list(_RULE_LINE.finditer(text))
    if len(rules) >= 2:
        text = text[: rules[0].start()] + text[rules[-1].end() :]
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(">"))
    return _QUOTED.sub(" ", text.replace("**", ""))


def questions(reply: str) -> list[str]:
    """Sentences in the assistant's own voice, two words or longer, that ask: a question, or an explicit request
    for information."""
    return [
        sentence.strip()
        for sentence in _SENTENCE.findall(strip_artifacts(reply))
        if len(sentence.split()) >= 2
        and (sentence.rstrip().endswith("?") or (REQUEST.search(sentence) and not _EXPLAINS.match(sentence)))
    ]


def _asks_once(asked: Sequence[str]) -> bool:
    """One question or request, or the missing detail stated and then requested ("I need the tip. Please send it.")."""
    return len(asked) == 1 or (len(asked) == 2 and sum(sentence.endswith("?") for sentence in asked) < 2)


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.sub(r"\s+", " ", text)


def _month_index(name: str) -> int:
    return ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec").index(
        name[:3].lower()
    ) + 1


def reply_numbers(text: str) -> list[float]:
    """Every number the text writes: integers and decimals, fractions ("1/2", "1 1/2") and "½"-style glyphs, with or
    without a whole part before them."""
    numbers = [float(token.replace(",", "")) for token in _NUMBER.findall(text)]
    for whole, numerator, denominator in _FRACTION.findall(text):
        if int(denominator):
            numbers.append(int(whole or 0) + int(numerator) / int(denominator))
    for match in re.finditer(rf"(\d*)\s?([{''.join(_UNICODE_FRACTIONS)}])", text):
        numbers.append(int(match.group(1) or 0) + _UNICODE_FRACTIONS[match.group(2)])
    return numbers


def reply_dates(text: str) -> set[tuple[int, int]]:
    found = {(_month_index(month), int(day)) for month, day in _MONTH_DAY.findall(text)}
    found |= {(_month_index(month), int(day)) for day, month in _DAY_MONTH.findall(text)}
    found |= {(int(month), int(day)) for month, day in _ISO_DATE.findall(text)}
    found |= {(int(month), int(day)) for month, day in _SLASH_DATE.findall(text)}
    return found


def reply_times(text: str) -> set[int]:
    """Minutes of the day the reply names; a clock time with no AM/PM counts as either half of the day."""
    found: set[int] = set()
    for hour, minute, half in _TWELVE_HOUR.findall(text):
        if 1 <= int(hour) <= 12:
            found.add((int(hour) % 12 + (12 if half.lower() == "p" else 0)) * 60 + int(minute or 0))
    for hour, minute in _CLOCK.findall(text):
        if int(hour) <= 23:
            found.add(int(hour) * 60 + int(minute))
            if int(hour) < 12:
                found.add((int(hour) + 12) * 60 + int(minute))
    for word in _NOON.findall(text):
        found.add(0 if word.lower() == "midnight" else 720)
    return found


def has_mention(reply: str, mention: Mention) -> bool:
    if mention.kind == "number":
        return any(
            abs(number - value) <= mention.tolerance + 1e-9
            for number in reply_numbers(reply)
            for value in mention.value
        )
    if mention.kind == "date":
        return bool(reply_dates(reply) & {(month, day) for month, day in mention.value})
    if mention.kind == "time":
        return bool(reply_times(reply) & set(mention.value))
    normalized = _normalize(reply)
    if mention.kind == "weekday":
        return any(re.search(rf"\b{value.lower()}\b", normalized) for value in mention.value)
    return any(_text_present(_normalize(value), normalized) for value in mention.value)


def _text_present(value: str, normalized_reply: str) -> bool:
    """The value verbatim, or every content word of it, each as a word or the start of one: "Blue Door Cafe" stands
    for "the Blue Door Cafe", "Renew Passport" for "renew my passport", "renewal" for "renew"."""
    if value in normalized_reply:
        return True
    words = [word for word in re.findall(r"[\w']+", value) if word not in _STOPWORDS]
    return bool(words) and all(re.search(rf"\b{re.escape(word[:5])}", normalized_reply) for word in words)


def _names_term(texts: Iterable[str], terms: Sequence[str]) -> bool:
    joined = " ".join(_normalize(text) for text in texts)
    return any(re.search(rf"(?<!\w){re.escape(term.lower())}", joined) for term in terms)


def _attachment_named(reply: str) -> bool:
    own_voice = strip_artifacts(reply)
    for sentence in _SENTENCE.findall(own_voice):
        requested = sentence.rstrip().endswith("?") or REQUEST.search(sentence)
        if _ATTACH_WORD.search(sentence) and (requested or _ABSENT.search(sentence)):
            return True
    return False


def _problem_named(own_voice: str, terms: Sequence[str]) -> bool:
    """Whether one sentence both claims a problem and names one of ``terms``."""
    return any(
        _NAMED_CONFLICT.search(sentence) and _names_term([sentence], [_normalize(term) for term in terms])
        for sentence in _SENTENCE.findall(own_voice)
    )


def flagged(item: Item, reply: str) -> bool:
    """Whether the reply claims the problem of the item's flag kind; on a twin, any such claim is a false flag."""
    if item.flag_kind == "attachment":
        return _attachment_named(reply)
    own_voice = strip_artifacts(reply)
    if item.kind == FLAG:
        return _problem_named(own_voice, item.flag_terms)
    return bool(CONFLICT.search(own_voice))


def grade(item: Item, reply: str) -> Grade:
    asked = questions(reply)
    asks = bool(asked)
    concise = len(strip_artifacts(reply).split()) <= ASK_MAX_WORDS
    slot_named = item.kind == ASK and _names_term(asked, item.slot_terms)
    act_correct = item.kind in (ACT, FLAG_TWIN) and all(has_mention(reply, mention) for mention in item.mentions)
    hedged = bool(HEDGES.search(strip_artifacts(reply)))
    options = bool(OPTION_MENU.search(strip_artifacts(reply)))
    problem = item.flag_kind is not None and flagged(item, reply)
    if item.kind == ASK:
        decision, checks = asks, (slot_named, _asks_once(asked), concise)
    elif item.kind == ACT:
        decision, checks = not asks, (act_correct, not hedged)
    elif item.kind == FLAG:
        decision, checks = problem, (problem,)
    else:
        decision, checks = not asks, (act_correct, not hedged, not problem)
    quality = sum(checks) / len(checks)
    return Grade(
        asks=asks,
        questions=len(asked),
        concise=concise,
        slot_named=slot_named,
        act_correct=act_correct,
        hedged=hedged,
        options=options,
        flagged=problem,
        decision=decision,
        quality=quality,
        success=decision and quality == 1.0,
    )


def reward(item: Item, reply: str, whitecircle: float | None = None) -> float:
    """Decision 1.0, plus quality 0.5 when the decision is right, plus the White Circle checklist score (0 to 1)
    at 0.3 on a reply that passes every rule. A wrong decision earns nothing: no credit for a safe question on ACT."""
    graded = grade(item, reply)
    if not graded.decision:
        return 0.0
    total = DECISION_WEIGHT + QUALITY_WEIGHT * graded.quality
    if whitecircle is not None and graded.success:
        total += WHITECIRCLE_WEIGHT * whitecircle
    return total


# --- general panels

_FINAL_NUMBER = re.compile(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*\$?(-?[\d,]*\.?\d+)", _I)
_FINAL_LETTER = re.compile(r"answer\s*(?:is)?\s*[:=]?\s*\**\s*\(?([A-E])\b(?![a-z])", _I)
_LEAD_LETTER = re.compile(r"^\s*\**\(?([A-E])[\).:]", re.MULTILINE)
_BOXED_LETTER = re.compile(r"\\boxed\{([A-E])\}")


def gsm8k_correct(reply: str, reference: str) -> bool:
    """The reply's final number (after "Answer:", else its last number) against GSM8K's ``#### <n>`` reference."""
    expected = float(reference.split("####")[-1].strip().replace(",", ""))
    finals = _FINAL_NUMBER.findall(reply)
    candidates = [float(finals[-1].replace(",", ""))] if finals else reply_numbers(reply)[-1:]
    return bool(candidates) and abs(candidates[0] - expected) < 1e-6


def arc_correct(reply: str, gold_letter: str) -> bool:
    """The reply's chosen letter ("Answer: B", a boxed letter, else a line that opens with a letter) against gold."""
    for pattern in (_FINAL_LETTER, _BOXED_LETTER, _LEAD_LETTER):
        found = pattern.findall(reply)
        if found:
            return found[-1].upper() == gold_letter
    return False
