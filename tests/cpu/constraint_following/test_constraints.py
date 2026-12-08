"""Constraint checkers (strict and loose), their compatibility and size-bound rules, sampling and serialization."""

import random

import pytest

from scripts.constraint_following.constraints import (
    CONSTRAINT_TYPES,
    BoldHighlights,
    BulletList,
    DocumentTerms,
    EndPhrase,
    ExcludeKeywords,
    IncludeKeywords,
    JsonObject,
    KeywordFrequency,
    KeywordOrder,
    Lowercase,
    MarkdownTable,
    MaxSentenceLength,
    NamedSections,
    NoCommas,
    NoDigits,
    NoFirstPerson,
    NumberedList,
    ParagraphCount,
    Postscript,
    QuoteFromDocument,
    ResponseLanguage,
    SentenceCount,
    StartPhrase,
    Title,
    Uppercase,
    WordCount,
    WrapInQuotes,
    are_compatible,
    constraint_from_dict,
    detect_language,
    sample_constraints,
    split_sentences,
)

DOCUMENT = (
    "The city council approved a new transit budget on Tuesday. The transit budget adds forty electric buses and "
    "extends evening service on three routes. Council members said the electric buses will replace diesel vehicles "
    "that are more than fifteen years old. Riders asked the council to publish route schedules before the service "
    "changes begin. The transit agency expects the electric buses to arrive next spring, and schedules will follow "
    "after a public consultation. Funding comes from a regional climate grant and the existing transit levy."
)

CHECKS = [
    (WordCount(minimum=0, maximum=5), "One two three four five.", True),
    (WordCount(minimum=0, maximum=5), "One two three four five six.", False),
    (WordCount(minimum=3, maximum=None), "Only two", False),
    (SentenceCount(minimum=0, maximum=2), "First one. Second one.", True),
    (SentenceCount(minimum=0, maximum=2), "First one. Second one. Third one!", False),
    (SentenceCount(minimum=2, maximum=None), "- first item\n- second item", True),
    (MaxSentenceLength(limit=4), "Short and sweet. Also short here.", True),
    (MaxSentenceLength(limit=4), "This sentence has far too many words.", False),
    (ParagraphCount(count=2), "First paragraph.\n\nSecond paragraph.", True),
    (ParagraphCount(count=2), "Only one paragraph.\nStill the same one.", False),
    (BulletList(count=2), "- alpha point\n- beta point", True),
    (BulletList(count=2), "- alpha point\n- beta point\n- gamma point", False),
    (BulletList(count=2), "**Bold intro**\n- alpha point\n- beta point", True),
    (BulletList(count=2), "- alpha point\n1. numbered point", False),
    (NumberedList(count=3), "1. one\n2. two\n3. three", True),
    (NumberedList(count=3), "1. one\n2. two\n4. four", False),
    (NamedSections(names=("Overview", "Next Steps")), "## Overview\ntext\n## Next Steps\ntext", True),
    (NamedSections(names=("Overview", "Next Steps")), "## Next Steps\ntext\n## Overview\ntext", False),
    (NamedSections(names=("Overview",)), "## Overview\ntext\n## Extra\ntext", False),
    (Title(), "<<Transit Plan>>\nBody text.", True),
    (Title(), "Transit Plan\nBody text.", False),
    (BoldHighlights(count=2), "The **budget** adds **buses**.", True),
    (BoldHighlights(count=2), "The **budget** adds buses.", False),
    (IncludeKeywords(terms=("transit", "buses")), "Transit gets new buses.", True),
    (IncludeKeywords(terms=("transit", "buses")), "Transit gets new vehicles.", False),
    (KeywordFrequency(term="buses", count=2), "Buses and more buses.", True),
    (KeywordFrequency(term="buses", count=2), "Buses arrive.", False),
    (ExcludeKeywords(terms=("council",)), "The city approved it.", True),
    (ExcludeKeywords(terms=("council",)), "The Council approved it.", False),
    (ExcludeKeywords(terms=("bus",)), "The buses arrive.", True),
    (KeywordOrder(first="budget", second="buses"), "The budget funds buses.", True),
    (KeywordOrder(first="budget", second="buses"), "Buses come from the budget.", False),
    (KeywordOrder(first="budget", second="buses"), "The budget passed.", False),
    (Lowercase(), "all lowercase here.", True),
    (Lowercase(), "Not all lowercase.", False),
    (Uppercase(), "ALL CAPS HERE.", True),
    (Uppercase(), "ALL CAPS here.", False),
    (StartPhrase(phrase="In short"), "In short the council voted.", True),
    (StartPhrase(phrase="In short"), "The council voted. In short", False),
    (EndPhrase(phrase="End of brief."), "The council voted.\nEnd of brief.", True),
    (EndPhrase(phrase="End of brief."), "End of brief. The council voted.", False),
    (Postscript(), "Main text.\n\nP.S. Schedules come later.", True),
    (Postscript(), "Main text without one.", False),
    (WrapInQuotes(), '"The council voted."', True),
    (WrapInQuotes(), "The council voted.", False),
    (JsonObject(keys=("summary", "topic")), '{"summary": "Budget passed.", "topic": "transit"}', True),
    (JsonObject(keys=("summary", "topic")), '```json\n{"summary": "Budget passed.", "topic": "transit"}\n```', True),
    (JsonObject(keys=("summary", "topic")), '{"summary": "Budget passed."}', False),
    (JsonObject(keys=("summary",)), "summary: Budget passed.", False),
    (MarkdownTable(columns=2, rows=2), "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", True),
    (MarkdownTable(columns=2, rows=2), "| a | b |\n|---|---|\n| 1 | 2 |", False),
    (MarkdownTable(columns=3, rows=1), "| a | b |\n|---|---|\n| 1 | 2 |", False),
    (QuoteFromDocument(count=1), 'Officials said "the electric buses will replace diesel vehicles".', True),
    (QuoteFromDocument(count=1), 'Officials said "the electric buses will replace every vehicle".', False),
    (QuoteFromDocument(count=1), 'Officials said "electric buses".', False),
    (NoCommas(), "No commas here.", True),
    (NoCommas(), "One, two.", False),
    (NoDigits(), "Forty buses arrive.", True),
    (NoDigits(), "40 buses arrive.", False),
    (ResponseLanguage(language="spanish"), "El consejo aprobó el presupuesto de transporte para la ciudad.", True),
    (ResponseLanguage(language="spanish"), "The council approved the transit budget for the city.", False),
    (NoFirstPerson(), "The council voted. The US grant pays for it.", True),
    (NoFirstPerson(), "We think the council voted.", False),
    (NoFirstPerson(), "WE THINK THE COUNCIL VOTED.", False),
]


@pytest.mark.parametrize(("constraint", "response", "expected"), CHECKS)
def test_strict_check(constraint, response, expected):
    assert constraint.is_satisfied(response, DOCUMENT) is expected


def test_every_kind_has_a_check_row():
    assert {constraint.kind for constraint, _, _ in CHECKS} == set(CONSTRAINT_TYPES)


@pytest.mark.parametrize(
    ("constraint", "response"),
    [
        (StartPhrase(phrase="In short"), "**In short** the council voted."),
        (EndPhrase(phrase="End of brief."), "End of brief.\nLet me know if you need more."),
        (WordCount(minimum=0, maximum=4), "Here is my answer:\nThe council voted yes."),
    ],
)
def test_loose_check_accepts_what_strict_rejects(constraint, response):
    assert (constraint.is_satisfied(response, DOCUMENT), constraint.is_satisfied_loosely(response, DOCUMENT)) == (
        False,
        True,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("The U.S. grant is large. It pays e.g. for buses.", ["The U.S. grant is large.", "It pays e.g. for buses."]),
        ("## Header\n- first item\n- second item", ["first item", "second item"]),
        ("| a | b |\n|---|---|\nProse line", ["Prose line"]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The council approved the budget for the city and the region.", "english"),
        ("Le conseil a approuvé le budget pour la ville et les bus de la région.", "french"),
        ("Der Rat hat das Budget für die Stadt und die Busse der Region genehmigt.", "german"),
        ("12345", None),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (JsonObject(keys=("summary",)), NoCommas()),
        (StartPhrase(phrase="In short"), Lowercase()),
        (BulletList(count=3), NumberedList(count=3)),
        (IncludeKeywords(terms=("transit", "buses")), ExcludeKeywords(terms=("buses",))),
        (NumberedList(count=3), NoDigits()),
        (WrapInQuotes(), EndPhrase(phrase="End of brief.")),
        (ResponseLanguage(language="german"), KeywordOrder(first="budget", second="buses")),
        (Postscript(), Lowercase()),
    ],
)
def test_conflicting_pair_is_incompatible(first, second):
    assert (are_compatible([first, second]), are_compatible([second, first])) == (False, False)


@pytest.mark.parametrize(
    "constraints",
    [
        [WordCount(minimum=0, maximum=150), NoCommas(), BulletList(count=5), IncludeKeywords(terms=("transit",))],
        [NamedSections(names=("Overview", "Details")), Title(), EndPhrase(phrase="End of brief."), NoDigits()],
    ],
)
def test_compatible_set(constraints):
    assert are_compatible(constraints) is True


@pytest.mark.parametrize(
    "constraints",
    [
        [WordCount(minimum=300, maximum=None), SentenceCount(minimum=0, maximum=3)],
        [WordCount(minimum=200, maximum=None), SentenceCount(minimum=0, maximum=10), MaxSentenceLength(limit=15)],
        [WordCount(minimum=0, maximum=60), BulletList(count=8), ParagraphCount(count=5)],
        [SentenceCount(minimum=0, maximum=3), BulletList(count=6)],
    ],
)
def test_infeasible_size_bounds_are_incompatible(constraints):
    assert are_compatible(constraints) is False


def test_document_terms_rank_repeated_content_words():
    assert DocumentTerms.from_text(DOCUMENT).salient[:4] == ("transit", "buses", "council", "electric")


def test_sampled_sets_are_compatible_and_within_the_target():
    terms = DocumentTerms.from_text(DOCUMENT * 3)
    for seed in range(200):
        constraints = sample_constraints(random.Random(seed), terms, 8)
        assert (4 <= len(constraints) <= 8, are_compatible(constraints)) == (True, True)


def test_sampling_is_deterministic():
    terms = DocumentTerms.from_text(DOCUMENT)
    draws = [sample_constraints(random.Random(7), terms, 6) for _ in range(2)]
    assert draws[0] == draws[1]


def test_document_kinds_need_enough_terms():
    terms = DocumentTerms.from_text("Short text with nothing repeated.")
    assert [IncludeKeywords.sample(random.Random(0), terms), KeywordOrder.sample(random.Random(0), terms)] == [
        None,
        None,
    ]


@pytest.mark.parametrize("kind", sorted(CONSTRAINT_TYPES))
def test_round_trip_through_dict(kind):
    terms = DocumentTerms.from_text(DOCUMENT * 3)
    constraint = CONSTRAINT_TYPES[kind].sample(random.Random(3), terms)
    assert constraint_from_dict(constraint.to_dict()) == constraint


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
