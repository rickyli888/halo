"""Document preparation: feed parsing, markdown cleaning, trimming to a budget and near-duplicate detection."""

import pytest

from scripts.constraint_following.documents import (
    Document,
    Page,
    Source,
    _feed_candidates,
    build_document,
    clean_markdown,
    near_duplicates,
    trim_to_budget,
)

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>A</title><link>https://example.org/a</link><pubDate>Mon, 07 Dec 2026 10:00:00 +0000</pubDate></item>
</channel></rss>"""
ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><published>2026-12-07T18:54:29Z</published>
<link href="https://arxiv.org/abs/1" rel="alternate"/><link href="https://arxiv.org/pdf/1" rel="related"/></entry>
</feed>"""
SOURCE = Source(name="feed", genre="blog", license="CC-BY-4.0", kind="rss", endpoint="https://example.org/feed")
PROSE = "The council approved the transit budget after a long public debate about service."


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (RSS, ("https://example.org/a", "2026-12-07T10:00:00+00:00")),
        (ATOM, ("https://arxiv.org/abs/1", "2026-12-07T18:54:29+00:00")),
    ],
)
def test_feed_entry_link_and_date(body, expected):
    (candidate,) = _feed_candidates(SOURCE, body)
    assert (candidate.url, candidate.published_at) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("Cookies banner text here.\n\n# Title\n\nBody text.", "# Title\n\nBody text."),
        ("Read [the report](https://x.org/r) now. ![logo](https://x.org/l.png)", "Read the report now."),
        (
            "- Home\n- About us\n\nA long sentence about the budget stays here.",
            "A long sentence about the budget stays here.",
        ),
        ("Skip to content\n\nBody text stays.", "Body text stays."),
        ("Born in 1973.[\\[1\\]](https://w.org/x#c1)", "Born in 1973."),
        ("In 2020[\\[update\\]](https://w.org/x) the tower opened.", "In 2020 the tower opened."),
        ("Badge [![Open issues](https://x.org/b.svg)](https://x.org/p 'Open issues') here.", "Badge  here."),
        ("Line one<br>line two in <b>bold</b>.", "Line one line two in bold."),
        ('Try [the tool](https://x.org/a_(b) "External link (opens in new tab)") today.', "Try the tool today."),
        ("```\nkubectl get pods\n```", "```\nkubectl get pods\n```"),
    ],
)
def test_clean_markdown(markdown, expected):
    assert clean_markdown(markdown) == expected


def test_footer_marker_ends_the_page_after_enough_content():
    body = "\n\n".join(f"{PROSE} Item {index}." for index in range(10))
    markdown = f"# Title\n\n{body}\n\n## See also\n\nA board page that should not remain in the text."
    assert clean_markdown(markdown) == f"# Title\n\n{body}"


def test_trim_keeps_whole_paragraphs_within_budget():
    text = "one two three\n\nfour five six\n\nseven eight nine"
    assert trim_to_budget(text, 7) == "one two three\n\nfour five six"


def test_build_document_records_provenance():
    page = Page(
        url="https://example.org/a",
        source="govuk_news",
        published_at="2026-12-07T10:00:00+00:00",
        fetched_at="2026-12-08T10:00:00+00:00",
        title=" Budget ",
        markdown="# Budget\n\n" + PROSE,
    )
    document = build_document(page, word_budget=100)
    assert (document.license, document.title, document.word_count, document.document_id) == (
        "OGL-UK-3.0",
        "Budget",
        15,
        "b5b10dd0429e69ac",
    )


def make_document(document_id: str, text: str) -> Document:
    return Document(
        document_id=document_id,
        url=f"https://example.org/{document_id}",
        source="govuk_news",
        genre="news",
        license="OGL-UK-3.0",
        title="t",
        published_at=None,
        fetched_at="2026-12-08T10:00:00+00:00",
        word_count=len(text.split()),
        text=text,
    )


def test_near_duplicates_flag_the_later_copy_only():
    other = "A completely different page about museum opening hours and ticket prices for the winter season."
    documents = [
        make_document("first", PROSE * 3),
        make_document("copy", PROSE * 3 + " Updated."),
        make_document("other", other * 3),
    ]
    assert near_duplicates(documents) == {"copy"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
