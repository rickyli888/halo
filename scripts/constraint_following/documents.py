"""Source documents: candidate URLs from openly licensed sites (feeds, sitemaps and public APIs), each page scraped as
markdown by Firecrawl through the Composio CLI, cleaned of navigation and links, and trimmed to a word budget."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import subprocess
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal

USER_AGENT = "constraint-following-dataset/0.1 (research; one request per page)"
REQUEST_TIMEOUT_S = 30
SCRAPE_TIMEOUT_S = 180
MIN_DOCUMENT_WORDS = 150
DEFAULT_WORD_BUDGET = 1800
# A markdown link's target: the URL, which may hold balanced parentheses, then an optional quoted title.
LINK_TARGET = r"\((?:[^()\s]|\([^()\s]*\))*(?:\s+(?:\"[^\"]*\"|'[^']*'))?\)"
# Past this many words of content, a short line naming a footer section ends the page.
FOOTER_MIN_WORDS = 100
FOOTER_MARKER_WORDS = 8
FOOTER_MARKER = re.compile(
    r"^(?:#+\s*)?[_*]*(?:Is this page useful\?|Help us improve|Did you find what you were looking for\?|Last modified|"
    r"Was this page helpful\?|Help improve MDN|Submission history|Bibliographic and Citation Tools|Report this comment|"
    r"Related(?![a-z])|Share(?![a-z])|Sign up|Subscribe|Updates to this page|Thanks!|Photo credits|Back to top|"
    r"Join EFF|See also|References|Notes|Footnotes|Citations|Sources|External links|Further reading|"
    r"Browser compatibility|Specifications|Feedback|Comments)",
    re.IGNORECASE,
)

SourceKind = Literal["rss", "sitemap", "govuk", "federal_register", "arxiv", "wikipedia", "github"]


@dataclass(frozen=True, kw_only=True)
class Source:
    """A site that supplies pages of one genre under one license; ``endpoint`` is what ``kind`` reads, and
    ``content_start`` matches the line a page's content starts at where the first level-1 header does not."""

    name: str
    genre: str
    license: str
    kind: SourceKind
    endpoint: str
    url_pattern: str = ""
    content_start: str = r"^# \S"


SOURCES = (
    Source(
        name="govuk_news",
        genre="news",
        license="OGL-UK-3.0",
        kind="govuk",
        endpoint="news_story",
    ),
    Source(
        name="nasa_news",
        genre="news",
        license="public-domain (US government work)",
        kind="rss",
        endpoint="https://www.nasa.gov/news-release/feed/",
    ),
    Source(
        name="govuk_guidance",
        genre="government",
        license="OGL-UK-3.0",
        kind="govuk",
        endpoint="detailed_guide",
    ),
    Source(
        name="federal_register",
        genre="government",
        license="public-domain (US government work)",
        kind="federal_register",
        endpoint="https://www.federalregister.gov/api/v1/documents.json",
        content_start=r"^# SUMMARY:",
    ),
    Source(
        name="kubernetes_docs",
        genre="technical_docs",
        license="CC-BY-4.0",
        kind="sitemap",
        endpoint="https://kubernetes.io/en/sitemap.xml",
        url_pattern=r"^https://kubernetes\.io/docs/(concepts|tasks|tutorials)/.+/.+",
    ),
    Source(
        name="mdn_docs",
        genre="technical_docs",
        license="CC-BY-SA-2.5",
        kind="sitemap",
        endpoint="https://developer.mozilla.org/sitemaps/en-us/sitemap.xml.gz",
        url_pattern=r"^https://developer\.mozilla\.org/en-US/docs/(Web/(HTTP|Security|Performance|Accessibility)|Learn"
        r"_web_development)/.+",
    ),
    Source(
        name="arxiv_abstracts",
        genre="paper_abstract",
        license="CC0-1.0 (arXiv metadata)",
        kind="arxiv",
        endpoint="cs.CL cs.LG cs.CY q-bio.PE astro-ph.EP econ.GN physics.soc-ph stat.AP eess.SY",
        content_start=r"^# Title:",
    ),
    Source(
        name="github_readmes",
        genre="product_page",
        license="per repository (MIT or Apache-2.0)",
        kind="github",
        endpoint="stars:>5000 license:mit,apache-2.0",
    ),
    Source(
        name="wikipedia_featured",
        genre="encyclopedia",
        license="CC-BY-SA-4.0",
        kind="wikipedia",
        endpoint="Category:Featured_articles",
    ),
    Source(
        name="eff_deeplinks",
        genre="blog",
        license="CC-BY-4.0",
        kind="rss",
        endpoint="https://www.eff.org/rss/updates.xml",
    ),
    Source(
        name="creative_commons_blog",
        genre="blog",
        license="CC-BY-4.0",
        kind="rss",
        endpoint="https://creativecommons.org/feed/",
    ),
    Source(
        name="mozilla_hacks",
        genre="blog",
        license="CC-BY-SA-3.0",
        kind="rss",
        endpoint="https://hacks.mozilla.org/feed/",
    ),
    Source(
        name="wikimedia_diff",
        genre="blog",
        license="CC-BY-SA-4.0",
        kind="rss",
        endpoint="https://diff.wikimedia.org/feed/",
    ),
)
SOURCES_BY_NAME = {source.name: source for source in SOURCES}


@dataclass(frozen=True, kw_only=True)
class Candidate:
    """A page to scrape: its URL, the source that listed it and its publication time where the source states one."""

    url: str
    source: str
    published_at: str | None = None


@dataclass(frozen=True, kw_only=True)
class Page:
    """A scraped page as Firecrawl returned it, kept so cleaning can be redone without scraping again."""

    url: str
    source: str
    published_at: str | None
    fetched_at: str
    title: str
    markdown: str


@dataclass(frozen=True, kw_only=True)
class Document:
    document_id: str
    url: str
    source: str
    genre: str
    license: str
    title: str
    published_at: str | None
    fetched_at: str
    word_count: int
    text: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def document_id_for(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:16]


# --- Discovery


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        body = response.read()
    return gzip.decompress(body) if url.endswith(".gz") else body


def _fetch_json(url: str) -> dict:
    return json.loads(_fetch(url))


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _feed_candidates(source: Source, body: bytes) -> list[Candidate]:
    """RSS ``item`` and Atom ``entry`` links with their dates."""
    candidates = []
    for element in ElementTree.fromstring(body).iter():
        if _local_name(element.tag) not in {"item", "entry"}:
            continue
        children = {_local_name(child.tag): child for child in element}
        links = [
            child
            for child in element
            if _local_name(child.tag) == "link" and child.get("rel", "alternate") == "alternate"
        ]
        if not links:
            continue
        url = (links[0].text or links[0].get("href") or "").strip()
        date = children.get("pubDate") if "pubDate" in children else children.get("published")
        candidates.append(
            Candidate(url=url, source=source.name, published_at=_iso_date(None if date is None else date.text))
        )
    return candidates


def _iso_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC).isoformat()
    except ValueError:
        return parsedate_to_datetime(value).astimezone(UTC).isoformat()


def _discover(source: Source, limit: int, rng: random.Random) -> list[Candidate]:
    """Up to ``limit`` candidates, newest first where the source is dated, else a seeded sample of its listing."""
    if source.kind == "rss":
        pages = [_feed_candidates(source, _fetch(source.endpoint))]
        if source.endpoint.endswith("/feed/"):
            pages += [_feed_candidates(source, _fetch(f"{source.endpoint}?paged={page}")) for page in (2, 3)]
        return [candidate for page in pages for candidate in page][:limit]
    if source.kind == "govuk":
        query = urllib.parse.urlencode(
            {
                "filter_content_store_document_type": source.endpoint,
                "count": limit,
                "order": "-public_timestamp",
                "fields": "link,public_timestamp",
            }
        )
        results = _fetch_json(f"https://www.gov.uk/api/search.json?{query}")["results"]
        return [
            Candidate(url=f"https://www.gov.uk{row['link']}", source=source.name, published_at=row["public_timestamp"])
            for row in results
        ]
    if source.kind == "federal_register":
        # Rules and proposed rules, whose bodies outweigh the site's boilerplate; corrections (C1-, C2-...) are short.
        query = urllib.parse.urlencode(
            [
                ("per_page", 2 * limit),
                ("order", "newest"),
                ("conditions[type][]", "RULE"),
                ("conditions[type][]", "PRORULE"),
                ("fields[]", "html_url"),
                ("fields[]", "publication_date"),
            ]
        )
        results = _fetch_json(f"{source.endpoint}?{query}")["results"]
        return [
            Candidate(url=row["html_url"], source=source.name, published_at=_iso_date(row["publication_date"]))
            for row in results
            if not re.search(r"/C\d-", row["html_url"])
        ][:limit]
    if source.kind == "arxiv":
        categories = source.endpoint.split()
        per_category = -(-limit // len(categories))
        candidates = []
        for category in categories:
            query = urllib.parse.urlencode(
                {"search_query": f"cat:{category}", "sortBy": "submittedDate", "max_results": per_category}
            )
            for candidate in _feed_candidates(source, _fetch(f"http://export.arxiv.org/api/query?{query}")):
                if "/abs/" in candidate.url:
                    url = re.sub(r"v\d+$", "", candidate.url.replace("http://", "https://"))
                    candidates.append(Candidate(url=url, source=source.name, published_at=candidate.published_at))
        return candidates[:limit]
    if source.kind == "sitemap":
        urls = [
            element.text.strip()
            for element in ElementTree.fromstring(_fetch(source.endpoint)).iter()
            if _local_name(element.tag) == "loc" and element.text
        ]
        matching = sorted({url for url in urls if re.match(source.url_pattern, url)})
        return [Candidate(url=url, source=source.name) for url in rng.sample(matching, min(limit, len(matching)))]
    if source.kind == "wikipedia":
        query = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": source.endpoint,
                "cmlimit": 500,
                "format": "json",
            }
        )
        titles = sorted(
            row["title"]
            for row in _fetch_json(f"https://en.wikipedia.org/w/api.php?{query}")["query"]["categorymembers"]
            if row["ns"] == 0
        )
        return [
            Candidate(
                url=f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}", source=source.name
            )
            for title in rng.sample(titles, min(limit, len(titles)))
        ]
    query = urllib.parse.urlencode({"q": source.endpoint, "sort": "stars", "per_page": 100})
    repositories = _fetch_json(f"https://api.github.com/search/repositories?{query}")["items"]
    picked = rng.sample(repositories, min(limit, len(repositories)))
    # The raw README, since a repository's page wraps it in file listings and sign-in banners.
    return [
        Candidate(
            url=f"https://raw.githubusercontent.com/{repository['full_name']}/HEAD/README.md", source=source.name
        )
        for repository in picked
    ]


def discover(
    sources: Sequence[Source], per_source: int, *, seed: int, since: datetime | None = None
) -> list[Candidate]:
    """Candidates from every source, deduplicated by URL. With ``since``, only dated pages published after it."""
    rng = random.Random(seed)
    seen: set[str] = set()
    candidates = []
    for source in sources:
        for candidate in _discover(source, per_source, rng):
            if candidate.url in seen:
                continue
            if since is not None and (
                candidate.published_at is None or datetime.fromisoformat(candidate.published_at) <= since
            ):
                continue
            seen.add(candidate.url)
            candidates.append(candidate)
    return candidates


# --- Scraping and cleaning


def scrape_markdown(url: str) -> tuple[str, str]:
    """The page's main content as markdown and its title, from Firecrawl's scrape through ``composio execute``.

    Raises ``RuntimeError`` when the tool call fails or returns no markdown."""
    arguments = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True})
    try:
        completed = subprocess.run(
            ["composio", "execute", "FIRECRAWL_SCRAPE", "-d", arguments],
            capture_output=True,
            text=True,
            timeout=SCRAPE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"composio did not answer within {SCRAPE_TIMEOUT_S} s for {url}") from error
    if completed.returncode != 0:
        raise RuntimeError(f"composio exited {completed.returncode} for {url}: {completed.stderr.strip()[:300]}")
    payload = json.loads(completed.stdout)
    if payload.get("storedInFile"):
        # The CLI writes a large result to a file of its own and prints only the path.
        payload = json.loads(Path(payload["outputFilePath"]).read_text(encoding="utf-8"))
    page = (payload.get("data") or {}).get("data") or {}
    if not payload.get("successful") or not page.get("markdown"):
        raise RuntimeError(f"Firecrawl returned no markdown for {url}: {str(payload.get('error'))[:300]}")
    metadata = page.get("metadata") or {}
    title = metadata.get("og:title") or metadata.get("title") or ""
    return page["markdown"], title if isinstance(title, str) else title[0]


def clean_markdown(markdown: str, content_start: str = r"^# \S") -> str:
    """Prose of a scraped page. It starts at the first line matching ``content_start`` when there is one (what precedes
    it is banners and navigation) and ends at the first footer marker past ``FOOTER_MIN_WORDS``; images, link targets, HTML tags,
    citation marks, markdown escapes and duplicated lines go, and so do short lines outside code blocks that are
    neither headers, table rows nor sentences (menus, buttons, labels)."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL).replace("\\\\", "").replace("\\\n", "\n")
    text = re.sub(r"\\([\[\]*_#>`|.\-])", r"\1", text)
    text = re.sub(rf"\[\[[^\]\n]{{1,30}}\]\]{LINK_TARGET}|\[(?:\d+|[a-z]|citation needed)\]", "", text)
    text = re.sub(rf"!\[[^\]]*\]{LINK_TARGET}", "", text)
    text = re.sub(rf"\[([^\]]*)\]{LINK_TARGET}", r"\1", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]*>", "", text)
    lines = text.splitlines()
    first_header = next((index for index, line in enumerate(lines) if re.match(content_start, line)), 0)
    kept: list[str] = []
    seen: set[str] = set()
    in_code = False
    words_so_far = 0
    for raw_line in lines[first_header:]:
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            kept.append(line)
            continue
        if not in_code:
            is_short = len(stripped.split()) <= FOOTER_MARKER_WORDS
            if words_so_far >= FOOTER_MIN_WORDS and is_short and FOOTER_MARKER.match(stripped):
                break
            if _is_chrome(stripped):
                continue
            if stripped and stripped in seen and len(stripped.split()) > 2:
                continue
        seen.add(stripped)
        kept.append(line)
        words_so_far += len(stripped.split())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _is_chrome(line: str) -> bool:
    """A page-chrome line: a bare URL, a ``Permalink:`` label, a short list item or a short unpunctuated label."""
    if re.fullmatch(r"https?://\S+", line) or line.startswith("Permalink:"):
        return True
    if re.match(r"^[-*+]\s", line):
        return len(line.split()) <= 4
    if not line or line.startswith(("#", "|", ">")):
        return False
    return len(line.split()) <= 3 and not re.search(r"[.!?:;)\]]$", line)


def trim_to_budget(text: str, word_budget: int) -> str:
    """Whole paragraphs from the start while they fit ``word_budget`` words."""
    kept, total = [], 0
    for block in re.split(r"\n\s*\n", text):
        count = len(block.split())
        if total + count > word_budget and kept:
            break
        kept.append(block)
        total += count
    return "\n\n".join(kept)


def build_document(page: Page, *, word_budget: int) -> Document:
    source = SOURCES_BY_NAME[page.source]
    text = trim_to_budget(clean_markdown(page.markdown, source.content_start), word_budget)
    return Document(
        document_id=document_id_for(page.url),
        url=page.url,
        source=source.name,
        genre=source.genre,
        license=source.license,
        title=page.title.strip(),
        published_at=page.published_at,
        fetched_at=page.fetched_at,
        word_count=len(text.split()),
        text=text,
    )


def shingles(text: str, size: int = 8) -> set[int]:
    tokens = re.findall(r"\w+", text.lower())
    return {hash(tuple(tokens[index : index + size])) for index in range(max(len(tokens) - size + 1, 0))}


def near_duplicates(documents: Iterable[Document], threshold: float = 0.5) -> set[str]:
    """Ids of documents whose 8-gram shingles overlap an earlier kept document's by more than ``threshold`` (Jaccard)."""
    kept: list[set[int]] = []
    duplicates = set()
    for document in documents:
        current = shingles(document.text)
        if any(current and len(current & other) / len(current | other) > threshold for other in kept):
            duplicates.add(document.document_id)
            continue
        kept.append(current)
    return duplicates
