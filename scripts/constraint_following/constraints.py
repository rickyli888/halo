"""Verifiable constraints on a response about a document: each kind samples its parameters, renders its instruction,
checks a response strictly, and declares the slots it claims and the slots it cannot share, so a task combines only
compatible kinds. Loose checking retries IFEval's response variants (markdown emphasis stripped, first or last line
dropped)."""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from typing import ClassVar

WORD = re.compile(r"[^\W_]+(?:['’.\-][^\W_]+)*")
HEADER_LINE = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
BULLET_LINE = re.compile(r"^\s*[-*+]\s+\S")
NUMBERED_LINE = re.compile(r"^\s*(\d+)[.)]\s+\S")
LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")
ABBREVIATIONS = frozenset(
    {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "st", "u.s", "u.k", "no", "fig"}
)
# Title-case and all-caps forms, except all-caps "US", which names the country.
FIRST_PERSON = re.compile(
    r"\b(?:I|[Mm]e|ME|[Mm]y|MY|[Mm]ine|MINE|[Mm]yself|MYSELF|[Ww]e|WE|[Uu]s|[Oo]ur|OUR|[Oo]urs|OURS|[Oo]urselves|"
    r"OURSELVES)\b"
)
QUOTED_SPAN = re.compile(r"\"([^\"\n]+)\"|“([^”\n]+)”")
BOLD_SPAN = re.compile(r"\*\*[^*\n]+?\*\*")
TITLE_SPAN = re.compile(r"<<[^<>\n]+>>")
CODE_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
# A sentence past this many words is not a reasonable target, which bounds how few sentences can carry a length.
LONGEST_SENTENCE_WORDS = 60
MIN_QUOTE_WORDS = 5
STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before being below between
    both but by can could did do does doing down during each few for from further had has have having he her here hers
    herself him himself his how however i if in into is it its itself just more most much must my no nor not now of
    off on once only or other our ours out over own same she should so some such than that the their theirs them then
    there these they this those through to too under until up upon very was we were what when where which while who
    whom why will with within without would you your yours new one two three first last many may might said says like
    get got make made use used using well even still back way year years time times people including include includes
    included according across along among another around based become becomes could every given however inside less
    least likely often onto per rather since though thus toward towards whether whose yet""".split()
)
FUNCTION_WORDS = {
    "english": frozenset("the and of to is in that it for with as was on are this be by from have not".split()),
    "spanish": frozenset("el la los las de que y en un una es por para con del se no su al lo como más".split()),
    "french": frozenset("le la les de des et en un une est que pour dans du qui pas sur au ce il ne".split()),
    "german": frozenset("der die das und ist nicht ein eine zu den mit von im auf für sich dem des auch".split()),
    "portuguese": frozenset("o a os as de que e em um uma é para com do da não por se ao dos".split()),
    "italian": frozenset("il lo la gli le di che e è un una per con del della non in sono al".split()),
}
TARGET_LANGUAGES = ("spanish", "french", "german")
SECTION_NAMES = (
    "Overview",
    "Key Points",
    "Background",
    "Details",
    "Implications",
    "Open Questions",
    "Next Steps",
    "Takeaways",
    "Context",
    "Evidence",
)
JSON_KEYS = (
    "summary",
    "key_points",
    "audience",
    "main_claim",
    "evidence",
    "open_questions",
    "recommendation",
    "topic",
)
START_PHRASES = ("In short", "Here is what matters", "Bottom line", "The key facts are these", "To put it simply")
END_PHRASES = ("That is the whole picture.", "End of brief.", "Questions are welcome.", "Thanks for reading.")


# --- Text measures shared by the checkers


def words(text: str) -> list[str]:
    return WORD.findall(text)


def split_sentences(text: str) -> list[str]:
    """Sentences of the prose lines: each line ends one, markdown headers and table rows are not prose, a list marker is
    dropped, and a period after a known abbreviation ends nothing."""
    sentences = []
    for line in text.splitlines():
        if not line.strip() or HEADER_LINE.match(line) or TABLE_LINE.match(line):
            continue
        body = LIST_MARKER.sub("", line)
        start = 0
        for end in SENTENCE_END.finditer(body):
            preceding = body[start : end.start()].split()
            if preceding and preceding[-1].lower().rstrip(".") in ABBREVIATIONS and end.group().startswith("."):
                continue
            sentences.append(body[start : end.end()])
            start = end.end()
        sentences.append(body[start:])
    return [sentence.strip() for sentence in sentences if WORD.search(sentence)]


def paragraphs(text: str) -> list[str]:
    return [block for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]


def normalized(text: str) -> str:
    return " ".join(words(text.lower().replace("’", "'")))


def contains_term(text: str, term: str) -> bool:
    return count_term(text, term) > 0


def count_term(text: str, term: str) -> int:
    return len(re.findall(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", text, flags=re.IGNORECASE))


def detect_language(text: str) -> str | None:
    """The language whose function words the text uses most, or ``None`` on a tie or no hit."""
    tokens = Counter(token.lower() for token in words(text))
    scores = {language: sum(tokens[word] for word in vocabulary) for language, vocabulary in FUNCTION_WORDS.items()}
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if ranked[0][1] == 0 or ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def loose_variants(response: str) -> list[str]:
    """IFEval's loose variants: the response with markdown ``*`` removed, its first line, its last line or both
    dropped, and each of those again without ``*``."""
    lines = response.split("\n")
    trimmed = [response, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    variants = trimmed + [variant.replace("*", "") for variant in trimmed]
    return [variant for variant in variants if variant.strip()]


@dataclass(frozen=True)
class DocumentTerms:
    """The document a constraint may draw on: its text and its content words, most frequent first."""

    text: str
    salient: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> DocumentTerms:
        counts = Counter(
            token.lower()
            for token in words(text)
            if token.isalpha() and len(token) >= 5 and token.lower() not in STOPWORDS
        )
        ranked = sorted((term for term, count in counts.items() if count >= 2), key=lambda term: (-counts[term], term))
        return cls(text=text, salient=tuple(ranked))


@dataclass(frozen=True)
class Bounds:
    """What a constraint implies about the response's size: word and sentence ranges and the longest sentence."""

    min_words: int = 0
    max_words: float = math.inf
    min_sentences: int = 0
    max_sentences: float = math.inf
    max_sentence_words: int = LONGEST_SENTENCE_WORDS

    def merged(self, other: Bounds) -> Bounds:
        return Bounds(
            min_words=max(self.min_words, other.min_words),
            max_words=min(self.max_words, other.max_words),
            min_sentences=max(self.min_sentences, other.min_sentences),
            max_sentences=min(self.max_sentences, other.max_sentences),
            max_sentence_words=min(self.max_sentence_words, other.max_sentence_words),
        )

    def is_feasible(self) -> bool:
        return (
            self.min_words <= self.max_words
            and self.min_sentences <= self.max_sentences
            and self.min_words <= self.max_sentence_words * self.max_sentences
            and 3 * self.min_sentences <= self.max_words
        )


# --- The constraint kinds


@dataclass(frozen=True)
class Constraint:
    """One verifiable rule. ``claims`` are the response slots it takes (two kinds claiming one slot conflict);
    ``excludes`` are slots it cannot share with another kind's claim."""

    kind: ClassVar[str]
    claims: ClassVar[frozenset[str]] = frozenset()
    excludes: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        """A random instance, or ``None`` when the document cannot support this kind."""
        raise NotImplementedError

    def instruction(self) -> str:
        raise NotImplementedError

    def is_satisfied(self, response: str, document: str) -> bool:
        raise NotImplementedError

    def bounds(self) -> Bounds:
        return Bounds()

    def required_terms(self) -> frozenset[str]:
        return frozenset()

    def forbidden_terms(self) -> frozenset[str]:
        return frozenset()

    def conflicts_with(self, other: Constraint) -> bool:
        return bool(
            self.claims & other.claims
            or self.excludes & other.claims
            or other.excludes & self.claims
            or self.forbidden_terms() & other.required_terms()
            or other.forbidden_terms() & self.required_terms()
        )

    def is_satisfied_loosely(self, response: str, document: str) -> bool:
        return any(self.is_satisfied(variant, document) for variant in loose_variants(response))

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, **asdict(self)}


@dataclass(frozen=True)
class WordCount(Constraint):
    kind: ClassVar[str] = "word_count"
    claims: ClassVar[frozenset[str]] = frozenset({"words"})

    minimum: int
    maximum: int | None

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        mode = rng.choice(("at_most", "at_least", "between"))
        if mode == "at_most":
            return cls(minimum=0, maximum=rng.choice((60, 80, 100, 120, 150, 200, 250)))
        if mode == "at_least":
            return cls(minimum=rng.choice((80, 120, 150, 200, 300)), maximum=None)
        low = rng.choice((80, 100, 150, 200))
        return cls(minimum=low, maximum=low + rng.choice((50, 100)))

    def instruction(self) -> str:
        if self.maximum is None:
            return f"Write at least {self.minimum} words."
        if self.minimum == 0:
            return f"Write at most {self.maximum} words."
        return f"Write between {self.minimum} and {self.maximum} words."

    def is_satisfied(self, response: str, document: str) -> bool:
        count = len(words(response))
        return count >= self.minimum and (self.maximum is None or count <= self.maximum)

    def bounds(self) -> Bounds:
        return Bounds(min_words=self.minimum, max_words=math.inf if self.maximum is None else self.maximum)


@dataclass(frozen=True)
class SentenceCount(Constraint):
    kind: ClassVar[str] = "sentence_count"
    claims: ClassVar[frozenset[str]] = frozenset({"sentences"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    minimum: int
    maximum: int | None

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        if rng.random() < 0.5:
            return cls(minimum=0, maximum=rng.randint(3, 12))
        return cls(minimum=rng.randint(3, 8), maximum=None)

    def instruction(self) -> str:
        if self.maximum is None:
            return f"Use at least {self.minimum} sentences."
        return f"Use at most {self.maximum} sentences."

    def is_satisfied(self, response: str, document: str) -> bool:
        count = len(split_sentences(response))
        return count >= self.minimum and (self.maximum is None or count <= self.maximum)

    def bounds(self) -> Bounds:
        return Bounds(min_sentences=self.minimum, max_sentences=math.inf if self.maximum is None else self.maximum)


@dataclass(frozen=True)
class MaxSentenceLength(Constraint):
    kind: ClassVar[str] = "max_sentence_length"
    claims: ClassVar[frozenset[str]] = frozenset({"sentence_length"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    limit: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(limit=rng.choice((15, 20, 25)))

    def instruction(self) -> str:
        return f"Keep every sentence to {self.limit} words or fewer."

    def is_satisfied(self, response: str, document: str) -> bool:
        return all(len(words(sentence)) <= self.limit for sentence in split_sentences(response))

    def bounds(self) -> Bounds:
        return Bounds(max_sentence_words=self.limit)


@dataclass(frozen=True)
class ParagraphCount(Constraint):
    kind: ClassVar[str] = "paragraph_count"
    claims: ClassVar[frozenset[str]] = frozenset({"format"})
    excludes: ClassVar[frozenset[str]] = frozenset({"sections", "table", "title", "postscript"})

    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(count=rng.randint(2, 5))

    def instruction(self) -> str:
        return f"Write exactly {self.count} paragraphs, separated from each other by one blank line."

    def is_satisfied(self, response: str, document: str) -> bool:
        return len(paragraphs(response)) == self.count

    def bounds(self) -> Bounds:
        return Bounds(min_words=15 * self.count, min_sentences=self.count)


@dataclass(frozen=True)
class BulletList(Constraint):
    kind: ClassVar[str] = "bullet_list"
    claims: ClassVar[frozenset[str]] = frozenset({"format"})

    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(count=rng.randint(3, 8))

    def instruction(self) -> str:
        return f"Format the content as exactly {self.count} bullet points, each line starting with '- '."

    def is_satisfied(self, response: str, document: str) -> bool:
        lines = response.splitlines()
        bullets = sum(1 for line in lines if BULLET_LINE.match(line) and not line.lstrip().startswith("**"))
        return bullets == self.count and not any(NUMBERED_LINE.match(line) for line in lines)

    def bounds(self) -> Bounds:
        return Bounds(min_words=4 * self.count, min_sentences=self.count)


@dataclass(frozen=True)
class NumberedList(Constraint):
    kind: ClassVar[str] = "numbered_list"
    claims: ClassVar[frozenset[str]] = frozenset({"format", "digits_used"})

    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(count=rng.randint(3, 8))

    def instruction(self) -> str:
        return f"Format the content as a numbered list of exactly {self.count} items (1., 2., ...)."

    def is_satisfied(self, response: str, document: str) -> bool:
        numbers = [int(match.group(1)) for line in response.splitlines() if (match := NUMBERED_LINE.match(line))]
        return numbers == list(range(1, self.count + 1))

    def bounds(self) -> Bounds:
        return Bounds(min_words=4 * self.count, min_sentences=self.count)


@dataclass(frozen=True)
class NamedSections(Constraint):
    kind: ClassVar[str] = "named_sections"
    claims: ClassVar[frozenset[str]] = frozenset({"sections"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    names: tuple[str, ...]

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(names=tuple(rng.sample(SECTION_NAMES, rng.randint(2, 4))))

    def instruction(self) -> str:
        headers = ", ".join(f"'## {name}'" for name in self.names)
        return f"Organize the response under exactly these markdown headers, in this order: {headers}."

    def is_satisfied(self, response: str, document: str) -> bool:
        found = [
            match.group(1).strip("*_: ").lower()
            for line in response.splitlines()
            if (match := HEADER_LINE.match(line))
        ]
        return found == [name.lower() for name in self.names]

    def bounds(self) -> Bounds:
        return Bounds(min_words=12 * len(self.names), min_sentences=len(self.names))


@dataclass(frozen=True)
class Title(Constraint):
    kind: ClassVar[str] = "title"
    claims: ClassVar[frozenset[str]] = frozenset({"title"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Give the response a title wrapped in double angular brackets, such as <<A Clear Title>>."

    def is_satisfied(self, response: str, document: str) -> bool:
        return TITLE_SPAN.search(response) is not None


@dataclass(frozen=True)
class BoldHighlights(Constraint):
    kind: ClassVar[str] = "bold_highlights"
    claims: ClassVar[frozenset[str]] = frozenset({"bold"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(count=rng.randint(2, 5))

    def instruction(self) -> str:
        return f"Highlight at least {self.count} key phrases in bold with markdown, like **this phrase**."

    def is_satisfied(self, response: str, document: str) -> bool:
        return len(BOLD_SPAN.findall(response)) >= self.count

    def bounds(self) -> Bounds:
        return Bounds(min_words=3 * self.count)


@dataclass(frozen=True)
class IncludeKeywords(Constraint):
    kind: ClassVar[str] = "include_keywords"
    claims: ClassVar[frozenset[str]] = frozenset({"include"})

    terms: tuple[str, ...]

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        pool = document.salient[5:40]
        if len(pool) < 3:
            return None
        return cls(terms=tuple(rng.sample(pool, rng.randint(2, 3))))

    def instruction(self) -> str:
        listed = ", ".join(f"'{term}'" for term in self.terms)
        return f"Include each of these words at least once: {listed}."

    def is_satisfied(self, response: str, document: str) -> bool:
        return all(contains_term(response, term) for term in self.terms)

    def required_terms(self) -> frozenset[str]:
        return frozenset(self.terms)

    def bounds(self) -> Bounds:
        return Bounds(min_words=3 * len(self.terms))


@dataclass(frozen=True)
class KeywordFrequency(Constraint):
    kind: ClassVar[str] = "keyword_frequency"
    claims: ClassVar[frozenset[str]] = frozenset({"frequency"})

    term: str
    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        if len(document.salient) < 10:
            return None
        return cls(term=rng.choice(document.salient[:10]), count=rng.randint(2, 4))

    def instruction(self) -> str:
        return f"Use the word '{self.term}' at least {self.count} times."

    def is_satisfied(self, response: str, document: str) -> bool:
        return count_term(response, self.term) >= self.count

    def required_terms(self) -> frozenset[str]:
        return frozenset({self.term})

    def bounds(self) -> Bounds:
        return Bounds(min_words=3 * self.count)


@dataclass(frozen=True)
class ExcludeKeywords(Constraint):
    kind: ClassVar[str] = "exclude_keywords"
    claims: ClassVar[frozenset[str]] = frozenset({"exclude"})

    terms: tuple[str, ...]

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        if len(document.salient) < 5:
            return None
        return cls(terms=tuple(rng.sample(document.salient[:5], rng.randint(1, 2))))

    def instruction(self) -> str:
        listed = ", ".join(f"'{term}'" for term in self.terms)
        return f"Do not use these words anywhere in the response: {listed}."

    def is_satisfied(self, response: str, document: str) -> bool:
        return not any(contains_term(response, term) for term in self.terms)

    def forbidden_terms(self) -> frozenset[str]:
        return frozenset(self.terms)


@dataclass(frozen=True)
class KeywordOrder(Constraint):
    kind: ClassVar[str] = "keyword_order"
    claims: ClassVar[frozenset[str]] = frozenset({"order"})

    first: str
    second: str

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        if len(document.salient) < 12:
            return None
        first, second = rng.sample(document.salient[:12], 2)
        return cls(first=first, second=second)

    def instruction(self) -> str:
        return f"Mention '{self.first}' before the first time you mention '{self.second}'; mention both."

    def is_satisfied(self, response: str, document: str) -> bool:
        positions = [
            re.search(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", response, flags=re.IGNORECASE)
            for term in (self.first, self.second)
        ]
        return positions[0] is not None and positions[1] is not None and positions[0].start() < positions[1].start()

    def required_terms(self) -> frozenset[str]:
        return frozenset({self.first, self.second})


@dataclass(frozen=True)
class Lowercase(Constraint):
    kind: ClassVar[str] = "lowercase"
    claims: ClassVar[frozenset[str]] = frozenset({"case"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Write the entire response in lowercase letters; no capital letters at all."

    def is_satisfied(self, response: str, document: str) -> bool:
        return response == response.lower() and any(character.isalpha() for character in response)


@dataclass(frozen=True)
class Uppercase(Constraint):
    kind: ClassVar[str] = "uppercase"
    claims: ClassVar[frozenset[str]] = frozenset({"case"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Write the entire response in capital letters."

    def is_satisfied(self, response: str, document: str) -> bool:
        return response == response.upper() and any(character.isalpha() for character in response)


@dataclass(frozen=True)
class StartPhrase(Constraint):
    kind: ClassVar[str] = "start_phrase"
    claims: ClassVar[frozenset[str]] = frozenset({"start"})
    excludes: ClassVar[frozenset[str]] = frozenset({"case", "language", "title"})

    phrase: str

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(phrase=rng.choice(START_PHRASES))

    def instruction(self) -> str:
        return f"Begin the response with the exact words '{self.phrase}'."

    def is_satisfied(self, response: str, document: str) -> bool:
        return response.strip().startswith(self.phrase)


@dataclass(frozen=True)
class EndPhrase(Constraint):
    kind: ClassVar[str] = "end_phrase"
    claims: ClassVar[frozenset[str]] = frozenset({"end"})
    excludes: ClassVar[frozenset[str]] = frozenset({"case", "language"})

    phrase: str

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(phrase=rng.choice(END_PHRASES))

    def instruction(self) -> str:
        return f"End the response with the exact words '{self.phrase}' with nothing after them."

    def is_satisfied(self, response: str, document: str) -> bool:
        return response.strip().endswith(self.phrase)


@dataclass(frozen=True)
class Postscript(Constraint):
    kind: ClassVar[str] = "postscript"
    claims: ClassVar[frozenset[str]] = frozenset({"postscript", "end"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json", "case"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Finish with a postscript on its own line, starting with 'P.S.'."

    def is_satisfied(self, response: str, document: str) -> bool:
        return re.search(r"(?:^|\n)\s*P\.S\.", response) is not None


@dataclass(frozen=True)
class WrapInQuotes(Constraint):
    kind: ClassVar[str] = "wrap_in_quotes"
    claims: ClassVar[frozenset[str]] = frozenset({"wrap", "start", "end"})
    excludes: ClassVar[frozenset[str]] = frozenset({"json", "quote"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return 'Wrap the entire response in one pair of double quotation marks (").'

    def is_satisfied(self, response: str, document: str) -> bool:
        stripped = response.strip()
        return len(stripped) > 1 and stripped.startswith('"') and stripped.endswith('"')


@dataclass(frozen=True)
class JsonObject(Constraint):
    kind: ClassVar[str] = "json_object"
    claims: ClassVar[frozenset[str]] = frozenset({"format", "json"})
    excludes: ClassVar[frozenset[str]] = frozenset({"start", "end", "wrap", "commas", "table", "quote"})

    keys: tuple[str, ...]

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(keys=tuple(rng.sample(JSON_KEYS, rng.randint(2, 4))))

    def instruction(self) -> str:
        listed = ", ".join(f'"{key}"' for key in self.keys)
        return f"Reply with one valid JSON object and nothing else, with exactly these keys: {listed}."

    def is_satisfied(self, response: str, document: str) -> bool:
        try:
            parsed = json.loads(CODE_FENCE.sub("", response.strip()))
        except json.JSONDecodeError:
            return False
        return isinstance(parsed, dict) and set(parsed) == set(self.keys)

    def bounds(self) -> Bounds:
        return Bounds(min_words=3 * len(self.keys))


@dataclass(frozen=True)
class MarkdownTable(Constraint):
    kind: ClassVar[str] = "markdown_table"
    claims: ClassVar[frozenset[str]] = frozenset({"table"})

    columns: int
    rows: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(columns=rng.randint(2, 4), rows=rng.randint(2, 5))

    def instruction(self) -> str:
        return f"Include one markdown table with exactly {self.columns} columns and {self.rows} rows below its header row."

    def is_satisfied(self, response: str, document: str) -> bool:
        return any(
            len(header) == self.columns and len(body) == self.rows and all(len(row) == self.columns for row in body)
            for header, body in _markdown_tables(response)
        )

    def bounds(self) -> Bounds:
        return Bounds(min_words=self.columns * (self.rows + 1))


def _markdown_tables(text: str) -> Iterable[tuple[list[str], list[list[str]]]]:
    """Each table as its header cells and body rows: a header line, a separator line, then the table lines after it."""
    lines = text.splitlines()
    for index in range(len(lines) - 1):
        if not (TABLE_LINE.match(lines[index]) and TABLE_SEPARATOR.match(lines[index + 1])):
            continue
        if index > 0 and TABLE_LINE.match(lines[index - 1]):
            continue
        body = []
        for line in lines[index + 2 :]:
            if not TABLE_LINE.match(line):
                break
            body.append(_table_cells(line))
        yield _table_cells(lines[index]), body


def _table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


@dataclass(frozen=True)
class QuoteFromDocument(Constraint):
    kind: ClassVar[str] = "quote_from_document"
    claims: ClassVar[frozenset[str]] = frozenset({"quote"})
    excludes: ClassVar[frozenset[str]] = frozenset({"commas", "language"})

    count: int

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(count=rng.randint(1, 3))

    def instruction(self) -> str:
        noun = "passage" if self.count == 1 else "passages"
        return (
            f"Quote at least {self.count} {noun} of {MIN_QUOTE_WORDS} or more words copied word for word from the "
            "document, each inside double quotation marks."
        )

    def is_satisfied(self, response: str, document: str) -> bool:
        source = normalized(document)
        quotes = [first or second for first, second in QUOTED_SPAN.findall(response)]
        verbatim = [quote for quote in quotes if len(words(quote)) >= MIN_QUOTE_WORDS and normalized(quote) in source]
        return len(verbatim) >= self.count

    def bounds(self) -> Bounds:
        return Bounds(min_words=(MIN_QUOTE_WORDS + 2) * self.count, min_sentences=self.count)


@dataclass(frozen=True)
class NoCommas(Constraint):
    kind: ClassVar[str] = "no_commas"
    claims: ClassVar[frozenset[str]] = frozenset({"commas"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Do not use any commas."

    def is_satisfied(self, response: str, document: str) -> bool:
        return "," not in response and "，" not in response


@dataclass(frozen=True)
class NoDigits(Constraint):
    kind: ClassVar[str] = "no_digits"
    claims: ClassVar[frozenset[str]] = frozenset({"digits"})
    excludes: ClassVar[frozenset[str]] = frozenset({"digits_used"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Do not use any digits; write every number out in words."

    def is_satisfied(self, response: str, document: str) -> bool:
        return re.search(r"\d", response) is None


@dataclass(frozen=True)
class ResponseLanguage(Constraint):
    kind: ClassVar[str] = "response_language"
    claims: ClassVar[frozenset[str]] = frozenset({"language"})
    excludes: ClassVar[frozenset[str]] = frozenset({"include", "frequency", "order", "exclude", "sections"})

    language: str

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls(language=rng.choice(TARGET_LANGUAGES))

    def instruction(self) -> str:
        return f"Write the response in {self.language.capitalize()}, even though the document is in English."

    def is_satisfied(self, response: str, document: str) -> bool:
        return detect_language(response) == self.language


@dataclass(frozen=True)
class NoFirstPerson(Constraint):
    kind: ClassVar[str] = "no_first_person"
    claims: ClassVar[frozenset[str]] = frozenset({"person"})

    @classmethod
    def sample(cls, rng: random.Random, document: DocumentTerms) -> Constraint | None:
        return cls()

    def instruction(self) -> str:
        return "Do not use first-person words (I, me, my, we, us, our)."

    def is_satisfied(self, response: str, document: str) -> bool:
        return FIRST_PERSON.search(response) is None


CONSTRAINT_TYPES: dict[str, type[Constraint]] = {kind.kind: kind for kind in Constraint.__subclasses__()}


def constraint_from_dict(record: dict[str, object]) -> Constraint:
    """Rebuild a constraint from ``to_dict``: list fields come back as tuples."""
    kind = CONSTRAINT_TYPES[record["kind"]]
    values = {
        field.name: tuple(record[field.name]) if isinstance(record[field.name], list) else record[field.name]
        for field in fields(kind)
    }
    return kind(**values)


def are_compatible(constraints: Sequence[Constraint]) -> bool:
    """No two constraints conflict and their size bounds leave some response that meets all of them."""
    for index, constraint in enumerate(constraints):
        if any(constraint.conflicts_with(other) for other in constraints[index + 1 :]):
            return False
    bounds = Bounds()
    for constraint in constraints:
        bounds = bounds.merged(constraint.bounds())
    return bounds.is_feasible()


def sample_constraints(rng: random.Random, document: DocumentTerms, count: int) -> list[Constraint]:
    """Up to ``count`` compatible constraints of distinct kinds, drawn in a random kind order."""
    chosen: list[Constraint] = []
    for kind in rng.sample(list(CONSTRAINT_TYPES.values()), len(CONSTRAINT_TYPES)):
        if len(chosen) == count:
            break
        candidate = kind.sample(rng, document)
        if candidate is not None and are_compatible([*chosen, candidate]):
            chosen.append(candidate)
    return chosen
