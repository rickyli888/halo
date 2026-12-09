"""Tasks: a document, a task verb and 4-8 compatible constraints rendered as one user prompt, built deterministically
from a seed. A document's split (train or held-out eval) follows from its id alone, so no eval document ever reaches
training; documents published after training form the ``fresh`` split."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

from scripts.constraint_following.constraints import (
    Constraint,
    DocumentTerms,
    constraint_from_dict,
    sample_constraints,
)

EVAL_FRACTION = 0.15
MIN_CONSTRAINTS = 4
MAX_CONSTRAINTS = 8
SAMPLING_ATTEMPTS = 20
SPLITS = ("train", "eval", "fresh")
GENRE_NOUNS = {
    "news": "news article",
    "government": "government page",
    "technical_docs": "documentation page",
    "paper_abstract": "paper abstract page",
    "product_page": "project page",
    "encyclopedia": "encyclopedia article",
    "blog": "blog post",
}
AUDIENCES = (
    "a curious high-school student",
    "a busy executive with two minutes to spare",
    "a new team member with no background on the topic",
    "a journalist who is not a specialist",
    "a skeptical expert reviewer",
)
RECIPIENTS = (
    "a colleague who has not read it",
    "a manager deciding whether it needs attention",
    "a customer who asked about this topic",
    "a friend who is interested in the subject",
)
VERBS = {
    "summarize": "Summarize this {noun}.",
    "explain": "Explain this {noun} to {audience}.",
    "extract": "Extract the most important facts, figures and claims from this {noun}.",
    "email": "Write an email to {recipient} about this {noun}.",
    "faq": "Write a short FAQ that answers the questions a reader would have about this {noun}.",
    "brief": "Write a briefing on this {noun}: what it says, why it matters and what it leaves unclear.",
}
GROUNDING = "Use only information from the document and do not add facts it does not contain."
LAYOUTS = ("document_first", "task_first", "page_source")


@dataclass(frozen=True, kw_only=True)
class Task:
    """One prompt and the constraints its answer is checked against; ``document`` is the page text the prompt holds,
    kept so the quote check and a faithfulness judge read exactly what the model read."""

    task_id: str
    split: str
    seed: int
    document_id: str
    url: str
    source: str
    genre: str
    verb: str
    layout: str
    constraints: tuple[Constraint, ...]
    document: str
    prompt: str

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "seed": self.seed,
            "document_id": self.document_id,
            "url": self.url,
            "source": self.source,
            "genre": self.genre,
            "verb": self.verb,
            "layout": self.layout,
            "constraints": [constraint.to_dict() for constraint in self.constraints],
            "document": self.document,
            "messages": self.messages(),
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, object]) -> Task:
        return cls(
            task_id=record["task_id"],
            split=record["split"],
            seed=record["seed"],
            document_id=record["document_id"],
            url=record["url"],
            source=record["source"],
            genre=record["genre"],
            verb=record["verb"],
            layout=record["layout"],
            constraints=tuple(constraint_from_dict(item) for item in record["constraints"]),
            document=record["document"],
            prompt=record["messages"][0]["content"],
        )


def split_of(document_id: str) -> str:
    """``eval`` for a fixed ``EVAL_FRACTION`` of document ids, ``train`` for the rest."""
    bucket = int(hashlib.sha256(f"split:{document_id}".encode()).hexdigest(), 16) % 1000
    return "eval" if bucket < EVAL_FRACTION * 1000 else "train"


def render_prompt(
    *, layout: str, instruction: str, constraints: Sequence[Constraint], title: str, url: str, text: str
) -> str:
    rules = "\n".join(f"{number}. {constraint.instruction()}" for number, constraint in enumerate(constraints, 1))
    if layout == "document_first":
        return (
            f"<document title={title!r}>\n{text}\n</document>\n\n{instruction} {GROUNDING}\n\n"
            f"Follow every one of these rules:\n{rules}"
        )
    if layout == "task_first":
        return f'{instruction} {GROUNDING}\n\nRules:\n{rules}\n\nDocument ({title}):\n"""\n{text}\n"""'
    return (
        f"Here is a page from {urlparse(url).netloc}:\n\n---\n{text}\n---\n\n{instruction} {GROUNDING} "
        f"Your answer must meet all of these requirements:\n{rules}"
    )


def build_task(
    document: Mapping[str, object],
    *,
    split: str,
    index: int,
    seed: int,
    min_constraints: int = MIN_CONSTRAINTS,
    max_constraints: int = MAX_CONSTRAINTS,
) -> Task:
    """The ``index``-th task on ``document``: the same arguments always give the same task.

    Raises ``ValueError`` when no draw reaches ``min_constraints`` compatible constraints."""
    task_seed = int(hashlib.sha256(f"{seed}:{split}:{document['document_id']}:{index}".encode()).hexdigest(), 16) % (
        2**31
    )
    rng = random.Random(task_seed)
    terms = DocumentTerms.from_text(document["text"])
    target = rng.randint(min_constraints, max_constraints)
    for _ in range(SAMPLING_ATTEMPTS):
        constraints = sample_constraints(rng, terms, target)
        if len(constraints) >= min_constraints:
            break
    else:
        raise ValueError(f"no {min_constraints} compatible constraints for document {document['document_id']}")
    verb = rng.choice(sorted(VERBS))
    instruction = VERBS[verb].format(
        noun=GENRE_NOUNS[document["genre"]], audience=rng.choice(AUDIENCES), recipient=rng.choice(RECIPIENTS)
    )
    layout = rng.choice(LAYOUTS)
    return Task(
        task_id=f"{split}-{document['document_id']}-{index}",
        split=split,
        seed=task_seed,
        document_id=document["document_id"],
        url=document["url"],
        source=document["source"],
        genre=document["genre"],
        verb=verb,
        layout=layout,
        constraints=tuple(constraints),
        document=document["text"],
        prompt=render_prompt(
            layout=layout,
            instruction=instruction,
            constraints=constraints,
            title=document["title"],
            url=document["url"],
            text=document["text"],
        ),
    )


def build_tasks(documents: Sequence[Mapping[str, object]], *, split: str, per_document: int, seed: int) -> list[Task]:
    """``per_document`` tasks on each document of ``split``; a ``fresh`` split takes every document it is given."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r} is not one of {SPLITS}")
    chosen = [document for document in documents if split == "fresh" or split_of(document["document_id"]) == split]
    return [
        build_task(document, split=split, index=index, seed=seed)
        for document in sorted(chosen, key=lambda document: document["document_id"])
        for index in range(per_document)
    ]


def assistant_turn(answer: str, reasoning: str | None = None) -> dict[str, str]:
    """An assistant turn holding ``answer``, and ``reasoning`` when given under ``reasoning_content``, the key Inkling
    2's chat template renders as a thinking message before the answer."""
    turn = {"role": "assistant", "content": answer}
    return turn | {"reasoning_content": reasoning} if reasoning else turn


def sft_row(
    task: Task, answer: str, *, teacher: str, reasoning_effort: str = "none", reasoning: str | None = None
) -> dict[str, object]:
    """A Halo SFT row (``conversation_field: prompt``): the task's prompt and the accepted answer, rendered at
    ``reasoning_effort`` (``reasoning_effort_field: reasoning_effort``), which should be the level the answer was
    sampled and will be evaluated at."""
    return {
        "prompt": [*task.messages(), assistant_turn(answer, reasoning)],
        "reasoning_effort": reasoning_effort,
        "task_id": task.task_id,
        "teacher": teacher,
    }
