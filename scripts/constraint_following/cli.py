"""Constraint-following data and eval pipeline: ``discover`` candidate pages, ``collect`` (scrape) and ``prepare``
them as documents, ``build`` the tasks of a split, ``generate`` answers from an OpenAI-compatible server, turn
accepted answers into ``sft`` rows, sampled answers into offline ``grpo`` groups, and ``score`` answers against their
tasks.

    python scripts/constraint_following/cli.py score --tasks eval.jsonl --outputs answers.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/cli.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following import constraints, documents, evaluation  # noqa: E402
from scripts.constraint_following.tasks import Task, build_tasks, sft_row  # noqa: E402

GENERATION_TIMEOUT_S = 900
SCRAPE_ATTEMPTS = 3


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _discover(args: argparse.Namespace) -> None:
    sources = [documents.SOURCES_BY_NAME[name] for name in args.sources] if args.sources else documents.SOURCES
    since = datetime.fromisoformat(args.since).astimezone(UTC) if args.since else None
    candidates = documents.discover(sources, args.per_source, seed=args.seed, since=since)
    count = write_jsonl(args.out, (candidate.__dict__ for candidate in candidates))
    print(f"wrote {count} candidates to {args.out}")


def _collect(args: argparse.Namespace) -> None:
    """Scrape every candidate not already in ``--out`` or its ``.rejected.jsonl`` (so a rerun resumes), one raw page
    per line; a page that fails ``SCRAPE_ATTEMPTS`` times is rejected with the last error."""
    candidates = [documents.Candidate(**row) for row in read_jsonl(args.candidates)]
    rejected_path = args.out.with_suffix(".rejected.jsonl")
    done = {row["url"] for path in (args.out, rejected_path) if path.exists() for row in read_jsonl(path)}
    pending = [candidate for candidate in candidates if candidate.url not in done]
    print(f"{len(pending)} of {len(candidates)} candidates to scrape")

    def scrape(candidate: documents.Candidate) -> documents.Page:
        for attempt in range(SCRAPE_ATTEMPTS):
            try:
                markdown, title = documents.scrape_markdown(candidate.url)
                break
            except RuntimeError:
                if attempt == SCRAPE_ATTEMPTS - 1:
                    raise
        return documents.Page(
            url=candidate.url,
            source=candidate.source,
            published_at=candidate.published_at,
            fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
            title=title,
            markdown=markdown,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        args.out.open("a", encoding="utf-8") as kept,
        rejected_path.open("a", encoding="utf-8") as rejected,
    ):
        futures = {pool.submit(scrape, candidate): candidate for candidate in pending}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                page = future.result()
            except (RuntimeError, ValueError) as error:
                rejected.write(json.dumps({"url": candidate.url, "reason": str(error)[:300]}) + "\n")
                continue
            kept.write(json.dumps(page.__dict__, ensure_ascii=False) + "\n")
            kept.flush()
            print(f"scraped {candidate.source} {candidate.url}")


def _prepare(args: argparse.Namespace) -> None:
    """Documents from raw pages: cleaned, trimmed to ``--word_budget``, and kept only when long enough, in English
    and not a near duplicate of a document kept before it."""
    built = [
        documents.build_document(documents.Page(**row), word_budget=args.word_budget) for row in read_jsonl(args.pages)
    ]
    long_english = [
        document
        for document in built
        if document.word_count >= documents.MIN_DOCUMENT_WORDS
        and constraints.detect_language(document.text) == "english"
    ]
    duplicates = documents.near_duplicates(long_english)
    kept = [document for document in long_english if document.document_id not in duplicates]
    count = write_jsonl(args.out, (document.to_dict() for document in kept))
    print(
        f"wrote {count} documents to {args.out}: {len(built) - len(long_english)} short or not English, "
        f"{len(duplicates)} near duplicates"
    )


def _build(args: argparse.Namespace) -> None:
    """Tasks for one split. With ``--reference`` (the training documents, for a fresh split), every document whose URL
    or text overlaps a reference document is dropped first."""
    corpus = read_jsonl(args.documents)
    if args.reference:
        reference = [documents.Document(**row) for row in read_jsonl(args.reference)]
        reference_urls = {document.url for document in reference}
        candidates = [documents.Document(**row) for row in corpus if row["url"] not in reference_urls]
        overlapping = documents.near_duplicates([*reference, *candidates])
        kept = [row for row in corpus if row["url"] not in reference_urls and row["document_id"] not in overlapping]
        print(f"{len(corpus) - len(kept)} of {len(corpus)} documents overlap the reference and are dropped")
        corpus = kept
    built = build_tasks(corpus, split=args.split, per_document=args.per_document, seed=args.seed)
    count = write_jsonl(args.out, (task.to_dict() for task in built))
    print(f"wrote {count} {args.split} tasks to {args.out}")


def _chat_completion(args: argparse.Namespace, messages: list[dict[str, str]], seed: int) -> dict:
    body = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": seed,
        **json.loads(args.extra_body),
    }
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    with urllib.request.urlopen(request, timeout=GENERATION_TIMEOUT_S) as response:
        return json.load(response)


def _generate(args: argparse.Namespace) -> None:
    """``--samples`` answers per task from an OpenAI-compatible server (vLLM, SGLang or a hosted API), appended to
    ``--out`` so a rerun resumes; each request's seed derives from the run seed, the task and the sample index."""
    pending_tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)]
    done = {(row["task_id"], row["sample"]) for row in read_jsonl(args.out)} if args.out.exists() else set()
    requests = [
        (task, sample)
        for task in pending_tasks
        for sample in range(args.samples)
        if (task.task_id, sample) not in done
    ]
    print(f"{len(requests)} requests to send")

    def request_seed(task: Task, sample: int) -> int:
        return int(hashlib.sha256(f"{args.seed}:{task.task_id}:{sample}".encode()).hexdigest(), 16) % (2**31)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.out.open("a", encoding="utf-8") as out:
        futures = {
            pool.submit(_chat_completion, args, task.messages(), request_seed(task, sample)): (task, sample)
            for task, sample in requests
        }
        for future in as_completed(futures):
            task, sample = futures[future]
            choice = future.result()["choices"][0]
            row = {
                "task_id": task.task_id,
                "sample": sample,
                "seed": request_seed(task, sample),
                "model": args.model,
                "response": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()


def _response_of(row: dict) -> str | None:
    """An answer row's text: ``response``, or the last assistant turn of a batched-generation ``conversation``."""
    if "response" in row:
        return row["response"]
    turns = [turn for turn in row.get("conversation", []) if turn["role"] == "assistant"]
    return turns[-1]["content"] if turns else None


def _answers_by_task(path: Path) -> dict[str, list[str | None]]:
    answers: dict[str, list[str | None]] = {}
    for row in read_jsonl(path):
        answers.setdefault(row.get("task_id", row.get("id")), []).append(_response_of(row))
    return answers


def _score(args: argparse.Namespace) -> None:
    """The score table: one run per ``--outputs`` file, each file's first answer per task."""
    scored_tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)]
    runs = {}
    for path in args.outputs:
        answers = _answers_by_task(path)
        runs[path.stem] = [
            evaluation.score_response(task, (answers.get(task.task_id) or [None])[0]) for task in scored_tasks
        ]
    print(evaluation.format_table(runs, by_kind=args.by_kind))
    if args.json:
        summaries = {name: evaluation.summarize(scores) for name, scores in runs.items()}
        write_jsonl(args.json, ({"run": name, **summary} for name, summary in summaries.items()))


def _sft(args: argparse.Namespace) -> None:
    """Halo SFT rows: per task, the first answer that meets every constraint strictly."""
    answers = _answers_by_task(args.answers)
    rows = []
    for row in read_jsonl(args.tasks):
        task = Task.from_dict(row)
        accepted = next(
            (
                answer
                for answer in answers.get(task.task_id, [])
                if answer is not None and evaluation.constraint_reward(task, answer) == 1.0
            ),
            None,
        )
        if accepted is not None:
            rows.append(sft_row(task, accepted, teacher=args.teacher))
    count = write_jsonl(args.out, rows)
    print(f"accepted {count} of {len(answers)} answered tasks into {args.out}")


def _grpo(args: argparse.Namespace) -> None:
    """Offline GRPO rows (``prompt``, ``completions``, ``rewards``): per task, every sampled answer with its strict
    constraint pass fraction as the reward; a task with fewer than two answers or one reward for all is left out, as it
    carries no advantage."""
    answers = _answers_by_task(args.answers)
    rows = []
    for row in read_jsonl(args.tasks):
        task = Task.from_dict(row)
        sampled = [answer for answer in answers.get(task.task_id, []) if answer is not None]
        rewards = [evaluation.constraint_reward(task, answer) for answer in sampled]
        if len(set(rewards)) < 2:
            continue
        completions = [[{"role": "assistant", "content": answer}] for answer in sampled]
        rows.append(
            {"prompt": task.messages(), "completions": completions, "rewards": rewards, "task_id": task.task_id}
        )
    count = write_jsonl(args.out, rows)
    print(f"wrote {count} groups of {len(answers)} answered tasks into {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    discover = commands.add_parser("discover", help="list candidate pages from the openly licensed sources")
    discover.add_argument("--out", type=Path, required=True)
    discover.add_argument("--per_source", type=int, default=30)
    discover.add_argument("--sources", nargs="*", choices=sorted(documents.SOURCES_BY_NAME))
    discover.add_argument("--since", help="ISO date: keep only dated pages published after it (fresh items)")
    discover.add_argument("--seed", type=int, default=0)
    discover.set_defaults(handler=_discover)

    collect = commands.add_parser("collect", help="scrape candidate pages as raw markdown (resumable)")
    collect.add_argument("--candidates", type=Path, required=True)
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--workers", type=int, default=4)
    collect.set_defaults(handler=_collect)

    prepare = commands.add_parser("prepare", help="clean, trim, filter and deduplicate scraped pages into documents")
    prepare.add_argument("--pages", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--word_budget", type=int, default=documents.DEFAULT_WORD_BUDGET)
    prepare.set_defaults(handler=_prepare)

    build = commands.add_parser("build", help="build the tasks of one split")
    build.add_argument("--documents", type=Path, required=True)
    build.add_argument("--split", choices=("train", "eval", "fresh"), required=True)
    build.add_argument("--per_document", type=int, default=4)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--reference", type=Path, help="training documents a fresh split must not overlap")
    build.add_argument("--out", type=Path, required=True)
    build.set_defaults(handler=_build)

    generate = commands.add_parser("generate", help="answer tasks through an OpenAI-compatible endpoint")
    generate.add_argument("--tasks", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--base_url", required=True, help="e.g. http://localhost:8000/v1")
    generate.add_argument("--model", required=True)
    generate.add_argument("--api_key_env", help="name of the environment variable holding the API key")
    generate.add_argument("--samples", type=int, default=1)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--max_tokens", type=int, default=2048)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--workers", type=int, default=8)
    generate.add_argument(
        "--extra_body", default="{}", help='JSON merged into each request, e.g. {"chat_template_kwargs": {...}}'
    )
    generate.set_defaults(handler=_generate)

    score = commands.add_parser("score", help="print the score table of answer files against their tasks")
    score.add_argument("--tasks", type=Path, required=True)
    score.add_argument("--outputs", type=Path, nargs="+", required=True)
    score.add_argument("--by_kind", action="store_true")
    score.add_argument("--json", type=Path, help="also write each run's summary here")
    score.set_defaults(handler=_score)

    sft = commands.add_parser("sft", help="Halo SFT rows from answers that meet every constraint")
    sft.add_argument("--tasks", type=Path, required=True)
    sft.add_argument("--answers", type=Path, required=True)
    sft.add_argument("--teacher", required=True)
    sft.add_argument("--out", type=Path, required=True)
    sft.set_defaults(handler=_sft)

    grpo = commands.add_parser("grpo", help="offline GRPO groups from sampled answers and their constraint rewards")
    grpo.add_argument("--tasks", type=Path, required=True)
    grpo.add_argument("--answers", type=Path, required=True)
    grpo.add_argument("--out", type=Path, required=True)
    grpo.set_defaults(handler=_grpo)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
