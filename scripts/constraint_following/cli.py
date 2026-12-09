"""Constraint-following data and eval pipeline: ``discover`` candidate pages, ``collect`` (scrape) and ``prepare``
them as documents, ``build`` the tasks of a split, ``generate`` answers from an OpenAI-compatible server, turn
accepted answers into ``sft`` rows, sampled answers into ``dpo`` pairs and offline ``grpo`` groups (SFT and GRPO
optionally gated by the faithfulness judgments ``faithfulness.py`` writes), and ``score`` answers against their tasks.

    python scripts/constraint_following/cli.py score --tasks eval.jsonl --outputs answers.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/cli.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.constraint_following import constraints, documents, evaluation  # noqa: E402
from scripts.constraint_following.tasks import Task, assistant_turn, build_tasks, sft_row  # noqa: E402

GENERATION_TIMEOUT_S = 900
GENERATION_ATTEMPTS = 4
RETRY_BACKOFF_S = 5.0
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
SCRAPE_ATTEMPTS = 3
CHAT_COMPLETION_FIXTURE = Path(__file__).with_name("fixtures") / "chat_completion.json"
SAMPLE_SFT_ROWS = Path(__file__).with_name("sample") / "sft.jsonl"
KEY_SOURCES = (
    "run it through scripts/constraint_following/with_keys.sh, which reads it from the macOS Keychain (add it with "
    '`security add-generic-password -a "$USER" -s {name} -w`), or, on Modal, add it to the Modal secret halo-ft-keys '
    "(`modal secret create halo-ft-keys {name}=... --force` replaces the whole secret, so pass every key)"
)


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


def require_api_key(name: str) -> str:
    """The key in environment variable ``name``; raises naming where to add it when it is unset or blank."""
    key = os.environ.get(name, "").strip()
    if not key:
        raise SystemExit(f"{name} is not set: {KEY_SOURCES.format(name=name)}")
    return key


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


def _replay_completion(request: urllib.request.Request) -> dict:
    """A recorded chat completion for ``request``: the sample SFT answer to its prompt where there is one, else the
    fixture's own text."""
    prompt = json.loads(request.data)["messages"][-1]["content"]
    answers = {row["prompt"][0]["content"]: row["prompt"][-1]["content"] for row in read_jsonl(SAMPLE_SFT_ROWS)}
    completion = json.loads(CHAT_COMPLETION_FIXTURE.read_text())
    completion["choices"][0]["message"]["content"] = answers.get(
        prompt, completion["choices"][0]["message"]["content"]
    )
    return completion


def text_or_file(value: str) -> str:
    """``value``, or the text of the file it names after an ``@``."""
    return Path(value[1:]).read_text(encoding="utf-8") if value.startswith("@") else value


def _provider_routing(args: argparse.Namespace) -> dict:
    """OpenRouter's ``provider`` preferences: the endpoints in ``--provider_order`` and no others, and only the
    ``--quantizations`` listed."""
    routing: dict[str, object] = {}
    if args.provider_order:
        routing |= {"order": args.provider_order, "allow_fallbacks": False}
    if args.quantizations:
        routing["quantizations"] = args.quantizations
    return routing


class TransientGenerationError(RuntimeError):
    """A request that still failed after ``GENERATION_ATTEMPTS`` tries at a retryable status, a dropped connection or
    a provider error in the body; a rerun of ``generate`` sends it again."""


def _post_completion(request: urllib.request.Request) -> dict:
    """The completion for ``request``, retried with exponential backoff; any other HTTP error is raised at once."""
    failure = ""
    for attempt in range(GENERATION_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=GENERATION_TIMEOUT_S) as response:
                completion = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUSES:
                raise
            failure = f"HTTP {error.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, json.JSONDecodeError) as error:
            failure = f"{type(error).__name__}: {error}"
        else:
            choices = completion.get("choices") or []
            if choices and choices[0].get("finish_reason") != "error":
                return completion
            failure = f"provider error: {str(completion.get('error') or choices)[:300]}"
        if attempt < GENERATION_ATTEMPTS - 1:
            time.sleep(RETRY_BACKOFF_S * 2**attempt)
    raise TransientGenerationError(f"no completion after {GENERATION_ATTEMPTS} attempts: {failure}")


def _chat_completion(args: argparse.Namespace, messages: list[dict[str, str]], seed: int) -> dict:
    body = {
        "model": args.model,
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": seed,
        **json.loads(args.extra_body),
    }
    if routing := _provider_routing(args):
        body["provider"] = {**body.get("provider", {}), **routing}
    headers = {"Content-Type": "application/json"}
    if args.api_key_env and not args.dry_run:
        headers["Authorization"] = f"Bearer {require_api_key(args.api_key_env)}"
    request = urllib.request.Request(
        f"{args.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    if args.dry_run:
        return _replay_completion(request)
    return _post_completion(request)


def answer_cost(row: Mapping, price: tuple[float, float]) -> float:
    """USD of one answer row: the provider's ``usage.cost`` where it reports one, else its prompt and completion
    tokens (reasoning included) at ``price``, USD per million (input, output) tokens."""
    usage = row.get("usage") or {}
    if usage.get("cost") is not None:
        return float(usage["cost"])
    return (usage.get("prompt_tokens", 0) * price[0] + usage.get("completion_tokens", 0) * price[1]) / 1e6


def spent_on(path: Path, price: tuple[float, float]) -> float:
    """USD of every answer row already in ``path`` (0 where it does not exist)."""
    return sum(answer_cost(row, price) for row in read_jsonl(path)) if path.exists() else 0.0


def _generate(args: argparse.Namespace) -> None:
    """``--samples`` answers per task from an OpenAI-compatible server (vLLM, SGLang or a hosted API), appended to
    ``--out`` so a rerun resumes; each request's seed derives from the run seed, the task and the sample index.
    Requests go in an order fixed by their seeds, so a ``--budget_usd`` stop leaves a spread of documents answered,
    at most ``--workers`` at a time: once the rows in ``--out`` cost the budget no new one is sent, and those in flight
    still land. A request that fails after its retries is skipped and left for a rerun. A ``--system_prompt`` goes into
    the requests only; each row keeps its sha256. Each row keeps the provider's ``reasoning`` text apart from the
    answer, ``None`` where it returned none."""
    if args.api_key_env and not args.dry_run:
        require_api_key(args.api_key_env)
    if args.budget_usd is not None and args.price is None:
        raise SystemExit("--budget_usd needs --price IN,OUT (USD per 1M tokens) to cost answers without usage.cost")
    price = tuple(map(float, args.price.split(","))) if args.price else (0.0, 0.0)
    system_prompt = text_or_file(args.system_prompt) if args.system_prompt else None
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    system_prompt_sha256 = hashlib.sha256(system_prompt.encode()).hexdigest() if system_prompt else None
    pending_tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)]
    done = {(row["task_id"], row["sample"]) for row in read_jsonl(args.out)} if args.out.exists() else set()

    def request_seed(task: Task, sample: int) -> int:
        return int(hashlib.sha256(f"{args.seed}:{task.task_id}:{sample}".encode()).hexdigest(), 16) % (2**31)

    requests = sorted(
        (
            (task, sample)
            for task in pending_tasks
            for sample in range(args.samples)
            if (task.task_id, sample) not in done
        ),
        key=lambda request: request_seed(*request),
    )
    spent = spent_on(args.out, price)
    budget = f", ${spent:.2f} of the ${args.budget_usd:.2f} budget spent" if args.budget_usd is not None else ""
    print(f"{len(requests)} requests to send{budget}")
    if args.budget_usd is not None and spent >= args.budget_usd:
        print("budget reached: sending nothing")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    queue = iter(requests)
    in_flight: dict[Future, tuple[Task, int]] = {}
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.out.open("a", encoding="utf-8") as out:

        def send_next() -> None:
            request = next(queue, None)
            if request is not None:
                messages = [*system, *request[0].messages()]
                in_flight[pool.submit(_chat_completion, args, messages, request_seed(*request))] = request

        for _ in range(args.workers):
            send_next()
        while in_flight:
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                task, sample = in_flight.pop(future)
                try:
                    completion = future.result()
                except TransientGenerationError as error:
                    failed += 1
                    print(f"no answer for {task.task_id} sample {sample}, left for a rerun: {error}")
                    if args.budget_usd is None or spent < args.budget_usd:
                        send_next()
                    continue
                choice = completion["choices"][0]
                row = {
                    "task_id": task.task_id,
                    "sample": sample,
                    "seed": request_seed(task, sample),
                    "model": args.model,
                    "provider": args.provider or urllib.parse.urlparse(args.base_url).netloc,
                    "served_by": completion.get("provider"),
                    "system_prompt_sha256": system_prompt_sha256,
                    "response": choice["message"]["content"],
                    "reasoning": choice["message"].get("reasoning"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": completion.get("usage"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                spent += answer_cost(row, price)
                if args.budget_usd is None or spent < args.budget_usd:
                    send_next()
    if failed:
        print(f"{failed} requests failed after their retries: rerun the same command to send them again")
    if args.budget_usd is not None and spent >= args.budget_usd:
        print(f"budget reached: ${spent:.2f} of ${args.budget_usd:.2f}, {sum(1 for _ in queue)} requests not sent")


def _response_of(row: dict) -> str | None:
    """An answer row's text: ``response``, or the last assistant turn of a batched-generation ``conversation``."""
    if "response" in row:
        return row["response"]
    turns = [turn for turn in row.get("conversation", []) if turn["role"] == "assistant"]
    return turns[-1]["content"] if turns else None


def answers_by_task(path: Path, judgments: Path | None = None) -> dict[str, list[dict]]:
    """Each task's answer rows in file order, each with its text as ``response`` and, given ``judgments``, the judge's
    score of that (task, sample) as ``faithfulness`` (``None`` where it gave none)."""
    scores = (
        {(row["task_id"], row["sample"]): row["faithfulness"] for row in read_jsonl(judgments)} if judgments else {}
    )
    answers: dict[str, list[dict]] = {}
    for row in read_jsonl(path):
        task_id = row.get("task_id", row.get("id"))
        sample = row.get("sample", 0)
        answers.setdefault(task_id, []).append(
            {
                **row,
                "task_id": task_id,
                "sample": sample,
                "response": _response_of(row),
                "faithfulness": scores.get((task_id, sample)),
            }
        )
    return answers


def _paired(paths: Sequence[Path], judgments: Sequence[Path] | None) -> list[tuple[Path, Path | None]]:
    if judgments and len(judgments) != len(paths):
        raise SystemExit(f"--judgments takes one file per answer file: {len(paths)} answer files, {len(judgments)}")
    return list(zip(paths, judgments or [None] * len(paths), strict=True))


def _score(args: argparse.Namespace) -> None:
    """The score table: one run per ``--outputs`` file, each file's first answer per task, with the faithfulness of
    that answer from the matching ``--judgments`` file."""
    scored_tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)]
    runs = {}
    for path, judgments in _paired(args.outputs, args.judgments):
        answers = answers_by_task(path, judgments)
        runs[path.stem] = []
        for task in scored_tasks:
            first = (answers.get(task.task_id) or [{"response": None, "faithfulness": None}])[0]
            runs[path.stem].append(evaluation.score_response(task, first["response"], first["faithfulness"]))
    print(evaluation.format_table(runs, by_kind=args.by_kind))
    if args.json:
        summaries = {name: evaluation.summarize(scores) for name, scores in runs.items()}
        write_jsonl(args.json, ({"run": name, **summary} for name, summary in summaries.items()))


def _report(args: argparse.Namespace) -> None:
    """Base vs trained over several answers per prompt: each ``--model``'s answers split by sample index, the score
    table's metrics as mean ± sd over the indices, pass@k, and the prompt transitions of each ``--compare`` pair."""
    tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)]
    models = {}
    for name, answers_path, *judgments in args.model:
        answers = answers_by_task(Path(answers_path), Path(judgments[0]) if judgments else None)
        samples = sorted({answer["sample"] for rows in answers.values() for answer in rows})
        by_sample = {(answer["task_id"], answer["sample"]): answer for rows in answers.values() for answer in rows}
        missing = {"response": None, "faithfulness": None}
        models[name] = [
            [
                evaluation.score_response(
                    task,
                    by_sample.get((task.task_id, sample), missing)["response"],
                    by_sample.get((task.task_id, sample), missing)["faithfulness"],
                )
                for task in tasks
            ]
            for sample in samples
        ]
    compare = [tuple(pair.split(":")) for pair in args.compare]
    report = evaluation.build_report(models, ks=args.ks, compare=compare)
    print(evaluation.format_report(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")


def is_complete(answer: Mapping) -> bool:
    """Whether an answer row holds a whole reply: text that was not cut off at the token limit, which a chat template
    would otherwise close as if the model had ended its turn there."""
    return bool((answer["response"] or "").strip()) and answer.get("finish_reason") != "length"


def _reasoning_of(args: argparse.Namespace, answer: Mapping) -> str | None:
    return answer.get("reasoning") if args.with_reasoning else None


def _completion_chars(answer: Mapping) -> int:
    return len(answer["response"]) + len(answer.get("reasoning") or "")


def _chosen_answers(args: argparse.Namespace, accepted: Sequence[dict]) -> list[dict]:
    if args.shortest_completion:
        return sorted(accepted, key=_completion_chars)[: args.per_task]
    if args.shortest:
        return sorted(accepted, key=lambda answer: len(answer["response"]))[: args.per_task]
    return list(accepted[: args.per_task])


def _sft(args: argparse.Namespace) -> None:
    """Halo SFT rows: per task, up to ``--per_task`` answers that meet every constraint strictly and, given
    ``--judgments``, that the judge found fully faithful, from the first ``--answers`` file holding one: its first
    such answers, or the shortest by reply (``--shortest``) or by reasoning plus reply (``--shortest_completion``).
    Only complete answers count (``is_complete``), here and in ``dpo`` and ``grpo``. ``--max_pass_share`` skips a
    task whose answers in the first file, the policy's own samples, pass more often than that share, since training
    on what the policy already does moves it little; later files (teachers) are not held to it."""
    answer_files = [answers_by_task(path, judgments) for path, judgments in _paired(args.answers, args.judgments)]
    answered = {task_id for answers in answer_files for task_id in answers}
    rows = []
    for row in read_jsonl(args.tasks):
        task = Task.from_dict(row)
        for index, answers in enumerate(answer_files):
            samples = answers.get(task.task_id, [])
            accepted = [
                answer
                for answer in samples
                if is_complete(answer)
                and evaluation.constraint_reward(task, answer["response"]) == 1.0
                and (not args.judgments or answer["faithfulness"] == 1.0)
            ]
            if index == 0 and samples and len(accepted) / len(samples) > args.max_pass_share:
                break
            if args.max_reasoning_chars is not None:
                accepted = [a for a in accepted if len(a.get("reasoning") or "") <= args.max_reasoning_chars]
            if accepted:
                for chosen in _chosen_answers(args, accepted):
                    row = sft_row(
                        task,
                        chosen["response"],
                        teacher=chosen.get("model", args.teacher),
                        reasoning_effort=args.reasoning_effort,
                        reasoning=_reasoning_of(args, chosen),
                    )
                    rows.append({**row, "provider": chosen.get("provider")})
                break
    count = write_jsonl(args.out, rows)
    print(f"accepted {count} of {len(answered)} answered tasks into {args.out}")
    for (provider, model), accepted_count in sorted(
        Counter((row["provider"], row["teacher"]) for row in rows).items()
    ):
        print(f"  {provider} {model}: {accepted_count}")


def _scored_answers(task: Task, answers: Sequence[dict]) -> list[tuple[float, dict]]:
    """Each complete answer with the fraction of the task's constraints it meets strictly."""
    return [
        (evaluation.constraint_reward(task, answer["response"]), answer) for answer in answers if is_complete(answer)
    ]


def _dpo(args: argparse.Namespace) -> None:
    """Halo preference pairs from the tasks whose sampled answers both pass (meet every constraint strictly) and fail:
    the shortest passing answer is chosen, and the failing answer that meets the most constraints is rejected, the
    one closest in length to the chosen on a tie, so a pair differs in the constraints it breaks more than in
    length. ``--cut_off_rejected`` adds, per such task, a pair rejecting an answer cut off at the token limit that
    breaks a constraint (one with no answer text at all would be dropped by the trainer). ``--max_pair_chars`` drops a
    pair whose prompt and longer reply (answer and reasoning) run past that many characters, as the trainer forwards
    both replies padded to the longer one. ``--max_pairs`` keeps every cut-off pair and a seeded draw of the rest."""
    answers = answers_by_task(args.answers)
    near_misses, cut_offs = [], []

    def pair(task: Task, chosen: dict, rejected: dict, reward: float, kind: str) -> dict:
        return {
            "prompt": task.messages(),
            "chosen": [assistant_turn(chosen["response"], _reasoning_of(args, chosen))],
            "rejected": [assistant_turn(rejected["response"], _reasoning_of(args, rejected))],
            "reasoning_effort": args.reasoning_effort,
            "task_id": task.task_id,
            "pair_kind": kind,
            "rejected_reward": reward,
            "failed_constraints": round((1 - reward) * len(task.constraints)),
        }

    for row in read_jsonl(args.tasks):
        task = Task.from_dict(row)
        task_answers = answers.get(task.task_id, [])
        scored = _scored_answers(task, task_answers)
        passing = [answer for reward, answer in scored if reward == 1.0]
        if not passing:
            continue
        chosen = min(passing, key=lambda answer: len(answer["response"]))
        failing = [(reward, answer) for reward, answer in scored if reward < 1.0]
        if failing:
            reward, rejected = max(
                failing,
                key=lambda candidate: (candidate[0], -abs(len(candidate[1]["response"]) - len(chosen["response"]))),
            )
            near_misses.append(pair(task, chosen, rejected, reward, "near_miss"))
        if args.cut_off_rejected:
            cut_off = [
                (evaluation.constraint_reward(task, answer["response"]), answer)
                for answer in task_answers
                if answer.get("finish_reason") == "length" and (answer["response"] or "").strip()
            ]
            cut_off = [(reward, answer) for reward, answer in cut_off if reward < 1.0]
            if cut_off:
                reward, rejected = max(cut_off, key=lambda candidate: candidate[0])
                cut_offs.append(pair(task, chosen, rejected, reward, "cut_off"))
    if args.max_pair_chars is not None:

        def fits(row: dict) -> bool:
            replies = (
                len(turn["content"]) + len(turn.get("reasoning_content", ""))
                for turn in (row["chosen"][-1], row["rejected"][-1])
            )
            return len(row["prompt"][-1]["content"]) + max(replies) <= args.max_pair_chars

        cut_offs = [row for row in cut_offs if fits(row)]
        near_misses = [row for row in near_misses if fits(row)]
    if args.max_pairs is not None and len(cut_offs) + len(near_misses) > args.max_pairs:
        drawn = random.Random(args.seed).sample(near_misses, max(args.max_pairs - len(cut_offs), 0))
        kept = {id(row) for row in drawn}
        near_misses = [row for row in near_misses if id(row) in kept]
    count = write_jsonl(args.out, [*cut_offs, *near_misses])
    print(f"wrote {count} pairs ({len(cut_offs)} cut-off, {len(near_misses)} near-miss) into {args.out}")


def _grpo(args: argparse.Namespace) -> None:
    """Offline GRPO rows (``prompt``, ``completions``, ``rewards``): per task, every sampled answer with its reward:
    its strict constraint pass fraction plus ``--all_pass_bonus`` when it meets every constraint, times its
    faithfulness given ``--judgments`` (an answer the judge gave no verdict is left out). ``--positives`` (SFT rows)
    adds each task's verified success as one more completion at the full reward, a replayed success, and marks the
    group ``replay``. A task with fewer than two answers or one reward for all is left out, as it carries no
    advantage, and with ``--mixed_only`` so is one whose answers do not both pass and fail."""
    answers = answers_by_task(args.answers, args.judgments)
    positives = (
        {row["task_id"]: row["prompt"][-1]["content"] for row in read_jsonl(args.positives)} if args.positives else {}
    )
    rows = []
    for row in read_jsonl(args.tasks):
        task = Task.from_dict(row)
        sampled = [
            answer
            for answer in answers.get(task.task_id, [])
            if is_complete(answer) and (args.judgments is None or answer["faithfulness"] is not None)
        ]
        met = [evaluation.constraint_reward(task, answer["response"]) for answer in sampled]
        rewards = [
            (fraction + args.all_pass_bonus * (fraction == 1.0))
            * (1.0 if args.judgments is None else answer["faithfulness"])
            for fraction, answer in zip(met, sampled, strict=True)
        ]
        turns = [assistant_turn(answer["response"], _reasoning_of(args, answer)) for answer in sampled]
        if args.mixed_only and not (1.0 in met and any(fraction < 1.0 for fraction in met)):
            continue
        if task.task_id in positives:
            turns.append(assistant_turn(positives[task.task_id]))
            rewards.append(1.0 + args.all_pass_bonus)
        if len(set(rewards)) < 2:
            continue
        rows.append(
            {
                "prompt": task.messages(),
                "completions": [[turn] for turn in turns],
                "rewards": rewards,
                "reasoning_effort": args.reasoning_effort,
                "task_id": task.task_id,
                "replay": task.task_id in positives,
            }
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
    generate.add_argument("--provider", help="recorded on each row (default: the base URL's host)")
    generate.add_argument("--api_key_env", help="name of the environment variable holding the API key")
    generate.add_argument("--samples", type=int, default=1)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--max_tokens", type=int, default=2048)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--workers", type=int, default=8)
    generate.add_argument(
        "--extra_body", default="{}", help='JSON merged into each request, e.g. {"chat_template_kwargs": {...}}'
    )
    generate.add_argument(
        "--system_prompt",
        help="text, or @file, sent as a system message before each prompt; rows keep its sha256 only",
    )
    generate.add_argument(
        "--provider_order", nargs="+", help="OpenRouter endpoint tags to route to, in order, with no fallback"
    )
    generate.add_argument("--quantizations", nargs="+", help="OpenRouter quantizations to route to, e.g. fp8 bf16")
    generate.add_argument("--budget_usd", type=float, help="send no new request once the answers cost this")
    generate.add_argument("--price", help="IN,OUT USD per 1M tokens, costing answers whose usage has no cost")
    generate.add_argument("--dry_run", action="store_true", help="answer from the recorded fixture, send nothing")
    generate.set_defaults(handler=_generate)

    score = commands.add_parser("score", help="print the score table of answer files against their tasks")
    score.add_argument("--tasks", type=Path, required=True)
    score.add_argument("--outputs", type=Path, nargs="+", required=True)
    score.add_argument("--judgments", type=Path, nargs="+", help="one faithfulness judgments file per --outputs file")
    score.add_argument("--by_kind", action="store_true")
    score.add_argument("--json", type=Path, help="also write each run's summary here")
    score.set_defaults(handler=_score)

    report = commands.add_parser("report", help="pass@k, mean ± sd metrics and prompt transitions across models")
    report.add_argument("--tasks", type=Path, required=True)
    report.add_argument(
        "--model",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME ANSWERS [JUDGMENTS]",
        help="a model's name, its answer file (several samples per task) and optionally its judgments",
    )
    report.add_argument("--ks", type=int, nargs="+", default=[1, 4, 8])
    report.add_argument("--compare", nargs="*", default=[], help="BEFORE:AFTER model pairs for prompt transitions")
    report.add_argument("--json", type=Path, help="also write the report here")
    report.set_defaults(handler=_report)

    sft = commands.add_parser("sft", help="Halo SFT rows from answers that meet every constraint")
    sft.add_argument("--tasks", type=Path, required=True)
    sft.add_argument("--answers", type=Path, nargs="+", required=True, help="tried in order for each task")
    sft.add_argument("--judgments", type=Path, nargs="+", help="one faithfulness judgments file per --answers file")
    sft.add_argument("--teacher", default="unknown", help="the teacher of answer rows that name no model")
    sft.add_argument("--shortest", action="store_true", help="take a file's shortest passing answer, not its first")
    sft.add_argument(
        "--shortest_completion", action="store_true", help="rank passing answers by reasoning plus reply length"
    )
    sft.add_argument("--per_task", type=int, default=1, help="passing answers kept per task")
    sft.add_argument(
        "--max_pass_share", type=float, default=1.0, help="skip tasks the first file passes more often than this"
    )
    sft.add_argument("--max_reasoning_chars", type=int, help="drop passing answers whose reasoning is longer")
    sft.add_argument("--reasoning_effort", default="none", help="the level each row renders at: the sampling one")
    sft.add_argument(
        "--with_reasoning", action="store_true", help="keep each answer row's reasoning in its assistant turn"
    )
    sft.add_argument("--out", type=Path, required=True)
    sft.set_defaults(handler=_sft)

    dpo = commands.add_parser("dpo", help="preference pairs from tasks whose sampled answers both pass and fail")
    dpo.add_argument("--tasks", type=Path, required=True)
    dpo.add_argument("--answers", type=Path, required=True)
    dpo.add_argument("--reasoning_effort", default="none", help="the level each row renders at: the sampling one")
    dpo.add_argument(
        "--with_reasoning", action="store_true", help="keep each answer row's reasoning in its assistant turn"
    )
    dpo.add_argument(
        "--cut_off_rejected", action="store_true", help="add pairs rejecting an answer cut off at the token limit"
    )
    dpo.add_argument("--max_pair_chars", type=int, help="drop pairs whose prompt and longer reply run past this")
    dpo.add_argument("--max_pairs", type=int, help="keep every cut-off pair and a seeded draw of the near misses")
    dpo.add_argument("--seed", type=int, default=0)
    dpo.add_argument("--out", type=Path, required=True)
    dpo.set_defaults(handler=_dpo)

    grpo = commands.add_parser("grpo", help="offline GRPO groups from sampled answers and their constraint rewards")
    grpo.add_argument("--tasks", type=Path, required=True)
    grpo.add_argument("--answers", type=Path, required=True)
    grpo.add_argument("--judgments", type=Path, help="faithfulness judgments of the answers")
    grpo.add_argument("--positives", type=Path, help="SFT rows whose answers join their task's group at full reward")
    grpo.add_argument("--all_pass_bonus", type=float, default=0.0, help="added to an answer meeting every constraint")
    grpo.add_argument("--mixed_only", action="store_true", help="keep only tasks with passing and failing answers")
    grpo.add_argument("--reasoning_effort", default="none", help="the level each row renders at: the sampling one")
    grpo.add_argument(
        "--with_reasoning", action="store_true", help="keep each answer row's reasoning in its assistant turn"
    )
    grpo.add_argument("--out", type=Path, required=True)
    grpo.set_defaults(handler=_grpo)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
