"""Answers to constraint-following tasks from a model or a saved PEFT adapter over its base, generated with
transformers' ``generate`` on one GPU: no serving engine runs Inkling-2-Mini or its adapters. Writes the answer rows
``cli.py score``, ``sft`` and ``grpo`` and ``faithfulness.py`` read, appending a batch at a time so a rerun resumes.

    python scripts/constraint_following/rollouts.py --tasks eval_tasks.jsonl --out base-seed0.jsonl \\
        --model thinkingmachines/Inkling-2-Mini --samples 1 --seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftConfig
from transformers import AutoConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/constraint_following/rollouts.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.checkpoint.format import ADAPTER_CONFIG_FILE  # noqa: E402
from halo.checkpoint.tools.bf16_conversion import load_model  # noqa: E402
from halo.data.chat_render import render_generation_prompt, tokenize_rendered  # noqa: E402
from halo.model_loading.model_preparation import apply_family_patches  # noqa: E402
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer  # noqa: E402
from halo.models.attention.gpt_oss_sinks import SinksPolicy  # noqa: E402
from halo.models.attention.selection import resolve_attn_implementation  # noqa: E402
from scripts.constraint_following.cli import SAMPLE_SFT_ROWS, read_jsonl  # noqa: E402
from scripts.constraint_following.tasks import Task  # noqa: E402

# Inkling 2's chat format: each model turn opens with MODEL_TURN and holds one content block per segment.
MODEL_TURN = "<|message_model|>"
TEXT_BLOCK = "<|content_text|>"
THINKING_BLOCK = "<|content_thinking|>"
TURN_SPECIALS = ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>")
ROLLOUT_FIXTURE = Path(__file__).with_name("fixtures") / "rollouts.json"


@dataclass(frozen=True, slots=True, kw_only=True)
class Completion:
    response: str | None
    reasoning: str | None
    finish_reason: str
    completion_tokens: int


# The prompts (message lists) of one batch and its seed -> one completion per prompt, in order.
BatchGenerator = Callable[[Sequence[list[dict[str, str]]], int], list[Completion]]


def parse_model_turn(text: str) -> tuple[str | None, str | None]:
    """``(response, reasoning)`` from the decoded tokens of a model turn, specials kept: the text blocks joined, and
    the thinking blocks joined (``None`` where there are none). Text with no block marker at all is the response; a
    turn that only thinks has no response."""
    texts, thoughts = [], []
    for segment in text.split(MODEL_TURN):
        for special in TURN_SPECIALS:
            segment = segment.replace(special, "")
        if segment.startswith(TEXT_BLOCK):
            texts.append(segment.removeprefix(TEXT_BLOCK))
        elif segment.startswith(THINKING_BLOCK):
            thoughts.append(segment.removeprefix(THINKING_BLOCK))
        elif segment.strip():
            texts.append(segment)
    reasoning = "\n".join(thoughts) if thoughts else None
    return ("\n".join(texts).strip() or None), reasoning


def batch_seed(seed: int, batch: Sequence[tuple[Task, int]]) -> int:
    """The sampling seed of a batch, fixed by the run seed and the batch's (task, sample) keys."""
    keys = ",".join(f"{task.task_id}/{sample}" for task, sample in batch)
    return int(hashlib.sha256(f"{seed}:{keys}".encode()).hexdigest(), 16) % (2**31)


def plan_batches(
    tasks: Sequence[Task], samples: int, batch_size: int, done: set[tuple[str, int]]
) -> list[list[tuple[Task, int]]]:
    """The batches still to generate: every (task, sample) in task order, cut into fixed batches of ``batch_size``
    before any is skipped, so a batch, and so its seed, is the same on a rerun. A batch whose every key is in ``done``
    is skipped."""
    keys = [(task, sample) for task in tasks for sample in range(samples)]
    batches = [keys[start : start + batch_size] for start in range(0, len(keys), batch_size)]
    return [batch for batch in batches if any((task.task_id, sample) not in done for task, sample in batch)]


def write_rollouts(
    tasks: Sequence[Task],
    out: Path,
    generate: BatchGenerator,
    *,
    samples: int,
    batch_size: int,
    seed: int,
    model_label: str,
) -> int:
    """Generate every missing (task, sample) of ``tasks`` into ``out``, a batch at a time; returns the rows written."""
    done = {(row["task_id"], row["sample"]) for row in read_jsonl(out)} if out.exists() else set()
    batches = plan_batches(tasks, samples, batch_size, done)
    print(f"{len(batches)} batches of up to {batch_size} to generate into {out}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("a", encoding="utf-8") as handle:
        for index, batch in enumerate(batches):
            started = time.perf_counter()
            seed_of_batch = batch_seed(seed, batch)
            completions = generate([task.messages() for task, _ in batch], seed_of_batch)
            for (task, sample), completion in zip(batch, completions, strict=True):
                if (task.task_id, sample) in done:
                    continue
                row = {"task_id": task.task_id, "sample": sample, "seed": seed_of_batch, "model": model_label}
                handle.write(json.dumps({**row, **dataclasses.asdict(completion)}, ensure_ascii=False) + "\n")
                written += 1
            handle.flush()
            tokens = sum(completion.completion_tokens for completion in completions)
            elapsed = time.perf_counter() - started
            print(
                f"batch {index + 1}/{len(batches)}: {len(batch)} rows, {tokens} tokens in {elapsed:.1f} s "
                f"({tokens / elapsed:.0f} tokens/s)",
                flush=True,
            )
    return written


def replay_generator(prompts: Sequence[list[dict[str, str]]], seed: int) -> list[Completion]:
    """A dry run's generator: the sample SFT answer to each prompt where there is one, else one of the fixture's
    answers, picked by the seed and the row's place so a task's samples differ."""
    answers = {row["prompt"][0]["content"]: row["prompt"][-1]["content"] for row in read_jsonl(SAMPLE_SFT_ROWS)}
    fixture = json.loads(ROLLOUT_FIXTURE.read_text())["answers"]
    texts = [
        answers.get(messages[-1]["content"], fixture[(seed + index) % len(fixture)])
        for index, messages in enumerate(prompts)
    ]
    return [
        Completion(response=text, reasoning=None, finish_reason="stop", completion_tokens=len(text.split()))
        for text in texts
    ]


def load_generator(
    model_path: str,
    *,
    reasoning_effort: str,
    temperature: float,
    max_new_tokens: int,
) -> BatchGenerator:
    """A generator over ``model_path`` (a model, or a saved PEFT adapter, which loads over the base its config names)
    on the GPU in bf16, its family's attention and patches applied as a training load applies them. Prompts render
    with the base's chat template at ``reasoning_effort`` and are left-padded into one batch."""
    is_adapter = (Path(model_path) / ADAPTER_CONFIG_FILE).is_file()
    base_path = PeftConfig.from_pretrained(model_path).base_model_name_or_path if is_adapter else model_path
    config = AutoConfig.from_pretrained(base_path)
    attn_implementation = apply_family_patches(
        config, resolve_attn_implementation(config, None, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)
    )
    model = load_model(
        model_path,
        "causal_lm",
        is_peft=is_adapter,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_implementation,
    ).eval()
    tokenizer = resolve_tokenizer(load_processing_class(base_path))
    eos_token_id = model.generation_config.eos_token_id
    eos_token_ids = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id)
    pad_token_id = model.generation_config.pad_token_id
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}

    def generate(prompts: Sequence[list[dict[str, str]]], seed: int) -> list[Completion]:
        encoded = [
            tokenize_rendered(
                tokenizer,
                render_generation_prompt(tokenizer, messages, reasoning_effort=reasoning_effort),
                for_generation=True,
            )["input_ids"]
            for messages in prompts
        ]
        width = max(map(len, encoded))
        input_ids = torch.tensor([[pad_token_id] * (width - len(ids)) + ids for ids in encoded], device="cuda")
        attention_mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded], device="cuda")
        torch.manual_seed(seed)
        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                **sampling,
            )[:, width:].tolist()
        completions = []
        for tokens in generated:
            end = next((index for index, token in enumerate(tokens) if token in eos_token_ids), None)
            finished = end is not None
            kept = tokens if end is None else tokens[: end + 1]
            response, reasoning = parse_model_turn(tokenizer.decode(kept, skip_special_tokens=False))
            completions.append(
                Completion(
                    response=response,
                    reasoning=reasoning,
                    finish_reason="stop" if finished else "length",
                    completion_tokens=len(kept),
                )
            )
        return completions

    return generate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="a model id or directory, or a saved PEFT adapter directory")
    parser.add_argument("--label", help="the model name written on each row (default: --model)")
    parser.add_argument("--samples", type=int, default=1, help="answers per task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8, help="rows generated together, left-padded")
    parser.add_argument("--temperature", type=float, default=1.0, help="0 decodes greedily; 1.0 is Mini's default")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--reasoning_effort", default="none", help="the chat template's thinking level")
    parser.add_argument("--limit", type=int, help="only the first N tasks")
    parser.add_argument("--dry_run", action="store_true", help="answer from the recorded fixture, load no model")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    tasks = [Task.from_dict(row) for row in read_jsonl(args.tasks)][: args.limit]
    generate = (
        replay_generator
        if args.dry_run
        else load_generator(
            args.model,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
        )
    )
    written = write_rollouts(
        tasks,
        args.out,
        generate,
        samples=args.samples,
        batch_size=args.batch_size,
        seed=args.seed,
        model_label=args.label or args.model,
    )
    print(f"wrote {written} rows to {args.out}")


if __name__ == "__main__":
    main()
