"""General anchor rows for self-distillation: GSM8K train problems the base model answers correctly in a real final
channel, so training on workspace episodes keeps plain replies intact. ``prompts`` (local) samples train problems,
drops any that overlap the general panel, and gives a share of them the workspace tools they do not need;
``generate`` (in Halo's vLLM image, through vllm_eval.sh with VLLM_CLIENT) keeps the base's replies that are
correct, have reply text, call no tool and hold no channel-header text in their reasoning.

    python scripts/proactive_workspace/anchor_rows.py prompts --gsm8k_train train.parquet \\
        --panel general_panel.jsonl --count 400 --out anchor_prompts.jsonl
    VLLM_CLIENT=scripts/proactive_workspace/anchor_rows.py bash scripts/proactive_workspace/vllm_eval.sh \\
        unsloth/gpt-oss-20b-BF16 generate --prompts anchor_prompts.jsonl --out anchors.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proactive_workspace.general_panel import GSM8K_INSTRUCTION, final_number  # noqa: E402
from scripts.proactive_workspace.proactive_eval import OpenAIBackend, SamplingConfig  # noqa: E402
from scripts.proactive_workspace.workspace import TOOL_SCHEMAS  # noqa: E402

CONTAMINATION_NGRAM = 13
# Channel-header text a reply would carry if the model wrote the header as words instead of special tokens.
HEADER_TEXT_RE = re.compile(r"assistant\s*(?:final|analysis|commentary)|<\|(?:start|channel|message|end)\|>", re.I)
ANCHOR_HINT = "Answer directly in the final reply; the answer is {answer}."


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i : i + CONTAMINATION_NGRAM]) for i in range(len(words) - CONTAMINATION_NGRAM + 1)}


def _panel_text(item: Mapping[str, Any]) -> str:
    return " ".join(str(message.get("content") or "") for message in item["messages"])


def build_prompts(
    problems: Sequence[Mapping[str, str]],
    panel: Iterable[Mapping[str, Any]],
    *,
    count: int,
    tools_share: float,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    """``count`` problems that share no 13-word run with any panel item, the first ``tools_share`` of them offered
    the workspace tools; also how many problems the contamination check dropped."""
    panel_grams = set().union(*(_ngrams(_panel_text(item)) for item in panel))
    clean = [p for p in problems if not _ngrams(p["question"]) & panel_grams]
    picked = random.Random(seed).sample(clean, count)
    with_tools = round(count * tools_share)
    prompts = [
        {
            "id": f"anchor-gsm8k-{index}",
            "messages": [{"role": "user", "content": f"{problem['question']}\n\n{GSM8K_INSTRUCTION}"}],
            "tools": TOOL_SCHEMAS if index < with_tools else [],
            "gold": problem["answer"].rsplit("####", 1)[-1].strip().replace(",", ""),
        }
        for index, problem in enumerate(picked)
    ]
    return prompts, len(problems) - len(clean)


def accept(prompt: Mapping[str, Any], message: Mapping[str, Any]) -> bool:
    """Whether a reply is an anchor: no tool call, reply text whose final number is the gold one, and no
    channel-header text in its reasoning or reply."""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    content = message.get("content") or ""
    return (
        not message.get("tool_calls")
        and bool(content.strip())
        and final_number(content) == prompt["gold"]
        and not HEADER_TEXT_RE.search(reasoning)
        and not HEADER_TEXT_RE.search(content)
    )


def anchor_row(prompt: Mapping[str, Any], message: Mapping[str, Any], reasoning_effort: str) -> dict[str, Any]:
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    return {
        "id": prompt["id"],
        "label": "ANCHOR",
        "messages": [
            *prompt["messages"],
            {"role": "assistant", "content": message["content"], "thinking": reasoning},
        ],
        "tools": json.dumps(prompt["tools"]),
        "answer": ANCHOR_HINT.format(answer=prompt["gold"]),
        "reasoning_effort": reasoning_effort,
    }


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("openai",), default="openai")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--model")
    commands = parser.add_subparsers(dest="command", required=True)
    prompts = commands.add_parser("prompts")
    prompts.add_argument("--gsm8k_train", type=Path, required=True, help="GSM8K main train parquet")
    prompts.add_argument("--panel", type=Path, required=True, help="the general panel JSONL to keep clear of")
    prompts.add_argument("--count", type=int, default=400)
    prompts.add_argument("--tools_share", type=float, default=0.25)
    prompts.add_argument("--seed", type=int, default=0)
    prompts.add_argument("--out", type=Path, required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--prompts", type=Path, required=True)
    generate.add_argument("--reasoning_effort", default="medium")
    generate.add_argument("--max_new_tokens", type=int, default=2048)
    generate.add_argument("--concurrency", type=int, default=128)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prompts":
        import pandas as pd  # noqa: PLC0415  # only the local prompt build reads parquet

        problems = pd.read_parquet(args.gsm8k_train).to_dict("records")
        built, dropped = build_prompts(
            problems, _read(args.panel), count=args.count, tools_share=args.tools_share, seed=args.seed
        )
        with args.out.open("w") as handle:
            handle.writelines(json.dumps(prompt) + "\n" for prompt in built)
        print(f"wrote {len(built)} prompts; the panel check dropped {dropped} of {len(problems)}", file=sys.stderr)
        return
    backend = OpenAIBackend(args.base_url, args.model, concurrency=args.concurrency)
    sampling = SamplingConfig(
        reasoning_effort=args.reasoning_effort, temperature=1.0, top_p=1.0, max_new_tokens=args.max_new_tokens
    )
    prompt_rows = _read(args.prompts)

    def reply(prompt: Mapping[str, Any]) -> Mapping[str, Any]:
        return backend.complete(prompt["messages"], prompt["tools"], sampling, args.seed)["choices"][0]["message"]

    with ThreadPoolExecutor(args.concurrency) as pool:
        messages = list(pool.map(reply, prompt_rows))
    rows = [
        anchor_row(prompt, message, args.reasoning_effort)
        for prompt, message in zip(prompt_rows, messages, strict=True)
        if accept(prompt, message)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    empty = sum(1 for message in messages if not (message.get("content") or "").strip())
    print(f"kept {len(rows)} of {len(messages)} replies ({empty} with no reply text) in {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
