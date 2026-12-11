"""Score a gpt-oss model as a proactive workspace assistant: play every eval scenario under each seed (the seed
re-randomizes the workspace IDs and the sampling), grade each episode programmatically, and write the metrics, the
per-episode grades and, with ``--paired_with``, a paired comparison against an earlier run of the same items.

    python scripts/proactive_workspace/proactive_eval.py --model unsloth/gpt-oss-20b-BF16 \\
        --items generate:eval:150:0 --seeds 0,1,2 --backend hf --reasoning_effort medium --out /tmp/base.json

``--items`` is a JSONL file of scenarios, ``generate:<split>:<count>:<seed>``, or ``<hf dataset>:<split>`` whose
``scenario`` column holds each scenario as JSON. ``--backend openai`` drives an OpenAI-compatible server instead
(``--base_url``), such as vLLM with the gpt_oss_text tool parser.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# `python scripts/proactive_workspace/proactive_eval.py` puts only this folder on the import path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.proactive_workspace.episode import AssistantTurn, Episode  # noqa: E402
from scripts.proactive_workspace.general_panel import run_panel  # noqa: E402
from scripts.proactive_workspace.grader import aggregate, grade_episode  # noqa: E402
from scripts.proactive_workspace.harmony import (  # noqa: E402
    clean_analysis,
    clean_reply,
    coerce_arguments,
    parse_completion,
)
from scripts.proactive_workspace.scenarios import LABELS, build_scenarios  # noqa: E402
from scripts.proactive_workspace.stats import compare_runs  # noqa: E402
from scripts.proactive_workspace.workspace import READ_TOOLS, TOOL_NAMES, materialize  # noqa: E402

HARMONY_TEMPLATE = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
STOP_TOKENS = ("<|return|>", "<|call|>")
REQUEST_ATTEMPTS = 6  # a 429 or 5xx is retried after 1, 2, 4, 8 and 16 s
CURRENT_DATE_RE = re.compile(r"Current date: \d{4}-\d{2}-\d{2}")


def _hub_file(spec: str, suffix: str = "") -> Path:
    """A local path, or ``<hf dataset>:<name>`` fetched as the dataset's file ``<name><suffix>``."""
    path = Path(spec)
    if path.is_file():
        return path
    repo, _, name = spec.rpartition(":")
    if not repo:
        raise SystemExit(f"{spec!r} is neither a file nor <hf dataset>:<name>")
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - only the hub path needs it

    return Path(hf_hub_download(repo, name + suffix, repo_type="dataset"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_items(spec: str) -> list[dict[str, Any]]:
    """Scenarios from ``generate:<split>:<count>:<seed>``, a JSONL path, or ``<hf dataset>:<split>`` (its
    ``<split>.jsonl``, each row's ``scenario`` column holding one scenario as JSON)."""
    if spec.startswith("generate:"):
        _, split, count, seed = spec.split(":")
        return build_scenarios(split, int(count), int(seed))
    rows = _read_jsonl(_hub_file(spec, ".jsonl"))
    return [json.loads(row["scenario"]) if "scenario" in row else row for row in rows]


def load_panel(spec: str) -> list[dict[str, Any]]:
    """General-panel items from a JSONL path or ``<hf dataset>:<file>``."""
    return _read_jsonl(_hub_file(spec))


def take_spread(items: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """The first ``limit`` items taken round-robin across labels, so a short run still covers every label."""
    queues = {label: [item for item in items if item["label"] == label] for label in LABELS}
    spread: list[dict[str, Any]] = []
    while len(spread) < min(limit, len(items)):
        for label in LABELS:
            if queues[label] and len(spread) < limit:
                spread.append(queues[label].pop(0))
    return spread


# --- backends


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingConfig:
    reasoning_effort: str
    temperature: float
    top_p: float
    max_new_tokens: int


class HFBackend:
    """transformers generate on one GPU, rendering each episode with the harmony template. The prompt is prefilled
    in chunks of ``prefill_chunk``, so eager attention's score matrix holds batch x chunk x length cells; episodes
    are batched by prompt length under ``max_batch_cells`` of them. Each call decodes at most ``decode_segment``
    tokens and an unfinished turn continues from its own tokens next round: generate keeps decoding a finished row
    until the batch's longest one stops, so a short segment bounds that waste."""

    def __init__(
        self,
        model: str,
        *,
        attn_implementation: str,
        max_batch_size: int,
        max_batch_cells: float,
        prefill_chunk: int,
        decode_segment: int,
        device: str,
    ) -> None:
        import torch  # noqa: PLC0415 - the openai backend and the CPU tests run without torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        from scripts.proactive_workspace.gqa_attention import register_eager_gqa  # noqa: PLC0415

        register_eager_gqa()

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device, attn_implementation=attn_implementation
        ).eval()
        self.template = HARMONY_TEMPLATE.read_text()
        self.stop_ids = [self.tokenizer.convert_tokens_to_ids(token) for token in STOP_TOKENS]
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.stop_ids[0]
        self.max_batch_size = max_batch_size
        self.prefill_chunk = prefill_chunk
        self.max_batch_cells = max_batch_cells
        self.device = device
        self.rendered_once = False
        self.decode_segment = decode_segment
        self.partial: dict[int, list[int]] = {}

    def render(self, episode: Episode, sampling: SamplingConfig) -> str:
        rendered = self.tokenizer.apply_chat_template(
            episode.messages,
            tools=episode.tools,
            chat_template=self.template,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=sampling.reasoning_effort,
        )
        # The template stamps the host clock; the scenario's date makes a rerun on another day render the same prompt.
        return CURRENT_DATE_RE.sub(f"Current date: {episode.scenario['today']}", rendered, count=1)

    def step(
        self, episodes: Sequence[Episode], sampling: SamplingConfig, seed: int
    ) -> list[tuple[AssistantTurn | None, int]]:
        """One segment for each episode: its finished turn, or ``None`` while the turn is still being decoded."""
        rendered = [self.render(e, sampling) for e in episodes]
        if not self.rendered_once:
            print(f"first prompt:\n{rendered[0]}", flush=True)
            self.rendered_once = True
        prompts = [
            self.tokenizer(text, add_special_tokens=False)["input_ids"] + self.partial.get(id(episode), [])
            for text, episode in zip(rendered, episodes, strict=True)
        ]
        order = sorted(range(len(episodes)), key=lambda index: len(prompts[index]))
        results: dict[int, tuple[AssistantTurn | None, int]] = {}
        start = 0
        while start < len(order):
            longest = len(prompts[order[start]])
            size = 1
            while (
                start + size < len(order)
                and size < self.max_batch_size
                and self._cells(size + 1, max(longest, len(prompts[order[start + size]]))) <= self.max_batch_cells
            ):
                longest = max(longest, len(prompts[order[start + size]]))
                size += 1
            batch = order[start : start + size]
            for index, new_tokens in zip(
                batch, self._generate([prompts[i] for i in batch], sampling, seed + start), strict=True
            ):
                results[index] = (self._extend(episodes[index], new_tokens, sampling), len(prompts[index]))
            start += size
        return [results[index] for index in range(len(episodes))]

    def _cells(self, batch: int, length: int) -> int:
        return batch * length * min(length, self.prefill_chunk)

    def _extend(self, episode: Episode, new_tokens: list[int], sampling: SamplingConfig) -> AssistantTurn | None:
        """Add a segment to the episode's turn; the parsed turn once it stops or reaches ``max_new_tokens``."""
        tokens = (self.partial.pop(id(episode), []) + new_tokens)[: sampling.max_new_tokens]
        if (tokens and tokens[-1] in self.stop_ids) or len(tokens) >= sampling.max_new_tokens:
            text = self.tokenizer.decode(tokens, skip_special_tokens=False)
            return parse_completion(text, TOOL_NAMES, completion_tokens=len(tokens))
        self.partial[id(episode)] = tokens
        return None

    def _generate(self, prompts: Sequence[list[int]], sampling: SamplingConfig, seed: int) -> list[list[int]]:
        torch = self.torch
        width = max(len(p) for p in prompts)
        input_ids = torch.tensor([[self.pad_id] * (width - len(p)) + p for p in prompts], device=self.device)
        attention_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        torch.manual_seed(seed)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=min(self.decode_segment, sampling.max_new_tokens),
                do_sample=sampling.temperature > 0,
                temperature=sampling.temperature if sampling.temperature > 0 else None,
                top_p=sampling.top_p,
                eos_token_id=self.stop_ids,
                pad_token_id=self.pad_id,
                prefill_chunk_size=self.prefill_chunk,
            )
        steps = output.shape[1] - width
        seconds = time.perf_counter() - started
        print(
            f"  generate: batch {len(prompts)}, prompt {width}, {steps} steps, {seconds:.1f}s, "
            f"{1000 * seconds / max(steps, 1):.0f} ms/step",
            flush=True,
        )
        segments = []
        for row in output[:, width:].tolist():
            stop = next((i for i, token in enumerate(row) if token in self.stop_ids), None)
            segments.append(row if stop is None else row[: stop + 1])
        return segments


class OpenAIBackend:
    """An OpenAI-compatible chat server that parses gpt-oss tool calls itself: vLLM with gpt_oss_text, or a hosted API
    such as OpenRouter (``api_key`` as a bearer token, ``extra_body`` for provider routing and reasoning effort).
    ``reasoning_field`` names where an earlier turn's analysis goes back: ``content``, which Halo's harmony template
    renders as the analysis channel, or ``reasoning``, which native harmony servers read."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        concurrency: int,
        api_key: str | None = None,
        extra_body: dict[str, Any] | None = None,
        reasoning_field: str = "content",
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.concurrency = concurrency
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.extra_body = extra_body or {}
        self.reasoning_field = reasoning_field
        self.served_by: Counter[str] = Counter()
        # Per general-panel item: why the reply ended and the tail of its reasoning, for reading a failed item.
        self.panel_endings: dict[str, dict[str, Any]] = {}

    def _messages(self, episode: Episode) -> list[dict[str, Any]]:
        if self.reasoning_field == "content":
            return episode.messages
        return [
            {**m, "content": None, self.reasoning_field: m["content"]} if m.get("tool_calls") else m
            for m in episode.messages
        ]

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        sampling: SamplingConfig,
        seed: int,
    ) -> dict[str, Any]:
        """One chat completion: the server's reply, its provider counted in ``served_by``."""
        body = {
            "model": self.model,
            "messages": list(messages),
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_new_tokens,
            "seed": seed,
            "chat_template_kwargs": {"reasoning_effort": sampling.reasoning_effort},
            **({"tools": list(tools)} if tools else {}),
            **self.extra_body,
        }
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=self.headers)
        for attempt in range(REQUEST_ATTEMPTS):
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    reply = json.loads(response.read())
                break
            except urllib.error.HTTPError as error:
                if error.code != 429 and error.code < 500 or attempt == REQUEST_ATTEMPTS - 1:
                    raise
                time.sleep(2**attempt)
        self.served_by[str(reply.get("provider", "server"))] += 1
        return reply

    def _request(self, episode: Episode, sampling: SamplingConfig, seed: int) -> tuple[AssistantTurn, int]:
        reply = self.complete(self._messages(episode), episode.tools, sampling, seed)
        message = reply["choices"][0]["message"]
        usage = reply.get("usage", {})
        tokens = usage.get("completion_tokens", 0)
        analysis = clean_analysis(message.get("reasoning_content") or message.get("reasoning") or "")
        calls = message.get("tool_calls") or []
        if calls:
            function = calls[0]["function"]
            turn = parse_completion(
                f"to=functions.{function['name']} json{function['arguments']}", TOOL_NAMES, completion_tokens=tokens
            )
            return AssistantTurn(
                analysis=analysis, tool_name=turn.tool_name, tool_args=turn.tool_args, final=None,
                completion_tokens=tokens, malformed=turn.malformed,
            ), usage.get("prompt_tokens", 0)  # fmt: skip
        content = clean_reply(message["content"]) if message.get("content") else message.get("content")
        return AssistantTurn(
            analysis=analysis, tool_name=None, tool_args=None, final=content, completion_tokens=tokens
        ), usage.get("prompt_tokens", 0)

    def complete_panel(
        self, items: Sequence[Mapping[str, Any]], sampling: SamplingConfig, seed: int
    ) -> list[tuple[str | None, dict[str, Any] | None, str | None]]:
        """Each general-panel item's first tool call (name, arguments) and reply text."""

        def answer(item: Mapping[str, Any]) -> tuple[str | None, dict[str, Any] | None, str | None]:
            choice = self.complete(item["messages"], item["tools"], sampling, seed)["choices"][0]
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            self.panel_endings[item["id"]] = {
                "finish_reason": choice.get("finish_reason"),
                "reasoning_chars": len(reasoning),
                "reasoning_tail": reasoning[-400:],
            }
            calls = message.get("tool_calls") or []
            if not calls:
                return None, None, message.get("content")
            function = calls[0]["function"]
            return function["name"], coerce_arguments(function["arguments"] or "{}"), message.get("content")

        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(answer, items))

    def step(
        self, episodes: Sequence[Episode], sampling: SamplingConfig, seed: int
    ) -> list[tuple[AssistantTurn, int]]:
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(lambda e: self._request(e, sampling, seed + e.seed * 1_000_003 + e.turns), episodes))


# --- the run


def play(
    episodes: Sequence[Episode],
    step: Callable[[Sequence[Episode], SamplingConfig, int], list[tuple[AssistantTurn | None, int]]],
    sampling: SamplingConfig,
    *,
    seed: int,
    on_round: Callable[[int], None] | None = None,
) -> None:
    """Advance every episode one turn (or one decode segment of it) per round until all are done."""
    round_index = 0
    while active := [e for e in episodes if not e.done]:
        for episode, (turn, prompt_tokens) in zip(
            active, step(active, sampling, seed * 1_000_003 + round_index * 7919), strict=True
        ):
            if turn is not None:
                episode.apply(turn, prompt_tokens=prompt_tokens)
        round_index += 1
        if on_round:
            on_round(round_index)


def rewind_to_decision(episode: Episode) -> Episode:
    branch = Episode(episode.scenario, seed=episode.seed, max_turns=episode.max_turns)
    for message in episode.messages[2:]:
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls")
        if not calls or calls[0]["function"]["name"] not in READ_TOOLS:
            break
        function = calls[0]["function"]
        branch.apply(
            AssistantTurn(
                analysis=message["content"],
                tool_name=function["name"],
                tool_args=json.loads(function["arguments"]),
                final=None,
                completion_tokens=0,
            )
        )
    return branch


def build_report(
    grades: Sequence[dict[str, Any]], seeds: Sequence[int], *, config: dict[str, Any], seconds: float
) -> dict[str, Any]:
    episodes = len(grades)
    tokens = sum(g["completion_tokens"] for g in grades)
    return {
        "config": config,
        "metrics": aggregate(grades),
        "metrics_by_seed": {str(seed): aggregate([g for g in grades if g["seed"] == seed]) for seed in seeds},
        "throughput": {
            "seconds": round(seconds, 1),
            "episodes": episodes,
            "seconds_per_episode": round(seconds / episodes, 2) if episodes else None,
            "completion_tokens": tokens,
            "prompt_tokens": sum(g["prompt_tokens"] for g in grades),
            "completion_tokens_per_second": round(tokens / seconds, 1) if seconds else None,
        },
        "grades": list(grades),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--items", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--limit", type=int, help="play only this many items, spread across labels")
    parser.add_argument("--backend", choices=("hf", "openai"), default="hf")
    parser.add_argument("--reasoning_effort", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="per assistant turn")
    parser.add_argument("--max_turns", type=int, default=12)
    parser.add_argument(
        "--attn_implementation",
        default="eager_gqa",
        help="must carry gpt-oss sinks: eager_gqa, eager or flex_attention",
    )
    parser.add_argument("--max_batch_size", type=int, default=160)
    parser.add_argument("--max_batch_cells", type=float, default=6e7, help="bound on batch x chunk x prompt length")
    parser.add_argument("--prefill_chunk", type=int, default=256)
    parser.add_argument("--decode_segment", type=int, default=256, help="most tokens one generate call decodes")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--api_key_env", help="environment variable holding the openai backend's bearer key")
    parser.add_argument("--extra_body", type=json.loads, default={}, help="JSON merged into each openai request")
    parser.add_argument("--reasoning_field", choices=("content", "reasoning"), default="content")
    parser.add_argument(
        "--general_panel", help="general_panel.py items (JSONL, or <hf dataset>:<file>) to score too; openai backend"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired_with", type=Path, help="an earlier --out of the same items and seeds")
    parser.add_argument("--transcripts", action="store_true", help="also write each episode's messages as it finishes")
    parser.add_argument(
        "--branches",
        type=int,
        default=0,
        help="also rewind each episode to its first decision and play it on this many times (offline-GRPO groups)",
    )
    parser.add_argument(
        "--hint", action="store_true", help="append each scenario's gold hint to its request (rollouts)"
    )
    args = parser.parse_args(argv)

    seeds = [int(seed) for seed in args.seeds.split(",")]
    items = load_items(args.items)
    if args.limit:
        items = take_spread(items, args.limit)
    sampling = SamplingConfig(
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )
    if args.backend == "hf":
        backend: HFBackend | OpenAIBackend = HFBackend(
            args.model,
            attn_implementation=args.attn_implementation,
            max_batch_size=args.max_batch_size,
            max_batch_cells=args.max_batch_cells,
            prefill_chunk=args.prefill_chunk,
            decode_segment=args.decode_segment,
            device=args.device,
        )
    else:
        backend = OpenAIBackend(
            args.base_url,
            args.model,
            concurrency=args.concurrency,
            api_key=os.environ[args.api_key_env] if args.api_key_env else None,
            extra_body=args.extra_body,
            reasoning_field=args.reasoning_field,
        )
    episodes = [
        Episode(materialize(item, seed), seed=seed, max_turns=args.max_turns, hint=args.hint)
        for seed in seeds
        for item in items
    ]
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["items_count"] = len(items)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    transcripts = args.out.with_suffix(".transcripts.jsonl")
    if args.transcripts:
        transcripts.write_text("")
    written: set[int] = set()

    def on_round(round_index: int) -> None:
        finished = [e for e in episodes if e.done]
        if args.transcripts:
            with transcripts.open("a") as handle:
                for episode in finished:
                    if id(episode) not in written:
                        written.add(id(episode))
                        record = {"id": episode.scenario["id"], "seed": episode.seed, "messages": episode.messages}
                        handle.write(json.dumps(record) + "\n")
        elapsed = time.perf_counter() - started
        print(f"round {round_index}: {len(finished)}/{len(episodes)} episodes done, {elapsed:.0f}s", flush=True)
        partial = build_report([grade_episode(e) for e in finished], seeds, config=config, seconds=elapsed)
        args.out.write_text(json.dumps({**partial, "partial": True}, indent=1))

    play(episodes, backend.step, sampling, seed=seeds[0], on_round=on_round)
    report = build_report(
        [grade_episode(e) for e in episodes], seeds, config=config, seconds=time.perf_counter() - started
    )
    if args.branches:
        with args.out.with_suffix(".branches.jsonl").open("w") as handle:
            for branch in range(1, args.branches + 1):
                rewound = [rewind_to_decision(e) for e in episodes]
                prompts = [len(e.messages) for e in rewound]
                play(rewound, backend.step, sampling, seed=seeds[0] + branch)
                for episode, prompt_messages in zip(rewound, prompts, strict=True):
                    record = {
                        "branch": branch,
                        "prompt_messages": prompt_messages,
                        "messages": episode.messages,
                        "grade": grade_episode(episode),
                    }
                    handle.write(json.dumps(record) + "\n")
                print(f"branch {branch}/{args.branches} played", flush=True)
    if args.paired_with:
        report["comparison"] = compare_runs(json.loads(args.paired_with.read_text())["grades"], report["grades"])
    if args.general_panel:
        if not isinstance(backend, OpenAIBackend):
            raise SystemExit("--general_panel needs --backend openai")
        panel = load_panel(args.general_panel)
        report["general_panel"] = run_panel(panel, lambda items: backend.complete_panel(items, sampling, seeds[0]))
        report["general_panel"]["endings"] = backend.panel_endings
        print(json.dumps({k: report["general_panel"][k] for k in ("items", "accuracy", "accuracy_by_kind")}))
    if isinstance(backend, OpenAIBackend):
        report["served_by"] = dict(backend.served_by)
    args.out.write_text(json.dumps(report, indent=1))
    metrics = report["metrics"]
    print(json.dumps({k: metrics[k] for k in ("items", "success", "success_by_label", "speak_silence")}, indent=1))
    print(json.dumps(report["throughput"]))


if __name__ == "__main__":
    main()
