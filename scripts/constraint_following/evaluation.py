"""Scoring answers against their tasks: IFEval's prompt-level and instruction-level accuracy, strict and loose, per
answer file and per constraint kind; the constraint reward for GRPO; the mean faithfulness of the answers a judge
scored (``faithfulness.py``); and over several answers per prompt, pass@k and the prompts a later model solves or
stops solving (learned / forgotten), which shows forgetting (Endogenous Forgetting in RL Post-Training,
arXiv 2611.35529)."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scripts.constraint_following.tasks import Task

METRICS = ("prompt_strict", "prompt_loose", "instruction_strict", "instruction_loose")
TRANSITIONS = ("learned", "forgotten", "stable_solved", "stable_unsolved")
# A prompt counts as solved when at least this share of its answers pass.
SOLVED_PASS_RATE = 0.5


@dataclass(frozen=True, kw_only=True)
class TaskScore:
    task_id: str
    verb: str
    kinds: tuple[str, ...]
    strict: tuple[bool, ...]
    loose: tuple[bool, ...]
    faithfulness: float | None = None
    answered: bool = True


def score_response(task: Task, response: str | None, faithfulness: float | None = None) -> TaskScore:
    """Each constraint checked strictly and loosely; a missing response fails every constraint. ``faithfulness`` is the
    judge's score in [0, 1] for this response, ``None`` where it has none."""
    kinds = tuple(constraint.kind for constraint in task.constraints)
    if response is None:
        failed = (False,) * len(kinds)
        return TaskScore(
            task_id=task.task_id, verb=task.verb, kinds=kinds, strict=failed, loose=failed, answered=False
        )
    return TaskScore(
        task_id=task.task_id,
        verb=task.verb,
        kinds=kinds,
        strict=tuple(constraint.is_satisfied(response, task.document) for constraint in task.constraints),
        loose=tuple(constraint.is_satisfied_loosely(response, task.document) for constraint in task.constraints),
        faithfulness=faithfulness,
    )


def constraint_reward(task: Task, response: str) -> float:
    """The fraction of the task's constraints the response meets strictly."""
    return sum(constraint.is_satisfied(response, task.document) for constraint in task.constraints) / len(
        task.constraints
    )


def summarize(scores: Sequence[TaskScore]) -> dict[str, float | None]:
    instructions = sum(len(score.kinds) for score in scores)
    judged = [score.faithfulness for score in scores if score.faithfulness is not None]
    return {
        "prompt_strict": sum(all(score.strict) for score in scores) / len(scores),
        "prompt_loose": sum(all(score.loose) for score in scores) / len(scores),
        "instruction_strict": sum(sum(score.strict) for score in scores) / instructions,
        "instruction_loose": sum(sum(score.loose) for score in scores) / instructions,
        "faithfulness": statistics.fmean(judged) if judged else None,
    }


def accuracy_by_kind(scores: Sequence[TaskScore]) -> dict[str, tuple[int, float, float]]:
    """Per constraint kind: how many instructions, and their strict and loose accuracy."""
    outcomes: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for score in scores:
        for kind, strict, loose in zip(score.kinds, score.strict, score.loose, strict=True):
            outcomes[kind].append((strict, loose))
    return {
        kind: (len(pairs), sum(s for s, _ in pairs) / len(pairs), sum(loose for _, loose in pairs) / len(pairs))
        for kind, pairs in sorted(outcomes.items())
    }


def format_table(runs: Mapping[str, Sequence[TaskScore]], *, by_kind: bool = False) -> str:
    """One row per run (an answer file, e.g. one seed), a mean ± standard deviation row over several runs, and the
    per-kind accuracy of all runs pooled when ``by_kind``."""
    width = max(len(name) for name in [*runs, "mean ± sd"])
    header = f"{'run':<{width}}  {'tasks':>5}  {'missing':>7}  " + "  ".join(f"{m:>18}" for m in METRICS)
    lines = [header + f"  {'faithfulness':>12}", "-" * (len(header) + 14)]
    summaries = {name: summarize(scores) for name, scores in runs.items()}
    for name, scores in runs.items():
        summary = summaries[name]
        missing = sum(not score.answered for score in scores)
        faithfulness = "n/a" if summary["faithfulness"] is None else f"{summary['faithfulness']:.3f}"
        cells = "  ".join(f"{100 * summary[metric]:>18.1f}" for metric in METRICS)
        lines.append(f"{name:<{width}}  {len(scores):>5}  {missing:>7}  {cells}  {faithfulness:>12}")
    if len(runs) > 1:
        cells = "  ".join(
            f"{100 * statistics.fmean(s[m] for s in summaries.values()):>11.1f} ± "
            f"{100 * statistics.stdev(s[m] for s in summaries.values()):>4.1f}"
            for m in METRICS
        )
        lines.append(f"{'mean ± sd':<{width}}  {'':>5}  {'':>7}  {cells}")
    if by_kind:
        lines += ["", f"{'constraint kind':<22}  {'n':>5}  {'strict':>7}  {'loose':>7}"]
        pooled = [score for scores in runs.values() for score in scores]
        for kind, (count, strict, loose) in accuracy_by_kind(pooled).items():
            lines.append(f"{kind:<22}  {count:>5}  {100 * strict:>7.1f}  {100 * loose:>7.1f}")
    return "\n".join(lines)


def prompt_passes(score: TaskScore) -> bool:
    """Every rule met strictly and, where the answer was judged, judged fully faithful."""
    return all(score.strict) and score.faithfulness in (None, 1.0)


def pass_at_k(samples: int, passed: int, k: int) -> float:
    """The unbiased estimate (Chen et al., 2021) of the chance that at least one of ``k`` answers drawn without
    replacement from ``samples``, of which ``passed`` pass, passes. Raises when ``k`` exceeds ``samples``."""
    if k > samples:
        raise ValueError(f"pass@{k} needs at least {k} answers per prompt, got {samples}")
    if samples - passed < k:
        return 1.0
    return 1.0 - math.comb(samples - passed, k) / math.comb(samples, k)


def pass_counts(runs: Sequence[Sequence[TaskScore]]) -> dict[str, tuple[int, int]]:
    """Per task, ``(answers, passing answers)`` over ``runs``, one score list per sample index."""
    counts: dict[str, tuple[int, int]] = {}
    for scores in runs:
        for score in scores:
            total, passed = counts.get(score.task_id, (0, 0))
            counts[score.task_id] = (total + 1, passed + prompt_passes(score))
    return counts


def transitions(before: Mapping[str, tuple[int, int]], after: Mapping[str, tuple[int, int]]) -> dict[str, int]:
    """How many prompts of ``before`` each model solves (pass rate at least ``SOLVED_PASS_RATE``) in each state."""
    outcome = dict.fromkeys(TRANSITIONS, 0)
    for task_id, (total, passed) in before.items():
        was = passed / total >= SOLVED_PASS_RATE
        now = after[task_id][1] / after[task_id][0] >= SOLVED_PASS_RATE
        key = {(False, True): "learned", (True, False): "forgotten", (True, True): "stable_solved"}.get(
            (was, now), "stable_unsolved"
        )
        outcome[key] += 1
    return outcome


def build_report(
    models: Mapping[str, Sequence[Sequence[TaskScore]]], *, ks: Sequence[int], compare: Sequence[tuple[str, str]]
) -> dict[str, object]:
    """Per model (its answers as one score list per sample index): each metric's mean and standard deviation over the
    sample indices, the mean faithfulness and mean pass@k over prompts; per compared pair, the prompt transitions."""
    report: dict[str, object] = {"models": {}, "transitions": {}}
    counts = {name: pass_counts(runs) for name, runs in models.items()}
    for name, runs in models.items():
        summaries = [summarize(scores) for scores in runs]
        judged = [summary["faithfulness"] for summary in summaries if summary["faithfulness"] is not None]
        entry = {
            metric: (
                statistics.fmean(summary[metric] for summary in summaries),
                statistics.stdev(summary[metric] for summary in summaries) if len(summaries) > 1 else 0.0,
            )
            for metric in METRICS
        }
        entry["faithfulness"] = statistics.fmean(judged) if judged else None
        for k in ks:
            entry[f"pass@{k}"] = statistics.fmean(pass_at_k(n, c, k) for n, c in counts[name].values())
        entry["samples"] = len(runs)
        report["models"][name] = entry
    for before, after in compare:
        report["transitions"][f"{before}->{after}"] = transitions(counts[before], counts[after])
    return report


def format_report(report: Mapping[str, object]) -> str:
    models = report["models"]
    pass_keys = [key for key in next(iter(models.values())) if key.startswith("pass@")]
    width = max(len(name) for name in models)
    header = f"{'model':<{width}}  {'n':>3}  " + "  ".join(f"{m:>18}" for m in METRICS)
    header += f"  {'faithful':>8}  " + "  ".join(f"{key:>7}" for key in pass_keys)
    lines = [header, "-" * len(header)]
    for name, entry in models.items():
        cells = "  ".join(f"{100 * entry[m][0]:>11.1f} ± {100 * entry[m][1]:>4.1f}" for m in METRICS)
        faithful = "n/a" if entry["faithfulness"] is None else f"{entry['faithfulness']:.3f}"
        passes = "  ".join(f"{100 * entry[key]:>7.1f}" for key in pass_keys)
        lines.append(f"{name:<{width}}  {entry['samples']:>3}  {cells}  {faithful:>8}  {passes}")
    for pair, counts in report["transitions"].items():
        lines.append(f"{pair}: " + ", ".join(f"{key} {value}" for key, value in counts.items()))
    return "\n".join(lines)
