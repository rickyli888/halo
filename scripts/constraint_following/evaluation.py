"""Scoring answers against their tasks: IFEval's prompt-level and instruction-level accuracy, strict and loose, per
answer file and per constraint kind; the constraint reward for GRPO; and the faithfulness judge's seat, scored as
missing until a judge is passed."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from scripts.constraint_following.tasks import Task

# document, response -> a faithfulness score in [0, 1], or None where the judge gives no verdict.
FaithfulnessJudge = Callable[[str, str], float | None]
METRICS = ("prompt_strict", "prompt_loose", "instruction_strict", "instruction_loose")


@dataclass(frozen=True, kw_only=True)
class TaskScore:
    task_id: str
    verb: str
    kinds: tuple[str, ...]
    strict: tuple[bool, ...]
    loose: tuple[bool, ...]
    faithfulness: float | None = None
    answered: bool = True


def score_response(task: Task, response: str | None, judge: FaithfulnessJudge | None = None) -> TaskScore:
    """Each constraint checked strictly and loosely; a missing response fails every constraint."""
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
        faithfulness=None if judge is None else judge(task.document, response),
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
