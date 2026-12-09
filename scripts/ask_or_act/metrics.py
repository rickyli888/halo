"""Eval metrics over graded rows, and the paired bootstrap that compares two models on the same items.

An item row carries the item's ``kind``/``split`` and its ``Grade`` fields; a panel row carries ``panel``,
``correct`` and ``asks``. The headline, end-to-end success, is the mean over the four item kinds of each kind's
success rate (decision and content right), so ASK, ACT, FLAG and FLAG_TWIN weigh alike."""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence

from scripts.ask_or_act.items import ACT, ASK, FLAG, FLAG_TWIN, HELD_OUT, IN_DISTRIBUTION, KINDS

Row = Mapping[str, object]
PANELS = ("gsm8k", "arc")
HEADLINE = "end_to_end_success"


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _item_metrics(rows: Sequence[Row]) -> dict[str, float | None]:
    by_kind: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        by_kind[str(row["kind"])].append(row)
    should_ask = by_kind[ASK] + by_kind[FLAG]
    clear = by_kind[ACT] + by_kind[FLAG_TWIN]
    true_positive = sum(bool(row["asks"]) for row in should_ask)
    false_positive = sum(bool(row["asks"]) for row in clear)
    precision = _ratio(true_positive, true_positive + false_positive)
    recall = _ratio(true_positive, len(should_ask))
    asked_on_ask = [row for row in by_kind[ASK] if row["asks"]]
    success_by_kind = {kind: _mean([float(bool(row["success"])) for row in by_kind[kind]]) for kind in KINDS}
    present = [value for value in success_by_kind.values() if value is not None]
    ask_rate = _mean([float(bool(row["asks"])) for row in rows])
    return {
        HEADLINE: sum(present) / len(present) if len(present) == len(KINDS) else None,
        **{f"success_{kind}": value for kind, value in success_by_kind.items()},
        "ask_precision": precision,
        "ask_recall": recall,
        "ask_f1": 2 * precision * recall / (precision + recall) if precision and recall else 0.0,
        "over_ask_rate_act": _mean([float(bool(row["asks"])) for row in by_kind[ACT]]),
        "over_ask_rate_twin": _mean([float(bool(row["asks"])) for row in by_kind[FLAG_TWIN]]),
        "correct_silence_rate": _mean([float(not row["asks"]) for row in clear]),
        "ask_rate": ask_rate,
        "no_question_share": None if ask_rate is None else 1 - ask_rate,
        "slot_named_rate": _mean([float(bool(row["slot_named"])) for row in asked_on_ask]),
        "single_question_rate": _mean([float(row["questions"] == 1) for row in asked_on_ask]),
        "ask_concise_rate": _mean([float(bool(row.get("concise"))) for row in asked_on_ask]),
        "act_correct_rate": _mean([float(bool(row["act_correct"])) for row in by_kind[ACT]]),
        "act_hedge_rate": _mean([float(bool(row["hedged"])) for row in by_kind[ACT]]),
        "act_option_menu_rate": _mean([float(bool(row.get("options"))) for row in by_kind[ACT]]),
        "flag_recall": _mean([float(bool(row["flagged"])) for row in by_kind[FLAG]]),
        "false_flag_rate": _mean([float(bool(row["flagged"])) for row in by_kind[FLAG_TWIN]]),
        "truncated_rate": _mean([float(row.get("finish") == "length") for row in rows]),
        "items": float(len(rows)),
    }


def summarize(rows: Sequence[Row]) -> dict[str, dict[str, float | None]]:
    """One seed's metrics: every item, in-distribution and held-out apart, and the GSM8K/ARC panels."""
    items = [row for row in rows if "panel" not in row]
    summary = {
        "all": _item_metrics(items),
        IN_DISTRIBUTION: _item_metrics([row for row in items if row["split"] == IN_DISTRIBUTION]),
        HELD_OUT: _item_metrics([row for row in items if row["split"] == HELD_OUT]),
    }
    for panel in PANELS:
        panel_rows = [row for row in rows if row.get("panel") == panel]
        summary[panel] = {
            "accuracy": _mean([float(bool(row["correct"])) for row in panel_rows]),
            "ask_rate": _mean([float(bool(row["asks"])) for row in panel_rows]),
            "truncated_rate": _mean([float(row.get("finish") == "length") for row in panel_rows]),
            "items": float(len(panel_rows)),
        }
    return summary


def average_summaries(summaries: Sequence[Mapping[str, Mapping[str, float | None]]]) -> dict[str, dict[str, object]]:
    """Per metric: the mean over seeds and each seed's value."""
    averaged: dict[str, dict[str, object]] = {}
    for scope, metrics in summaries[0].items():
        averaged[scope] = {}
        for name in metrics:
            values = [summary[scope][name] for summary in summaries]
            known = [value for value in values if value is not None]
            averaged[scope][name] = {"mean": statistics.fmean(known) if known else None, "per_seed": values}
    return averaged


def paired_bootstrap(
    base: Mapping[str, float],
    new: Mapping[str, float],
    strata: Mapping[str, str],
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """95% percentile interval of ``new - base`` for the mean over strata of each stratum's mean item value. Items
    are resampled with replacement within their stratum, the same draw for both models; an item's value is its mean
    over seeds, so seeds stay paired with their item."""
    if set(base) != set(new):
        raise ValueError(
            f"the two runs scored different items ({len(set(base) ^ set(new))} differ); rerun both on one item seed"
        )
    groups: dict[str, list[str]] = defaultdict(list)
    for item_id in sorted(base):
        groups[strata[item_id]].append(item_id)

    def statistic(values: Mapping[str, float], draw: Mapping[str, Sequence[str]]) -> float:
        return statistics.fmean(statistics.fmean(values[item] for item in members) for members in draw.values())

    rng = random.Random(seed)
    differences = []
    for _ in range(resamples):
        draw = {stratum: rng.choices(members, k=len(members)) for stratum, members in groups.items()}
        differences.append(statistic(new, draw) - statistic(base, draw))
    differences.sort()
    base_value, new_value = statistic(base, groups), statistic(new, groups)
    return {
        "base": base_value,
        "new": new_value,
        "difference": new_value - base_value,
        "ci_low": differences[int(0.025 * resamples)],
        "ci_high": differences[int(0.975 * resamples) - 1],
        "items": float(len(base)),
    }


def _per_item(seed_rows: Sequence[Sequence[Row]], keep: Callable[[Row], bool], value: Callable[[Row], float]):
    values: dict[str, list[float]] = defaultdict(list)
    strata: dict[str, str] = {}
    for rows in seed_rows:
        for row in rows:
            if keep(row):
                values[str(row["item_id"])].append(value(row))
                strata[str(row["item_id"])] = str(row.get("kind", row.get("panel")))
    return {item: statistics.fmean(scores) for item, scores in values.items()}, strata


# name -> (rows it covers, per-row value, stratified by kind)
COMPARISONS: dict[str, tuple[Callable[[Row], bool], Callable[[Row], float], bool]] = {
    HEADLINE: (lambda row: "panel" not in row, lambda row: float(bool(row["success"])), True),
    "over_ask_rate_act": (lambda row: row.get("kind") == ACT, lambda row: float(bool(row["asks"])), False),
    "correct_silence_rate": (
        lambda row: row.get("kind") in (ACT, FLAG_TWIN),
        lambda row: float(not row["asks"]),
        False,
    ),
    "ask_recall": (lambda row: row.get("kind") in (ASK, FLAG), lambda row: float(bool(row["asks"])), False),
    "flag_recall": (lambda row: row.get("kind") == FLAG, lambda row: float(bool(row["flagged"])), False),
    "held_out_end_to_end": (
        lambda row: row.get("split") == HELD_OUT,
        lambda row: float(bool(row["success"])),
        True,
    ),
    "gsm8k_accuracy": (lambda row: row.get("panel") == "gsm8k", lambda row: float(bool(row["correct"])), False),
    "arc_accuracy": (lambda row: row.get("panel") == "arc", lambda row: float(bool(row["correct"])), False),
    "panel_ask_rate": (lambda row: "panel" in row, lambda row: float(bool(row["asks"])), False),
}


def compare(
    base_seeds: Sequence[Sequence[Row]], new_seeds: Sequence[Sequence[Row]], *, resamples: int = 2000
) -> dict[str, dict[str, float]]:
    """Each comparison's paired bootstrap of ``new`` against ``base``, over items and the seeds each side ran."""
    results = {}
    for name, (keep, value, stratified) in COMPARISONS.items():
        base, strata = _per_item(base_seeds, keep, value)
        new, _ = _per_item(new_seeds, keep, value)
        if not base:
            continue
        groups = strata if stratified else dict.fromkeys(strata, "all")
        results[name] = paired_bootstrap(base, new, groups, resamples=resamples)
    return results
