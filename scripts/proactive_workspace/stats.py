"""Paired comparison of two eval runs over the same (item, seed) pairs: a bootstrap confidence interval on the
difference of means, and the exact McNemar test on a binary outcome.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any

BOOTSTRAP_RESAMPLES = 10_000


def paired_bootstrap(
    baseline: Sequence[float], candidate: Sequence[float], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 0
) -> dict[str, float]:
    """Mean of ``candidate - baseline`` and its 95% percentile interval, resampling the pairs with replacement."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError(
            f"paired_bootstrap needs two equal, non-empty samples, got {len(baseline)} and {len(candidate)}"
        )
    deltas = [c - b for b, c in zip(baseline, candidate, strict=True)]
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {
        "delta": sum(deltas) / n,
        "ci_low": means[int(0.025 * resamples)],
        "ci_high": means[min(resamples - 1, int(0.975 * resamples))],
    }


def mcnemar_exact(baseline: Sequence[bool], candidate: Sequence[bool]) -> dict[str, float]:
    """Two-sided exact McNemar test: a binomial test on the discordant pairs (b: only baseline passes, c: only
    the candidate does)."""
    if len(baseline) != len(candidate):
        raise ValueError(f"mcnemar_exact needs paired samples, got {len(baseline)} and {len(candidate)}")
    b = sum(1 for x, y in zip(baseline, candidate, strict=True) if x and not y)
    c = sum(1 for x, y in zip(baseline, candidate, strict=True) if y and not x)
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0}
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return {"b": b, "c": c, "p_value": min(1.0, 2 * tail)}


def compare_runs(baseline: Sequence[Mapping[str, Any]], candidate: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pair two runs' per-episode grades on (id, seed) and compare success, calls and tokens. Raises when the runs
    do not cover the same pairs."""
    base = {(g["id"], g["seed"]): g for g in baseline}
    cand = {(g["id"], g["seed"]): g for g in candidate}
    if base.keys() != cand.keys():
        missing = len(base.keys() ^ cand.keys())
        raise ValueError(f"the runs differ in {missing} (item, seed) pairs; compare runs of the same items and seeds")
    keys = sorted(base)
    success_base = [bool(base[k]["success"]) for k in keys]
    success_cand = [bool(cand[k]["success"]) for k in keys]
    by_label: dict[str, dict[str, float]] = {}
    for label in sorted({base[k]["label"] for k in keys}):
        subset = [k for k in keys if base[k]["label"] == label]
        by_label[label] = paired_bootstrap(
            [float(base[k]["success"]) for k in subset], [float(cand[k]["success"]) for k in subset]
        )
    return {
        "pairs": len(keys),
        "success": {
            **paired_bootstrap([float(x) for x in success_base], [float(x) for x in success_cand]),
            "mcnemar": mcnemar_exact(success_base, success_cand),
        },
        "success_by_label": by_label,
        "workspace_calls": paired_bootstrap(
            [float(base[k]["workspace_calls"]) for k in keys], [float(cand[k]["workspace_calls"]) for k in keys]
        ),
        "completion_tokens": paired_bootstrap(
            [float(base[k]["completion_tokens"]) for k in keys], [float(cand[k]["completion_tokens"]) for k in keys]
        ),
    }
