"""Paired bootstrap and exact McNemar."""

import pytest

from scripts.proactive_workspace.stats import compare_runs, mcnemar_exact, paired_bootstrap


def test_bootstrap_of_a_constant_shift_is_that_shift():
    result = paired_bootstrap([0.0, 1.0, 0.0, 1.0], [1.0, 2.0, 1.0, 2.0], resamples=200)
    assert result == {"delta": 1.0, "ci_low": 1.0, "ci_high": 1.0}


def test_bootstrap_interval_contains_the_mean_delta():
    baseline = [0.0] * 50 + [1.0] * 50
    candidate = [1.0] * 70 + [0.0] * 30
    result = paired_bootstrap(baseline, candidate, resamples=2000)
    assert result["ci_low"] <= result["delta"] <= result["ci_high"]
    assert result["delta"] == pytest.approx(0.2)


def test_bootstrap_refuses_unpaired_samples():
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap([1.0], [1.0, 0.0])


@pytest.mark.parametrize(
    ("baseline", "candidate", "b", "c", "p"),
    [
        ([False] * 5, [True] * 5, 0, 5, 0.0625),
        ([True, True, False, False], [False, False, True, True], 2, 2, 1.0),
        ([True] * 3, [True] * 3, 0, 0, 1.0),
    ],
)
def test_mcnemar_exact(baseline, candidate, b, c, p):
    result = mcnemar_exact(baseline, candidate)
    assert (result["b"], result["c"]) == (b, c)
    assert result["p_value"] == pytest.approx(p)


def grade(item: str, seed: int, success: bool, label: str = "ACT") -> dict:
    return {"id": item, "seed": seed, "label": label, "success": success, "workspace_calls": 2, "completion_tokens": 9}


def test_compare_runs_pairs_on_item_and_seed():
    base = [grade("a", 0, False), grade("a", 1, True)]
    cand = [grade("a", 1, True), grade("a", 0, True)]
    result = compare_runs(base, cand)
    assert result["pairs"] == 2
    assert result["success"]["delta"] == 0.5
    assert result["success"]["mcnemar"]["c"] == 1


def test_compare_runs_refuses_different_items():
    with pytest.raises(ValueError, match="differ"):
        compare_runs([grade("a", 0, True)], [grade("b", 0, True)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
