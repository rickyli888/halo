"""Contamination check: exact and n-gram overlap between training rows and eval prompts."""

import pytest

from scripts.proactive_workspace.contamination import check

SHARED = "please move the quarterly budget review with the finance team to next thursday afternoon at three"


def _row(request: str, reply: str = "Done.") -> dict:
    return {"messages": [{"role": "user", "content": request}, {"role": "assistant", "content": reply}]}


def test_check_finds_exact_and_near_duplicates_but_not_unrelated_prompts():
    rows = [_row(SHARED), _row("Add milk to my list.", reply=f"Noted: {SHARED} and more")]
    report = check(
        rows,
        {
            "same": SHARED.upper(),
            "near": f"{SHARED} please",
            "other": "What is on my calendar for the whole of next week please?",
        },
    )
    assert report["exact_matches"] == ["same"]
    assert report["near_duplicates"] == ["near", "same"]
    assert "other" not in report["any_13gram_in_rows"]


def test_check_counts_a_reply_only_overlap_in_rows_not_requests():
    report = check([_row("Hi.", reply=SHARED)], {"echo": SHARED})
    assert report["near_duplicates"] == []
    assert report["any_13gram_in_rows"] == ["echo"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
