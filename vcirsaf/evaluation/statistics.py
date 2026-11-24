"""Exact sign tests, with the sidedness stated explicitly.

An earlier audit found that the Real-IAD sign tests were one-sided
(p = sum over k >= wins of C(n,k) / 2^n) while the manuscript described a
two-sided test elsewhere, and never labelled which test was used where. A
one-sided p of 0.000244 is exactly half of the two-sided 0.000488, so the
distinction changes a reported number. Both are computed here and named, so a
reader never has to infer the sidedness from the magnitude of the p-value.
"""
from __future__ import annotations

from math import comb


def sign_test_one_sided(wins: int, total: int) -> float:
    """P(wins or more categories positive) under a fair coin (directional)."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= wins <= total:
        raise ValueError(f"wins must be in [0, {total}], got {wins}")
    return float(sum(comb(total, k) for k in range(wins, total + 1)) / 2 ** total)


def sign_test_two_sided(wins: int, total: int) -> float:
    """Two-sided exact sign test: 2 * min(tail, 1 - tail), capped at 1."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= wins <= total:
        raise ValueError(f"wins must be in [0, {total}], got {wins}")
    tail = sum(comb(total, k) for k in range(wins, total + 1)) / 2 ** total
    return float(min(1.0, 2.0 * min(tail, 1.0 - tail)))


def sign_test_both(wins: int, total: int) -> dict[str, float]:
    """Both sidednesses, for a report that must state which one it used."""
    return {
        "one_sided_p": sign_test_one_sided(wins, total),
        "two_sided_p": sign_test_two_sided(wins, total),
        "wins": int(wins),
        "n_categories": int(total),
    }
