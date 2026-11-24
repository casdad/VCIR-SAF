"""Rank-space helpers.

Every score in this project is compared inside one test batch, so a score only
has to order images, not to be calibrated. The paper's own pipeline never fuses
two score streams -- replacing score weighting by admissions is the point -- so
this module exists for the two places that legitimately need ranks: the
fixed-bank-size ranking sweep, which interpolates a ranking criterion
(alpha * rank(support score) + (1 - alpha) * rank(density)), and the report code
that compares two stored score vectors.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def rank(values) -> np.ndarray:
    """Within-batch rank in (0, 1] (ties averaged)."""
    values = np.asarray(values, dtype=np.float64)
    return rankdata(values) / len(values)


def rank01(values) -> np.ndarray:
    """Within-batch rank rescaled to [0, 1] (ties averaged)."""
    values = np.asarray(values, dtype=np.float64)
    return (rankdata(values) - 1.0) / max(len(values) - 1, 1)


def fuse(first, second, weight: float) -> np.ndarray:
    """(1 - weight) * rank(first) + weight * rank(second)."""
    return (1.0 - weight) * rank(first) + weight * rank(second)
