"""Evaluation metrics used in the paper.

AUROC is computed with sklearn's rank-based implementation over the whole batch
(600 panels, 50% defects on the main benchmark), so ties are handled the standard
way. The industrial operating points (AUPRC, recall at a fixed FPR) reuse the
same per-query scores and are reported as retrospective curve points: the
threshold comes from the batch's own normal panels, as stated in the paper.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_auroc(labels, scores) -> float:
    """Image-level AUROC. Labels: 0 normal, 1 defect."""
    labels = np.asarray(labels, dtype=int)
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def logical_auroc(subtype, scores) -> float:
    """LOCO convention: structural anomalies (subtype 2) are dropped."""
    subtype = np.asarray(subtype, dtype=int)
    keep = subtype != 2
    return binary_auroc((subtype[keep] == 1).astype(int), np.asarray(scores)[keep])


def average_precision(labels, scores) -> float:
    """Image-level AUPRC (positive class = defect)."""
    labels = np.asarray(labels, dtype=int)
    return float(average_precision_score(labels, np.asarray(scores, dtype=np.float64)))


def recall_at_fpr(labels, scores, fpr: float) -> float:
    """Recall of defects at the threshold that yields the requested normal FPR.

    The threshold is read off this batch's own normal panels, so this is a
    retrospective operating point (see the paper's section 5.4 and supplement S3).
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    normal = scores[labels == 0]
    defect = scores[labels == 1]
    if normal.size == 0 or defect.size == 0:
        return float("nan")
    if not 0.0 <= fpr <= 1.0:
        raise ValueError("fpr must be in [0, 1]")
    # Choose the largest threshold whose *actual* normal-panel false-positive
    # rate is at most the requested rate. Taking the empirical quantile and then
    # counting ``>=`` can exceed the budget when many normal scores are tied;
    # moving just above the last allowed normal score is tie-safe.
    descending = np.sort(normal)[::-1]
    allowed = int(np.floor(fpr * normal.size))
    if allowed <= 0:
        threshold = np.nextafter(descending[0], np.inf)
    elif allowed >= normal.size:
        threshold = -np.inf
    else:
        threshold = np.nextafter(descending[allowed], np.inf)
    return float((defect >= threshold).mean())


def category_cluster_ci(per_category: dict[str, float], repeats: int = 4000,
                        seed: int = 20261117,
                        rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Bootstrap the mean delta by resampling *categories* (the paper's unit).

    Episode-level wins are not independent replicates -- different seeds share
    the same test batch of a class -- so every interval in the paper comes from
    this category-level bootstrap with 4000 draws.
    """
    categories = sorted(per_category)
    values = np.asarray([per_category[c] for c in categories], dtype=np.float64)
    if rng is None:
        rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(categories), size=(repeats, len(categories)))
    samples = values[pick].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
