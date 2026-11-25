"""Metric and statistics contracts: the numbers the paper reports."""
from __future__ import annotations

import numpy as np
import pytest

from vcirsaf.evaluation import metrics, statistics


def test_auroc_of_a_perfect_ranking_is_one():
    labels = [0, 0, 1, 1]
    assert metrics.binary_auroc(labels, [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_auroc_of_a_reversed_ranking_is_zero():
    labels = [0, 0, 1, 1]
    assert metrics.binary_auroc(labels, [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auroc_is_nan_for_a_single_class():
    assert np.isnan(metrics.binary_auroc([0, 0, 0], [0.1, 0.2, 0.3]))


def test_logical_auroc_drops_structural_anomalies():
    subtype = np.asarray([0, 0, 1, 2])
    scores = np.asarray([0.1, 0.2, 0.9, 5.0])
    assert metrics.logical_auroc(subtype, scores) == 1.0


def test_recall_at_fpr_uses_the_batch_normal_panels():
    labels = np.asarray([0] * 100 + [1] * 100)
    scores = np.concatenate([np.linspace(0, 1, 100), np.linspace(0.5, 1.5, 100)])
    recall = metrics.recall_at_fpr(labels, scores, 0.05)
    assert 0.4 < recall <= 1.0


def test_category_cluster_ci_is_reproducible():
    per_category = {f"c{index}": 0.1 * index for index in range(10)}
    first = metrics.category_cluster_ci(per_category, repeats=500, seed=11)
    second = metrics.category_cluster_ci(per_category, repeats=500, seed=11)
    assert first == second
    assert first[0] < np.mean(list(per_category.values())) < first[1]


def test_sign_test_sides_are_reported_separately():
    both = statistics.sign_test_both(16, 18)
    assert both["two_sided_p"] == pytest.approx(2 * both["one_sided_p"])
    assert both["one_sided_p"] < 0.001


def test_sign_test_rejects_impossible_counts():
    with pytest.raises(ValueError):
        statistics.sign_test_one_sided(19, 18)


def test_recall_at_fpr_never_exceeds_the_false_positive_budget_with_ties():
    labels = np.asarray([0] * 20 + [1] * 20)
    # Every normal panel has the same score as every defect panel.
    scores = np.ones(40)
    recall = metrics.recall_at_fpr(labels, scores, 0.10)
    assert recall == 0.0
    # Actual FPR of the chosen threshold is at most 10%.
    threshold = np.nextafter(1.0, np.inf)
    actual = float((scores[labels == 0] >= threshold).mean())
    assert actual <= 0.10
