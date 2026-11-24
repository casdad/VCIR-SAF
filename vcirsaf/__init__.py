"""VCIR-SAF: visual-context reference with support-anchored filtering.

A training-free few-shot industrial anomaly detector. The reference bank for each
query is the support bank U the batch panels that pass a support-compatibility
admission rule; scoring is the unchanged nearest-neighbour statistic
(top-1% mean of the per-token minimum cosine distance).

The package is organised by responsibility:

cfg         frozen constants with provenance, dataset protocol, preprocessing
data        dataset adapters, the frozen DINOv2 extractor, episode sampling
models      the method (saf), the rank helpers (fusion)
evaluation  AUROC / AUPRC / recall@FPR, category-cluster bootstrap, sign tests
engine      the episode drivers used by scripts/
utils       JSON/IO helpers
"""
from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["cfg", "data", "models", "evaluation", "engine", "utils"]
