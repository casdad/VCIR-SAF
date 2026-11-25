"""Episode drivers: the computation behind every reported number.

Importing this package imports no torch: each driver imports what it needs, so
the payload-only report path stays CPU-only.
"""

__all__ = [
    "episode", "gate", "ablation", "anchor", "robustness", "defecttype",
    "plugin", "baselines", "manta", "pixel", "crossview",
    "analysis", "timing", "intervention",
]
