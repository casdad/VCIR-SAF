"""Dataset helpers shared by the MVTec AD / VisA adapters.

Only the few primitives :mod:`vcirsaf.data.datasets` needs are kept: image
listing, the deterministic per-seed ranking used for support selection, and the
few-shot support/defect split for the two single-view benchmarks.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..cfg import protocol

MVTEC_ROOT = protocol.MVTEC_ROOT
VISA_ROOT = protocol.VISA_ROOT


@dataclass(frozen=True)
class Episode:
    """Support/test file lists for one category (normals and defects)."""

    category: str
    support_normal: list[Path]
    support_defect: list[Path]
    test_normal: list[Path]
    test_defect: list[Path]
    support_defect_mask_paths: list[Path | None] = field(default_factory=list)


def _rank(path: Path, seed: int, category: str) -> str:
    """Deterministic per-seed ordering key (paths are never sorted by name)."""
    key = f"{seed}|{category}|{path.parent.name}/{path.name}"
    return hashlib.sha256(key.encode()).hexdigest()


def build_shot_episode(category: str, *, shot: int, seed: int = 20260808,
                       with_defects: int = 0, root: Path | None = None) -> Episode:
    """Normal-only k-shot split (community protocol) plus optional defect support."""
    root = root or MVTEC_ROOT
    cat_root = root / category
    normals = protocol.list_images(cat_root / "train" / "good")
    if len(normals) < shot:
        raise ValueError(f"{category}: {len(normals)} train normals < {shot} shot")
    normals.sort(key=lambda p: _rank(p, seed, category))
    support_normal = normals[:shot]

    defect_dirs = sorted(p for p in (cat_root / "test").iterdir()
                         if p.is_dir() and p.name != "good")
    defects: list[Path] = []
    for directory in defect_dirs:
        defects.extend(protocol.list_images(directory))
    defects.sort(key=lambda p: _rank(p, seed + 1, category))
    support_defect = defects[:with_defects] if with_defects else []

    held = {p.resolve() for p in support_defect}
    test_normal = protocol.list_images(cat_root / "test" / "good")
    test_defect = [p for p in defects if p.resolve() not in held]
    return Episode(category, support_normal, support_defect, test_normal, test_defect)


def build_visa_episode(category: str, *, shot: int, seed: int = 20260808,
                       with_defects: int = 0, root: Path | None = None,
                       split_file: str = "2cls_fewshot.csv") -> Episode:
    """VisA few-shot split (official ``split_csv/2cls_fewshot.csv``)."""
    import csv

    root = root or VISA_ROOT
    rows = list(csv.DictReader((root / "split_csv" / split_file).open(encoding="utf-8")))
    rows = [r for r in rows if r["object"] == category]

    def _paths(split: str, label: str) -> list[Path]:
        items = [root / r["image"] for r in rows
                 if r["split"] == split and r["label"] == label]
        items.sort(key=lambda p: _rank(p, seed, category))
        return items

    normals = _paths("train", "normal")
    defects = _paths("train", "anomaly")
    if len(normals) < shot:
        raise ValueError(f"{category}: only {len(normals)} train normals for {shot}-shot")
    support_normal = normals[:shot]
    support_defect = defects[:with_defects] if with_defects else []
    held = {p.resolve() for p in support_defect}
    test_normal = _paths("test", "normal")
    test_defect = [p for p in _paths("test", "anomaly") if p.resolve() not in held]
    return Episode(category, support_normal, support_defect, test_normal, test_defect)


def evaluate_scores(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """AUROC of one episode plus the class balance, for quick smoke checks."""
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels, dtype=int)
    return {
        "auroc": float(roc_auc_score(labels, np.asarray(scores))),
        "n": int(labels.size),
        "n_defect": int(labels.sum()),
    }
