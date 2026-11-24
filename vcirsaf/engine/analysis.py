"""Post-hoc analyses of a main run (paper sections 5.5 and 5.7).

The main driver writes one ``.npz`` per episode with per-query scores, labels,
camera IDs, the candidate order and the admission diagnostics. This module turns
those arrays into the four analyses the manuscript reports:

``candidates``
    candidate-level AUROC of the support score inside each query's candidate
    pool, averaged over pools that contain both classes;
``newview``
    mean score shift for queries whose admitted set contains a previously
    unseen camera view vs queries whose set does not;
``groups``
    mean score shift for high-scoring normal/defect queries (top support-score
    quartile) vs the rest;
``failures``
    the number of episodes and classes where SAF is below pure support.

All analyses use the same category-cluster bootstrap as the tables (4000 draws,
seed 20261117). Labels are used only for these offline diagnostics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..evaluation.metrics import (average_precision, category_cluster_ci,
    recall_at_fpr)
from ..utils.io import write_json


def _auroc(labels, scores) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores, dtype=float)))


def _files(run: Path, shot: int | None = None) -> list[Path]:
    files = sorted((run / "per_query").glob("*.npz"))
    if shot is not None:
        files = [p for p in files if p.stem.rsplit("_", 2)[1] == str(shot)]
    return files


def candidates(run: Path, out: Path) -> dict:
    result = {}
    for shot in (4, 8):
        by_class: dict[str, list[float]] = {}
        pools = 0
        for path in _files(run, shot):
            category = path.stem.rsplit("_", 2)[0]
            with np.load(path, allow_pickle=False) as data:
                labels = data["labels"].astype(int)
                scores = data["panel_support"].astype(float)
                order = data["order"].astype(int)
            values = []
            for row in order:
                pool = [int(j) for j in row if int(j) >= 0]
                if len(set(labels[pool].tolist())) < 2:
                    continue
                value = _auroc(labels[pool], scores[pool])
                if np.isfinite(value):
                    values.append(value)
                    pools += 1
            if values:
                by_class.setdefault(category, []).append(float(np.mean(values)))
        if not by_class:
            continue
        per_class = {c: float(np.mean(v)) for c, v in by_class.items()}
        lo, hi = category_cluster_ci(per_class)
        result[str(shot)] = {
            "mean": float(np.mean(list(per_class.values()))),
            "ci": [lo, hi],
            "per_class": per_class,
            "n_classes": len(per_class),
            "valid_pools": pools,
        }
    write_json(out / "candidates.json", result)
    return result


def newview(run: Path, out: Path) -> dict:
    result = {}
    for shot in (4, 8):
        groups = {(label, hit): {} for label in (0, 1) for hit in (False, True)}
        counts = {(label, hit): 0 for label in (0, 1) for hit in (False, True)}
        for path in _files(run, shot):
            category = path.stem.rsplit("_", 2)[0]
            with np.load(path, allow_pickle=False) as data:
                labels = data["labels"].astype(int)
                hit = data["newview"].astype(float) > 0
                delta = data["score_saf"].astype(float) - data["score_support"].astype(float)
            for label in (0, 1):
                for flag in (False, True):
                    mask = (labels == label) & (hit == flag)
                    counts[(label, flag)] += int(mask.sum())
                    if mask.any():
                        groups[(label, flag)].setdefault(category, []).append(
                            float(delta[mask].mean()))
        block = {}
        for (label, flag), values in groups.items():
            per_class = {c: float(np.mean(v)) for c, v in values.items()}
            if not per_class:
                continue
            lo, hi = category_cluster_ci(per_class)
            block["%s_%s" % ("normal" if label == 0 else "defect",
                             "hit" if flag else "miss")] = {
                "mean_delta": float(np.mean(list(per_class.values()))),
                "ci": [lo, hi],
                "observations": counts[(label, flag)],
                "n_classes": len(per_class),
            }
        if block:
            result[str(shot)] = block
    write_json(out / "newview.json", result)
    return result


def groups(run: Path, out: Path) -> dict:
    result = {}
    for shot in (4, 8):
        accum: dict[tuple[int, bool], dict[str, list[float]]] = {}
        for path in _files(run, shot):
            category = path.stem.rsplit("_", 2)[0]
            with np.load(path, allow_pickle=False) as data:
                labels = data["labels"].astype(int)
                support = data["score_support"].astype(float)
                delta = data["score_saf"].astype(float) - support
            cut = float(np.quantile(support, 0.75))
            high = support >= cut
            for label in (0, 1):
                for flag in (False, True):
                    mask = (labels == label) & (high == flag)
                    if mask.any():
                        accum.setdefault((label, flag), {}).setdefault(
                            category, []).append(float(delta[mask].mean()))
        block = {}
        for (label, flag), values in accum.items():
            per_class = {c: float(np.mean(v)) for c, v in values.items()}
            lo, hi = category_cluster_ci(per_class)
            block["%s_%s" % ("normal" if label == 0 else "defect",
                             "high" if flag else "rest")] = {
                "mean_delta": float(np.mean(list(per_class.values()))),
                "ci": [lo, hi],
                "n_classes": len(per_class),
            }
        if block:
            result[str(shot)] = block
    write_json(out / "score_groups.json", result)
    return result


def failures(run: Path, out: Path) -> dict:
    result = {}
    for shot in (4, 8):
        rows = []
        for path in sorted((run / "per_episode").glob("*_%d_*.json" % shot)):
            record = json.loads(path.read_text(encoding="utf-8"))
            rows.append((record["category"], record["saf"] - record["support"]))
        if not rows:
            continue
        per_class: dict[str, list[float]] = {}
        for category, delta in rows:
            per_class.setdefault(category, []).append(delta)
        result[str(shot)] = {
            "episodes_below_support": int(sum(1 for _, d in rows if d < 0)),
            "episodes": len(rows),
            "fraction_below": float(sum(1 for _, d in rows if d < 0) / len(rows)),
            "negative_classes": {
                c: float(np.mean(v)) for c, v in per_class.items()
                if np.mean(v) < 0},
        }
    write_json(out / "failures.json", result)
    return result


def ecdf(run: Path, out: Path) -> dict:
    """Median/std summaries behind Figure 7, plus the raw pooled score arrays."""
    result = {}
    for shot in (4, 8):
        support_all, saf_all, labels_all = [], [], []
        for path in _files(run, shot):
            with np.load(path, allow_pickle=False) as data:
                support_all.append(data["score_support"].astype(np.float32))
                saf_all.append(data["score_saf"].astype(np.float32))
                labels_all.append(data["labels"].astype(np.int8))
        if not support_all:
            continue
        support = np.concatenate(support_all)
        saf_score = np.concatenate(saf_all)
        labels = np.concatenate(labels_all)
        block = {"n_observations": int(labels.size)}
        for label, name in ((0, "normal"), (1, "defect")):
            mask = labels == label
            block[name] = {
                "support_median": float(np.median(support[mask])),
                "saf_median": float(np.median(saf_score[mask])),
                "support_std": float(np.std(support[mask])),
                "saf_std": float(np.std(saf_score[mask])),
            }
        result[str(shot)] = block
        np.savez_compressed(out / ("ecdf_%d.npz" % shot), labels=labels,
                            support=support, saf=saf_score)
    write_json(out / "ecdf.json", result)
    return result


def operating_points(run: Path, out: Path) -> dict:
    """AUPRC and recall at fixed normal-FPR operating points (Figure 9a)."""
    result = {}
    for shot in (4, 8):
        per_metric: dict[str, dict[str, list[float]]] = {}
        for path in _files(run, shot):
            category = path.stem.rsplit("_", 2)[0]
            with np.load(path, allow_pickle=False) as data:
                labels = data["labels"].astype(int)
                support = data["score_support"].astype(float)
                saf_score = data["score_saf"].astype(float)
            values = {
                "auprc": (average_precision(labels, saf_score)
                          - average_precision(labels, support)),
                "recall0.01": (recall_at_fpr(labels, saf_score, 0.01)
                               - recall_at_fpr(labels, support, 0.01)),
                "recall0.05": (recall_at_fpr(labels, saf_score, 0.05)
                               - recall_at_fpr(labels, support, 0.05)),
                "recall0.1": (recall_at_fpr(labels, saf_score, 0.1)
                              - recall_at_fpr(labels, support, 0.1)),
            }
            for name, value in values.items():
                per_metric.setdefault(name, {}).setdefault(category, []).append(value)
        if not per_metric:
            continue
        block = {}
        for name, values in per_metric.items():
            per_class = {c: float(np.mean(v)) for c, v in values.items()}
            lo, hi = category_cluster_ci(per_class)
            block[name] = {"mean": float(np.mean(list(per_class.values()))),
                           "ci": [lo, hi],
                           "wins": int(sum(1 for v in per_class.values() if v > 0)),
                           "n": len(per_class), "per_class": per_class}
        result[str(shot)] = block
    write_json(out / "operating_points.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True,
                        help="main run directory (contains per_query/ and per_episode/)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["candidates", "newview", "groups", "failures",
                                 "ecdf", "operating"])
    args = parser.parse_args(argv)
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    handlers = {"candidates": candidates, "newview": newview, "groups": groups,
                "failures": failures, "ecdf": ecdf,
                "operating": operating_points}
    for name in args.only or list(handlers):
        block = handlers[name](run, out)
        print("%s: %s" % (name, json.dumps(
            {k: (v if not isinstance(v, dict) else {
                kk: vv for kk, vv in v.items() if not isinstance(vv, dict)})
             for k, v in block.items()}, ensure_ascii=False)[:300]))
    print("wrote %s" % out)
    return 0
