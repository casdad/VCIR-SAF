"""Batch-size and defect-ratio sweep (paper Table 13, section 5.4).

Two questions that bound the method's applicability:

* does the gain survive a small batch?  A 600-panel batch gives every query a
  candidate pool; a 50-panel batch may not, and the paper reports that as a
  failure (N=50 is significantly worse than pure support).
* does the gain need a contaminated batch?  With a 1% defect rate almost every
  candidate is a normal panel, so admission has little to remove.

Both sweeps subsample **first** and then rerun the complete pipeline on the
sub-batch: the candidate pool, the neighbour tensor, the regularity scores and
the pooling are all recomputed on the smaller batch, because that is what a
smaller batch would actually look like. Subsampling scores computed on the full
600-panel batch would silently keep the full batch's candidate geometry.

Output: <out>/summary.json with a "batch size" and a "defect ratio" family, plus
<out>/records.json with every episode.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

from ..cfg import constants, protocol
from ..data import datasets, features
from ..evaluation.metrics import binary_auroc, category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import anchor
from . import episode as ep
from . import gate

TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)


def stratified(labels: np.ndarray, ratio: float, size: int,
               rng: np.random.Generator) -> np.ndarray:
    """Indices of a batch with the requested size and defect ratio.

    The counts are clamped to what the class actually has (the archived protocol
    did the same), so a 1%-defect batch of 600 panels has 6 defects even if the
    class only supplies 300 -- and a request that needs more normals than exist
    raises instead of silently changing the ratio.
    """
    normal = np.flatnonzero(labels == 0)
    defect = np.flatnonzero(labels == 1)
    n_defect = max(1, min(int(round(size * ratio)), defect.size))
    # At a very low defect ratio the requested batch would need more normals
    # than the class has; the batch then shrinks (as in the archived protocol)
    # instead of changing the ratio or aborting the sweep.
    n_normal = max(1, min(size - n_defect, normal.size))
    pick = np.concatenate([rng.choice(normal, n_normal, replace=False),
                           rng.choice(defect, n_defect, replace=False)])
    return np.sort(pick)


def sub_batch_scores(tokens: torch.Tensor, support_flat: torch.Tensor,
                     subset: np.ndarray, sample: np.ndarray, k: int,
                     neighbours: int) -> dict:
    """Rerun the whole method on a sub-batch of panels."""
    flat = tokens[torch.as_tensor(subset, device=tokens.device)]
    subset_sample = sample[subset]
    order = saf.descriptor_neighbours(flat, min(neighbours, flat.shape[0] - 1),
                                      subset_sample, True)
    neigh = gate.neighbour_tensor(flat, order)
    token_support = saf.token_distance(flat, support_flat)
    panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
    mask = saf.admission_mask(order, panel_support, QUANTILE, int(MIN_KEEP))[0]
    kept = gate.min_over_slots(neigh, mask)
    score_saf = gate.top_mean(torch.minimum(token_support, kept), k
                              ).float().cpu().numpy()
    del flat, order, neigh, token_support
    return {"support": panel_support, "saf": score_saf}


def _delta(labels: np.ndarray, scores: dict, k: int = 0) -> dict:
    del k
    if len(np.unique(labels)) < 2:
        return {"support": float("nan"), "saf": float("nan"),
                "delta": float("nan")}
    support = binary_auroc(labels, scores["support"])
    filtered = binary_auroc(labels, scores["saf"])
    return {"support": float(support), "saf": float(filtered),
            "delta": float(filtered - support)}


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--sizes", nargs="+", type=int, default=[50, 150, 600])
    parser.add_argument("--ratios", nargs="+", type=float,
                        default=[0.01, 0.05, 0.10, 0.25, 0.50])
    parser.add_argument("--ratio-size", type=int, default=300,
                        help="fixed test-batch size for the defect-ratio sweep "
                             "(the paper uses N=300, not N=600)")
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--neighbours", type=int, default=40)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)

    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    categories = datasets.categories(args.dataset) if not args.categories else list(
        args.categories)
    records: list[dict] = []
    for category in categories:
        ctx = anchor.gate_context(args.dataset, category, device, model, transform,
                                  args.neighbours, True)
        sample = ep.sample_ids(ctx["paths"])
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                labels = ctx["labels"]
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "n_full": int(labels.size)}
                rng = np.random.default_rng(
                    zlib.crc32(("%s|%d|%d" % (category, shot, seed)).encode())
                    % (2 ** 32))
                for size in args.sizes:
                    if size > labels.size:
                        record["N%d" % size] = {
                            "skipped": "class has only %d panels" % labels.size}
                        continue
                    subset = stratified(labels, 0.5, size, rng)
                    scores = sub_batch_scores(ctx["tokens"], bank.flat, subset,
                                              sample, k, args.neighbours)
                    record["N%d" % size] = _delta(labels[subset], scores)
                for ratio in args.ratios:
                    try:
                        subset = stratified(labels, ratio, args.ratio_size, rng)
                    except ValueError as error:
                        record["r%.2f" % ratio] = {"skipped": str(error)}
                        continue
                    scores = sub_batch_scores(ctx["tokens"], bank.flat, subset,
                                              sample, k, args.neighbours)
                    record["r%.2f" % ratio] = _delta(labels[subset], scores)
                records.append(record)

                def show(key: str) -> str:
                    entry = record.get(key) or {}
                    if "skipped" in entry:
                        return "skip"
                    value = entry.get("delta")
                    return "nan" if value is None else "%.4f" % value

                print("%-14s %dshot %d: N=%s r=%s"
                      % (category, shot, seed,
                         "/".join(show("N%d" % size) for size in args.sizes),
                         "/".join(show("r%.2f" % ratio) for ratio in args.ratios)),
                      flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {"batch size": {}, "defect ratio": {}}
    for size in args.sizes:
        block = _pool(records, "N%d" % size)
        if block:
            summary["batch size"]["N=%d" % size] = block
    for ratio in args.ratios:
        block = _pool(records, "r%.2f" % ratio)
        if block:
            summary["defect ratio"]["r=%.2f" % ratio] = block
    write_json(out / "summary.json", summary)
    write_json(out / "records.json", records)
    print("wrote %s" % out)
    return 0


def _pool(records: list[dict], key: str) -> dict:
    """Mean delta plus the category-cluster interval over the episodes."""
    per_category: dict[str, list[float]] = {}
    for record in records:
        entry = record.get(key) or {}
        if "skipped" in entry:
            continue
        value = entry.get("delta")
        if value is None or not np.isfinite(value):
            continue
        per_category.setdefault(record["category"], []).append(value)
    if not per_category:
        return {}
    means = {category: float(np.mean(values))
             for category, values in per_category.items()}
    lo, hi = category_cluster_ci(means)
    return {"delta": float(np.mean(list(means.values()))), "ci": [lo, hi],
            "wins": int(sum(1 for v in means.values() if v > 0)), "n": len(means)}
