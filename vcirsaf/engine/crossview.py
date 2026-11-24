"""Cross-view repeated defects: A/B controlled batches (paper Table 16).

The experiment asks whether repeating the *same* physical defect across several
camera views changes batch-level detection. Each class gets two batches of 192
panels:

* 96 normal panels (distinct physical samples, identical in A and B);
* 32 query defect panels, one view per physical sample (identical in A and B);
* 64 filler defect panels that differ between conditions:
    A - one view of 64 *other* defective samples (diversity);
    B - two extra views of each of the 32 query samples (repetition).

All methods see the same support sets and the same 128 evaluation queries, so
AUROC is computed only on those queries. A and B are constructed once per class
from labels and a fixed 4-shot support score, so they do not change with the
evaluation seed or shot.

Methods:
    support   pure support bank
    pool      pure 40-neighbour batch bank (no support)
    union     support + all 40 neighbours
    density   support + neighbours below the within-batch density quantile
    saf       support + support-anchored admitted neighbours

Official MuSc is a separate, zero-shot external baseline. If its per-class
results are available as JSON, pass ``--musc-json`` and the summary will include
them as a reference row; this driver never reimplements MuSc.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from ..cfg import constants, protocol
from ..data import datasets, features
from ..evaluation.metrics import category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import anchor
from . import episode as ep
from . import gate

TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)

W_SAMPLES = 32
VIEWS = 3
N_DEFECT = W_SAMPLES * VIEWS
N_NORMAL = 96


def _auroc(labels, scores) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(labels)) < 2:
        return float("nan")
    ranks = rankdata(scores)
    positive = labels.sum()
    negative = labels.size - positive
    return float((ranks[labels == 1].sum() - positive * (positive + 1) / 2.0)
                 / (positive * negative))


def _sample(path: str) -> str:
    try:
        return datasets.physical_sample_id(path)
    except ValueError:
        return Path(path).parent.name


def _pick_stratified(pool, scores, count: int, rng) -> list[int]:
    ordered = sorted(pool, key=lambda index: scores[index])
    groups = [ordered[i::4] for i in range(4)]
    per = count // 4
    picked = []
    for group in groups:
        take = min(per, len(group))
        if take:
            picked.extend(rng.choice(group, size=take, replace=False).tolist())
    if len(picked) < count:
        rest = [i for i in ordered if i not in set(picked)]
        picked.extend(rng.choice(rest, size=count - len(picked), replace=False).tolist())
    return sorted(picked)


def _build_batches(category: str, paths, score_by_sample):
    samples = np.asarray([_sample(p) for p in paths])
    normal = list(range(300))
    defect = list(range(300, 600))
    by_normal, by_defect = {}, {}
    for index in normal:
        by_normal.setdefault(samples[index], []).append(index)
    for index in defect:
        by_defect.setdefault(samples[index], []).append(index)
    by_defect = {key: sorted(v) for key, v in by_defect.items()}

    rng = np.random.default_rng(
        20261123 + zlib.crc32(("e2:%s" % category).encode()))
    eligible = sorted(key for key, value in by_defect.items()
                      if len(value) >= VIEWS)
    if len(eligible) < W_SAMPLES:
        raise RuntimeError("not enough defect samples with >= %d views" % VIEWS)
    chosen = _pick_stratified(eligible, score_by_sample, W_SAMPLES, rng)
    query_defect = [by_defect[key][0] for key in chosen]
    filler_b = [index for key in chosen for index in by_defect[key][1:VIEWS]]

    others = sorted(set(by_defect) - set(chosen))
    filler_a_samples = _pick_stratified(others, score_by_sample,
                                        N_DEFECT - W_SAMPLES, rng)
    filler_a = [by_defect[key][0] for key in filler_a_samples]

    usable_normal = [key for key in sorted(by_normal) if key not in set(chosen)]
    picked_normal = rng.choice(usable_normal, size=N_NORMAL, replace=False).tolist()
    normal_panels = sorted(by_normal[key][0] for key in picked_normal)
    return normal_panels, query_defect, filler_a, filler_b


def _score_batch(ctx, batch, labels, qmask, bank, k):
    order = saf.descriptor_neighbours(batch, NEIGHBOURS, np.asarray(
        [_sample(p) for p in ctx["batch_paths"]]), True)
    neigh = gate.neighbour_tensor(batch, order)
    token_support = saf.token_distance(batch, bank.flat)
    panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
    density = gate.top_mean(neigh.min(dim=2).values, k).float().cpu().numpy()

    def score(mask):
        kept = gate.min_over_slots(neigh, mask)
        return gate.top_mean(torch.minimum(token_support, kept), k
                             ).float().cpu().numpy()

    mask_saf = saf.admission_mask(order, panel_support, QUANTILE, MIN_KEEP)[0]
    mask_density = saf.admission_mask(order, density, QUANTILE, MIN_KEEP)[0]
    mask_union = np.ones_like(mask_saf)
    return {
        "support": _auroc(labels[qmask], panel_support[qmask]),
        "pool": _auroc(labels[qmask], density[qmask]),
        "union": _auroc(labels[qmask], score(mask_union)[qmask]),
        "density": _auroc(labels[qmask], score(mask_density)[qmask]),
        "saf": _auroc(labels[qmask], score(mask_saf)[qmask]),
    }


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(20261041, 20261051)))
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--musc-json", default=None,
                        help="optional JSON with official MuSc per-class AUROC")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite an existing run: %s" % out)
    out.mkdir(parents=True)

    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    categories = datasets.categories("Real-IAD-QS") if not args.categories else list(
        args.categories)
    records = []

    for category in categories:
        ctx = anchor.gate_context("Real-IAD-QS", category, device, model, transform,
                                  NEIGHBOURS, True)
        case = ctx["case"]
        paths = ctx["paths"]
        # Fixed support score used only to stratify the A/B construction.
        anchor_bank = ep.load_support(case, datasets.support_indices(
            case, 4, args.seeds[0]), device, model, transform, {}, ctx["archive"])
        token_support = saf.token_distance(ctx["tokens"], anchor_bank.flat)
        anchor_panel = gate.top_mean(token_support, k).float().cpu().numpy()
        by_sample = {}
        for index in range(300, 600):
            by_sample.setdefault(_sample(paths[index]), []).append(
                float(anchor_panel[index]))
        score_by_sample = {key: float(np.mean(v)) for key, v in by_sample.items()}
        normal, query, filler_a, filler_b = _build_batches(category, paths, score_by_sample)

        for condition, filler in (("A", filler_a), ("B", filler_b)):
            panels = normal + query + filler
            flat = ctx["tokens"][torch.as_tensor(panels, device=device)].contiguous()
            labels = np.asarray([0] * N_NORMAL + [1] * N_DEFECT)
            qmask = np.zeros(len(panels), dtype=bool)
            qmask[:N_NORMAL + W_SAMPLES] = True
            ctx["batch_paths"] = [paths[i] for i in panels]
            for shot in args.shots:
                for seed in args.seeds:
                    bank = ep.load_support(
                        case, datasets.support_indices(case, int(shot), int(seed)),
                        device, model, transform, {}, ctx["archive"])
                    values = _score_batch(ctx, flat, labels, qmask, bank, k)
                    records.append({"category": category, "condition": condition,
                                    "shot": int(shot), "seed": int(seed), **values})
                    print("%-12s %s %dshot %d: support=%.4f pool=%.4f density=%.4f saf=%.4f"
                          % (category, condition, shot, seed, values["support"],
                             values["pool"], values["density"], values["saf"]),
                          flush=True)
                    del bank
            del flat
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "records.json", records)
    methods = ("support", "pool", "union", "density", "saf")
    summary = {"methods": list(methods), "conditions": {}, "paired": {},
               "config": {"n_normal": N_NORMAL, "n_defect": N_DEFECT,
                          "repeated_samples": W_SAMPLES, "views": VIEWS,
                          "shots": list(args.shots), "seeds": list(args.seeds)}}
    for condition in ("A", "B"):
        local = [r for r in records if r["condition"] == condition]
        summary["conditions"][condition] = {
            method: float(np.mean([r[method] for r in local]))
            for method in methods}
        summary["conditions"][condition]["n_episodes"] = len(local)
    for method in methods:
        per_class = {}
        for category in sorted({r["category"] for r in records}):
            pairs = []
            for shot in args.shots:
                for seed in args.seeds:
                    a = [r for r in records if r["category"] == category
                         and r["condition"] == "A" and r["shot"] == shot
                         and r["seed"] == seed]
                    b = [r for r in records if r["category"] == category
                         and r["condition"] == "B" and r["shot"] == shot
                         and r["seed"] == seed]
                    if a and b:
                        pairs.append(b[0][method] - a[0][method])
            if pairs:
                per_class[category] = float(np.mean(pairs))
        if per_class:
            lo, hi = category_cluster_ci(per_class)
            summary["paired"][method] = {
                "mean": float(np.mean(list(per_class.values()))),
                "ci": [lo, hi],
                "wins": int(sum(1 for v in per_class.values() if v > 0)),
                "n": len(per_class),
            }
    if args.musc_json:
        payload = json.loads(Path(args.musc_json).read_text(encoding="utf-8"))
        summary["musc_external"] = payload
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
