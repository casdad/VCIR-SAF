"""Offline 6-normal/2-defect quota control (paper section 5.5.3).

This is the label-aware intervention used only for analysis. Every query admits
exactly six normal and two defective candidates when the stratum has enough of
each, so admitted purity is held at 0.75 by construction. Two candidate strata
are compared:

* ``same``  — the 24 descriptor-nearest panels from the query's camera view;
* ``other`` — the 24 descriptor-nearest panels from the other views.

Both exclude the query's whole physical sample. Within a stratum the two rules
are support-score ordering (``anchored``) and uniform random selection
(``random``). The reported statistic is the interaction

    (anchored - random | same) - (anchored - random | other)

paired by category with the 4000-draw category-cluster bootstrap.

This control uses labels to allocate the 6+2 quota. It is an offline diagnostic,
never part of VCIR-SAF inference.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch

from ..cfg import constants, protocol
from ..data import datasets, features
from ..evaluation.metrics import binary_auroc, category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import anchor, episode as ep, gate

TOP = float(constants.get("top_fraction").value)
K = 24
BUDGET = 8
QUOTA = 2


def _camera(path: str) -> int:
    match = ep.CAMERA.search(path)
    return int(match.group(1)) if match else -1


def _sample(path: str) -> str:
    match = ep.SAMPLE.search(path)
    return match.group(0) if match else path


def _strata(flat: torch.Tensor, paths: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    n = flat.shape[0]
    camera = np.asarray([_camera(p) for p in paths])
    sample = np.asarray([_sample(p) for p in paths])
    descriptor = saf.descriptors(flat).float()
    similarity = descriptor @ descriptor.T
    same_sample = torch.from_numpy(sample[:, None] == sample[None, :]).to(
        similarity.device)
    similarity = similarity.masked_fill(same_sample, -2.0)
    same_camera = torch.from_numpy(camera[:, None] == camera[None, :]).to(
        similarity.device)
    width = min(K, n - 1)
    same = torch.topk(similarity.masked_fill(~same_camera, -2.0), width,
                      dim=1).indices
    other = torch.topk(similarity.masked_fill(same_camera, -2.0), width,
                       dim=1).indices
    del similarity, descriptor
    return same, other


def _select(candidates: np.ndarray, labels: np.ndarray, panel: np.ndarray,
            mode: str, rng: np.random.Generator) -> tuple[list[int], int]:
    defective = [int(j) for j in candidates if labels[int(j)] == 1]
    normal = [int(j) for j in candidates if labels[int(j)] == 0]
    nd = min(QUOTA, len(defective))
    nn = min(BUDGET - QUOTA, len(normal))
    if mode == "anchored":
        pick_d = sorted(defective, key=lambda j: panel[j])[:nd]
        pick_n = sorted(normal, key=lambda j: panel[j])[:nn]
    elif mode == "random":
        pick_d = rng.choice(defective, size=nd, replace=False).tolist() if nd else []
        pick_n = rng.choice(normal, size=nn, replace=False).tolist() if nn else []
    else:
        raise ValueError(mode)
    return pick_d + pick_n, nd


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(20261041, 20261051)))
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite %s" % out)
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
                                  40, True)
        same, other = _strata(ctx["tokens"], ctx["paths"])
        candidates = torch.cat([same, other], dim=1)
        distances = gate.neighbour_tensor(ctx["tokens"], candidates)
        cand_np = candidates.cpu().numpy()
        slot_of = [{int(j): s for s, j in enumerate(row)} for row in cand_np]
        for shot in args.shots:
            for seed in args.seeds:
                bank = ep.load_support(
                    ctx["case"], datasets.support_indices(ctx["case"], shot, seed),
                    device, model, transform, {}, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel = gate.top_mean(token_support, k).float().cpu().numpy()
                support_views = {
                    _camera(str(ctx["case"].train_normal[int(i)]))
                    for i in datasets.support_indices(ctx["case"], shot, seed)}
                coverage = np.asarray([_camera(p) in support_views
                                       for p in ctx["paths"]])
                scores, purity, imbalance = {}, {}, {}
                for pool_name, offset in (("same", 0), ("other", K)):
                    for mode in ("anchored", "random"):
                        fused = token_support.clone()
                        pur = []
                        bad = 0
                        for i in range(ctx["tokens"].shape[0]):
                            rng = np.random.default_rng(
                                zlib.crc32(("%s|%d|%d|%s|%s|%d" % (
                                    category, shot, seed, pool_name, mode, i)
                                ).encode()) % (2 ** 32))
                            chosen, nd = _select(
                                cand_np[i, offset:offset + K], ctx["labels"],
                                panel, mode, rng)
                            pur.append(nd / max(1, len(chosen)))
                            if len(chosen) < BUDGET or nd != QUOTA:
                                bad += 1
                            slots = [slot_of[i][j] for j in chosen]
                            if slots:
                                best = distances[i][:, torch.as_tensor(
                                    slots, device=device)].min(dim=1).values
                                fused[i] = torch.minimum(fused[i], best)
                        scores[f"{pool_name}_{mode}"] = gate.top_mean(
                            fused, k).float().cpu().numpy()
                        purity[f"{pool_name}_{mode}"] = float(np.mean(pur))
                        imbalance[f"{pool_name}_{mode}"] = bad / len(panel)
                record = {
                    "category": category, "shot": int(shot), "seed": int(seed),
                    "support": binary_auroc(ctx["labels"], panel),
                    "coverage": float(np.mean(coverage)),
                    **{f"auroc_{name}": float(binary_auroc(ctx["labels"], value))
                       for name, value in scores.items()},
                    **{f"purity_{name}": value for name, value in purity.items()},
                    **{f"imbalance_{name}": value for name, value in imbalance.items()},
                }
                records.append(record)
                print("%-12s %dshot %d: same a=%.4f r=%.4f | other a=%.4f r=%.4f"
                      % (category, shot, seed, record["auroc_same_anchored"],
                         record["auroc_same_random"], record["auroc_other_anchored"],
                         record["auroc_other_random"]), flush=True)
        del ctx, same, other, candidates, distances
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "records.json", records)
    summary = {}
    for shot in args.shots:
        local = [r for r in records if r["shot"] == int(shot)]
        if not local:
            continue
        block = {}
        for pool in ("same", "other"):
            anchor_scores = {r["category"]: [] for r in local}
            random_scores = {r["category"]: [] for r in local}
            for r in local:
                anchor_scores[r["category"]].append(r[f"auroc_{pool}_anchored"])
                random_scores[r["category"]].append(r[f"auroc_{pool}_random"])
            deltas = {c: float(np.mean(anchor_scores[c]) - np.mean(random_scores[c]))
                      for c in anchor_scores}
            lo, hi = category_cluster_ci(deltas)
            block[pool] = {"delta": float(np.mean(list(deltas.values()))),
                           "ci": [lo, hi],
                           "wins": int(sum(1 for v in deltas.values() if v > 0)),
                           "n": len(deltas), "per_class": deltas}
        interaction = {
            r["category"]: (r["auroc_same_anchored"] - r["auroc_same_random"])
            - (r["auroc_other_anchored"] - r["auroc_other_random"])
            for r in local}
        lo, hi = category_cluster_ci(interaction)
        block["interaction"] = {"mean": float(np.mean(list(interaction.values()))),
                                "ci": [lo, hi],
                                "wins": int(sum(1 for v in interaction.values() if v > 0)),
                                "n": len(interaction),
                                "per_class": interaction}
        summary[str(shot)] = block
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
