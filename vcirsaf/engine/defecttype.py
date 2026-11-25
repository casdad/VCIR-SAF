"""Cross-defect-type validation inside Real-IAD-QS (paper Table 5, Figure 3).

The QS protocol only shows missing-part defects. Real-IAD labels every test
image with its official defect class, so this driver holds the product, the
support sets and the 300 normal test panels fixed and **replaces** the QS
defects with another subtype:

    batch = 300 QS test normals + up to 300 defects of subtype T

for T in {QS, ZW (dirt), HS (scratch), BX (deformation)} and for a mixed batch
whose defects are drawn from QS + ZW + HS. The support indices are exactly the
QS support indices for each (shot, seed), so every comparison is paired.

Output: ``<out>/records.json`` (one row per category/subtype/shot/seed) and
``<out>/summary.json`` with per-subtype means, paired CIs and class wins.
"""
from __future__ import annotations

import argparse
import json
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
NEIGHBOURS = int(constants.get("saf_neighbours").value)
SUBTYPES = ("QS", "ZW", "HS", "BX")
MIXED_CLASSES = ("eraser", "fire_hood", "pcb", "tape", "toy", "toy_brick",
                 "u_block", "usb", "wooden_beads")


def _defect_paths(category: str, subtype: str, exclude_samples: set[str],
                  limit: int) -> list[Path]:
    """Official test images of one defect subtype, sorted and sample-disjoint."""
    root = protocol.REAL_IAD_ROOT
    payload = json.loads(
        (root / "jsons" / "realiad_jsons" / (category + ".json")).read_text(
            encoding="utf-8"))
    image_root = root / "extracted" / "Real-IAD" / category
    picked = []
    for item in payload["test"]:
        if item.get("anomaly_class") != subtype:
            continue
        path = image_root / item["image_path"]
        if not path.exists():
            alternative = path.with_suffix(
                ".png" if path.suffix.lower() == ".jpg" else ".jpg")
            path = alternative if alternative.exists() else path
        if datasets.physical_sample_id(path) in exclude_samples:
            continue
        picked.append(path)
    picked.sort()
    if len(picked) > limit:
        rng = np.random.default_rng(
            zlib.crc32(("cross:%s:%s" % (category, subtype)).encode()) % (2 ** 32))
        take = np.sort(rng.choice(len(picked), size=limit, replace=False))
        picked = [picked[int(i)] for i in take]
    return picked


def _defect_tokens(category: str, subtype: str, paths: list[Path], device,
                   model, transform, cache: dict) -> torch.Tensor:
    key = (category, subtype, tuple(str(p) for p in paths))
    if key not in cache:
        cache[key] = features.extract_tokens_from_paths(
            [str(p) for p in paths], model, device, transform).to(device)
    return cache[key]


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--subtypes", nargs="+",
                        default=list(SUBTYPES) + ["mixed"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--neighbours", type=int, default=NEIGHBOURS)
    parser.add_argument("--device", default="cuda:0")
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
    categories = datasets.categories(args.dataset) if not args.categories else list(
        args.categories)
    token_cache: dict = {}
    records: list[dict] = []

    for category in categories:
        ctx = anchor.gate_context(args.dataset, category, device, model, transform,
                                  args.neighbours, True)
        normal_mask = ctx["labels"] == 0
        normal_index = torch.as_tensor(normal_mask, device=device)
        normal_tokens = ctx["tokens"][normal_index]
        normal_paths = [p for p, keep in zip(ctx["paths"], normal_mask) if keep]
        if not len(normal_paths):
            raise RuntimeError("%s: no normal test panels" % category)
        normal_samples = {datasets.physical_sample_id(p) for p in normal_paths}
        train_samples = {datasets.physical_sample_id(p)
                         for p in ctx["case"].train_normal}
        qs_mask = ctx["labels"] == 1
        qs_paths = [p for p, keep in zip(ctx["paths"], qs_mask) if keep]
        qs_tokens = ctx["tokens"][torch.as_tensor(qs_mask, device=device)]

        extra_paths = {}
        for subtype in SUBTYPES[1:]:
            extra_paths[subtype] = _defect_paths(
                category, subtype, normal_samples | train_samples, args.per_class)
        # Paper protocol: all available ZW and HS panels, remainder filled with
        # QS, then one seeded permutation of the 300 defect panels.
        mixed = (extra_paths["ZW"] + extra_paths["HS"] + qs_paths)[:args.per_class]
        if mixed:
            rng_mixed = np.random.default_rng(
                zlib.crc32(("mixed:%s" % category).encode()) % (2 ** 32))
            order_mixed = rng_mixed.permutation(len(mixed))
            mixed = [mixed[int(i)] for i in order_mixed]

        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                for subtype in args.subtypes:
                    if subtype == "QS":
                        defects = qs_tokens
                        defect_paths = qs_paths
                    elif subtype == "mixed":
                        if category not in MIXED_CLASSES:
                            continue
                        defects = _defect_tokens(category, "mixed", mixed, device,
                                                 model, transform, token_cache)
                        defect_paths = mixed
                    else:
                        paths = extra_paths.get(subtype, [])
                        if not paths:
                            continue
                        defects = _defect_tokens(category, subtype, paths, device,
                                                 model, transform, token_cache)
                        defect_paths = paths
                    if defects.shape[0] == 0:
                        continue
                    batch = torch.cat([normal_tokens, defects], dim=0)
                    batch_paths = [str(p) for p in normal_paths + defect_paths]
                    labels = np.concatenate([
                        np.zeros(normal_tokens.shape[0], dtype=np.int64),
                        np.ones(defects.shape[0], dtype=np.int64)])
                    order = saf.descriptor_neighbours(
                        batch, args.neighbours, ep.sample_ids(batch_paths), True)
                    neigh = gate.neighbour_tensor(batch, order)
                    token_support = saf.token_distance(batch, bank.flat)
                    panel_support = gate.top_mean(token_support, k
                                                  ).float().cpu().numpy()
                    mask = saf.admission_mask(order, panel_support, QUANTILE,
                                              MIN_KEEP)[0]
                    density = gate.top_mean(neigh.min(dim=2).values, k
                                            ).float().cpu().numpy()
                    mask_density = saf.admission_mask(
                        order, density, QUANTILE, MIN_KEEP)[0]
                    record = {
                        "category": category, "subtype": subtype,
                        "shot": int(shot), "seed": int(seed),
                        "n_normal": int((labels == 0).sum()),
                        "n_defect": int((labels == 1).sum()),
                        "support": float(binary_auroc(labels, panel_support)),
                        "density": float(binary_auroc(labels, anchor.score_with(
                            neigh, token_support, mask_density, k))),
                        "knn": float(binary_auroc(labels, density)),
                        "saf": float(binary_auroc(labels, anchor.score_with(
                            neigh, token_support, mask, k))),
                    }
                    records.append(record)
                    print("%-12s %-5s %dshot %d: support=%.4f density=%.4f saf=%.4f"
                          % (category, subtype, shot, seed, record["support"],
                             record["density"], record["saf"]), flush=True)
                    del batch, order, neigh, token_support
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "records.json", records)
    summary = {}
    for subtype in args.subtypes:
        rows = [r for r in records if r["subtype"] == subtype]
        if not rows:
            continue
        summary[subtype] = {}
        for shot in args.shots:
            local = [r for r in rows if r["shot"] == int(shot)]
            if not local:
                continue
            per_class: dict[str, list[float]] = {}
            for record in local:
                per_class.setdefault(record["category"], []).append(
                    record["saf"] - record["support"])
            delta = {c: float(np.mean(v)) for c, v in per_class.items()}
            lo, hi = category_cluster_ci(delta)
            summary[subtype][str(shot)] = {
                "support": float(np.mean([r["support"] for r in local])),
                "density": float(np.mean([r["density"] for r in local])),
                "saf": float(np.mean([r["saf"] for r in local])),
                "delta": float(np.mean(list(delta.values()))),
                "ci": [lo, hi],
                "wins": int(sum(1 for v in delta.values() if v > 0)),
                "n": len(delta),
            }
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
