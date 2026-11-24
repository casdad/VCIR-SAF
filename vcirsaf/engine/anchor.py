"""Fixed-bank-size ranking sweep (paper Table 9, Figure 4a).

The shipped rule is equivalent to "take the k_i candidates with the lowest
support score a_j", where k_i is set by the batch quantile (with the m=8 floor).
That equivalence is what lets us hold k_i fixed and vary ONLY the ranking rule:

    fused_j(alpha) = alpha * rank01(a_j) + (1 - alpha) * rank01(density_j)

  alpha = 1.0   -> SAF exactly
  alpha = 0.0   -> in-batch density at the same k_i (support-free)
  alpha in between -> does support compatibility add ranking information?

At the same k_i the driver also reports the descriptor-similarity and uniform
random rankings, plus the diagnostics (purity, new-view share, Jaccard with SAF)
that the paper uses to separate "purer library" from "better library".

Output: <out>/anchor_control.json and <out>/anchor.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

from ..cfg import constants, protocol
from ..data import datasets, features
from ..evaluation.metrics import binary_auroc
from ..models import fusion, saf
from ..utils.io import write_json
from . import episode as ep
from . import gate

TOP = float(constants.get("top_fraction").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--random-draws", type=int, default=5)
    parser.add_argument("--quantile", type=float, default=QUANTILE)
    parser.add_argument("--min-keep", type=int, default=MIN_KEEP)
    parser.add_argument("--neighbours", type=int, default=NEIGHBOURS)
    parser.add_argument("--exclude-siblings", action="store_true", default=True)
    parser.add_argument("--no-exclude-siblings", dest="exclude_siblings",
                        action="store_false")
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
    categories = datasets.categories(args.dataset) if not args.categories else [
        c for c in args.categories]
    records = []
    for category in categories:
        ctx = gate_context(args.dataset, category, device, model, transform,
                           args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                density = gate.top_mean(ctx["neigh"].min(dim=2).values, k
                                        ).float().cpu().numpy()
                keep_main = [saf.keep_neighbours([int(j) for j in ctx["order_np"][i]],
                                                 panel_support, args.quantile,
                                                 args.min_keep)
                             for i in range(ctx["order_np"].shape[0])]
                keep_size = np.asarray([len(x) for x in keep_main])
                rng = np.random.default_rng(
                    zlib.crc32(("%s|%d|%d" % (category, shot, seed)).encode())
                    % (2 ** 32))
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "keep_mean": float(keep_size.mean())}
                for alpha in ALPHAS:
                    fused_rank = alpha * fusion.rank01(panel_support) + \
                        (1.0 - alpha) * fusion.rank01(density)
                    keep = [sorted([int(j) for j in ctx["order_np"][i] if int(j) >= 0],
                                   key=lambda j: fused_rank[j])[:int(keep_size[i])]
                            for i in range(ctx["order_np"].shape[0])]
                    mask = _mask(ctx["order_np"], keep)
                    score = score_with(ctx["neigh"], token_support, mask, k)
                    purity = np.mean([
                        np.mean(ctx["labels"][[int(j) for j in keep[i]]] == 0)
                        if keep[i] else np.nan for i in range(len(keep))])
                    record["score_alpha%.2f" % alpha] = float(binary_auroc(ctx["labels"], score))
                    record["purity_alpha%.2f" % alpha] = float(purity)
                # same-size controls at the same k_i
                similarity_keep = [
                    [int(j) for j in ctx["order_np"][i] if int(j) >= 0][:int(keep_size[i])]
                    for i in range(ctx["order_np"].shape[0])]
                record["fixed"] = {
                    "similarity": float(binary_auroc(ctx["labels"], score_with(
                        ctx["neigh"], token_support, _mask(ctx["order_np"], similarity_keep), k))),
                    "random": float(np.mean([
                        binary_auroc(ctx["labels"], score_with(
                            ctx["neigh"], token_support,
                            _mask(ctx["order_np"], [
                                rng.choice([int(j) for j in ctx["order_np"][i] if int(j) >= 0],
                                           size=int(keep_size[i]), replace=False).tolist()
                                for i in range(ctx["order_np"].shape[0])]), k))
                        for _ in range(args.random_draws)])),
                }
                records.append(record)
                print("%-14s %dshot %d: alpha1=%.4f alpha0=%.4f purity1=%.3f"
                      % (category, shot, seed, record["score_alpha1.00"],
                         record["score_alpha0.00"], record["purity_alpha1.00"]),
                      flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(out / "anchor_control.json", records)
    _write_csv(out / "anchor.csv", records)
    _summarise(records, out)
    print("wrote %s" % out)
    return 0


def _mask(order_np: np.ndarray, keep: list[list[int]]) -> np.ndarray:
    mask = np.zeros(order_np.shape, dtype=bool)
    for i, chosen in enumerate(keep):
        chosen_set = set(chosen)
        for slot, panel in enumerate(order_np[i]):
            if int(panel) >= 0 and int(panel) in chosen_set:
                mask[i, slot] = True
    return mask


def score_with(neigh, token_support, mask, k):
    kept = gate.min_over_slots(neigh, mask)
    return gate.top_mean(torch.minimum(token_support, kept), k).float().cpu().numpy()


def gate_context(dataset, category, device, model, transform, neighbours,
                 exclude_siblings):
    """The shared per-class objects: tokens, candidate pool, per-slot distances."""
    case = ep.open_case(dataset, category)
    _, paths, labels = ep.kept_panels(case, dataset)
    tokens, cached = ep.load_tokens(dataset, category, case=case, device=device,
                                    model=model, transform=transform)
    if len(cached) != len(paths):
        raise RuntimeError("%s: token cache %d panels != protocol %d panels"
                           % (category, len(cached), len(paths)))
    paths = [str(p) for p in paths]
    order = saf.descriptor_neighbours(tokens, neighbours, ep.sample_ids(paths),
                                      exclude_siblings)
    return {"case": case, "tokens": tokens, "labels": labels, "paths": paths,
            "cached_paths": cached, "order": order,
            "order_np": order.cpu().numpy(),
            "neigh": gate.neighbour_tensor(tokens, order),
            "archive": ep.support_token_cache(dataset, category)}


def _write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    flat = []
    for record in records:
        row = {key: value for key, value in record.items() if key != "fixed"}
        row["fixed_similarity"] = record["fixed"]["similarity"]
        row["fixed_random"] = record["fixed"]["random"]
        flat.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def _summarise(records: list[dict], out: Path) -> None:
    summary = {}
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        entry = {}
        for alpha in ALPHAS:
            entry["alpha%.2f" % alpha] = {
                "score": float(np.mean([r["score_alpha%.2f" % alpha] for r in local])),
                "purity": float(np.mean([r["purity_alpha%.2f" % alpha] for r in local]))}
        entry["fixed_similarity"] = float(np.mean(
            [r["fixed"]["similarity"] for r in local]))
        entry["fixed_random"] = float(np.mean([r["fixed"]["random"] for r in local]))
        summary[str(shot)] = entry
    write_json(out / "summary.json", summary)
