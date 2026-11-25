"""Admission-rule ablations on the frozen episodes.

One pass per class builds the shared, seed-independent objects (tokens, the
query-conditioned candidate pool, the per-slot distance tensor). Every variant is
then a different admission mask over the same slots, so the comparisons are
paired by construction.

Sub-commands (all on the same episodes, features, support sets and scorer):

  grid        q x min_keep sensitivity grid            (paper Table 8)
  topm        fixed budget Top-m, no quantile          (paper Table 8 / S2)
  floor       quantile only vs floor only vs both      (paper section 5.5)
  granularity image-level vs patch-level admission     (paper section 5.5)
  factorial   2x2 candidate pool x admission rule      (paper Table 12, Fig. 6)

Output: one JSON per sub-command under --out, plus a CSV of the episode records.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from ..cfg import constants, protocol
from ..data import features
from ..evaluation.metrics import binary_auroc, category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import episode as ep
from . import gate

TOP = float(constants.get("top_fraction").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)


def score_with(neigh: torch.Tensor, token_support: torch.Tensor,
               mask: np.ndarray, k: int) -> np.ndarray:
    """Host statistic over support U the masked slots of the neighbour tensor."""
    kept = gate.min_over_slots(neigh, mask)
    return gate.top_mean(torch.minimum(token_support, kept), k).float().cpu().numpy()


def mask_of(order_np: np.ndarray, keep: list[list[int]], width: int) -> np.ndarray:
    mask = np.zeros((order_np.shape[0], width), dtype=bool)
    for i, chosen in enumerate(keep):
        chosen_set = set(chosen)
        for slot, panel in enumerate(order_np[i]):
            if int(panel) >= 0 and int(panel) in chosen_set:
                mask[i, slot] = True
    return mask


def summarise(records: list[dict], variants: list[str]) -> dict:
    out = {}
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        categories = sorted({r["category"] for r in local})
        means = {v: float(np.mean([r[v] for r in local])) for v in variants}
        block = {"means": means, "n_episodes": len(local),
                 "n_categories": len(categories), "paired": {}}
        for variant in variants:
            if variant == "support":
                continue
            deltas = {}
            for category in categories:
                rows = [r for r in local if r["category"] == category]
                deltas[category] = float(np.mean([r[variant] - r["support"] for r in rows]))
            lo, hi = category_cluster_ci(deltas)
            block["paired"][variant] = {
                "mean": float(np.mean(list(deltas.values()))), "ci": [lo, hi],
                "class_wins": int(sum(1 for v in deltas.values() if v > 0)),
                "n_classes": len(deltas), "per_class": deltas}
        out[str(shot)] = block
    return out


def build_context(dataset: str, category: str, device, model, transform,
                  neighbours: int, exclude_siblings: bool):
    """Tokens, candidate pool, per-slot distances and panel identity."""
    case = ep.open_case(dataset, category)
    _, paths, labels = ep.kept_panels(case, dataset)
    tokens, cached = ep.load_tokens(dataset, category, case=case, device=device,
                                    model=model, transform=transform)
    if len(cached) != len(paths):
        raise RuntimeError("%s: token cache %d panels != protocol %d panels"
                           % (category, len(cached), len(paths)))
    order = saf.descriptor_neighbours(tokens, neighbours, ep.sample_ids(cached),
                                      exclude_siblings)
    neigh = gate.neighbour_tensor(tokens, order)
    return {"case": case, "tokens": tokens, "labels": labels, "paths": cached,
            "order": order, "order_np": order.cpu().numpy(), "neigh": neigh,
            "sample": ep.sample_ids(cached), "camera": ep.camera_ids(cached),
            "archive": ep.support_token_cache(dataset, category)}


def grids(args) -> int:
    """q x min_keep sensitivity grid (paper Table 8)."""
    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    quantiles = [float(q) for q in args.quantiles]
    floors = [int(m) for m in args.min_keeps]
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records: list[dict] = []
    for category in _categories(args):
        ctx = build_context(args.dataset, category, device, model, transform,
                            args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = [int(i) for i in __import__(
                    "vcirsaf.data.datasets", fromlist=["support_indices"]).support_indices(
                        ctx["case"], shot, seed)]
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "support": float(binary_auroc(ctx["labels"], panel_support))}
                for q in quantiles:
                    for m in floors:
                        keep = [saf.keep_neighbours([int(j) for j in ctx["order_np"][i]],
                                                    panel_support, q, m)
                                for i in range(ctx["order_np"].shape[0])]
                        mask = saf.admission_mask(ctx["order"], panel_support, q, m,
                                                  "quantile")[0]
                        score = score_with(ctx["neigh"], token_support, mask, k)
                        record["q%.2f_m%d" % (q, m)] = float(
                            binary_auroc(ctx["labels"], score))
                        record["keep_q%.2f_m%d" % (q, m)] = float(np.mean(
                            [len(x) for x in keep]))
                records.append(record)
                print("%-14s %dshot %d: support=%.4f q0.3m8=%.4f"
                      % (category, shot, seed, record["support"],
                         record["q0.30_m8"]), flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(out / "grid.json", {"quantiles": quantiles, "min_keeps": floors,
                                   "records": records,
                                   "summary": _grid_summary(records, quantiles, floors)})
    _write_csv(out / "grid.csv", records)
    print("wrote %s" % out)
    return 0


def _grid_summary(records, quantiles, floors) -> dict:
    out = {}
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        block = {}
        for q in quantiles:
            for m in floors:
                key = "q%.2f_m%d" % (q, m)
                block[key] = float(np.mean([r[key] for r in local]))
            block["q%.2f_keep" % q] = float(np.mean(
                [r["keep_q%.2f_m%d" % (q, MIN_KEEP)] for r in local]))
        out[str(shot)] = block
    return out


def topm(args) -> int:
    """Fixed-budget Top-m, no quantile (paper Table 8 / supplement S2)."""
    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    budgets = [int(b) for b in args.budgets]
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records = []
    for category in _categories(args):
        ctx = build_context(args.dataset, category, device, model, transform,
                            args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = [int(i) for i in _support_indices(ctx["case"], shot, seed)]
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "support": float(binary_auroc(ctx["labels"], panel_support))}
                mask_q = saf.admission_mask(ctx["order"], panel_support, args.quantile,
                                            MIN_KEEP)[0]
                record["q%.2f_m%d" % (args.quantile, MIN_KEEP)] = float(binary_auroc(
                    ctx["labels"], score_with(ctx["neigh"], token_support, mask_q, k)))
                for budget in budgets:
                    mask = saf.admission_mask(ctx["order"], panel_support, args.quantile,
                                              budget, "topm")[0]
                    record["top%d" % budget] = float(binary_auroc(
                        ctx["labels"], score_with(ctx["neigh"], token_support, mask, k)))
                records.append(record)
                print("%-14s %dshot %d: q=%.4f top8=%.4f"
                      % (category, shot, seed,
                         record["q%.2f_m%d" % (args.quantile, MIN_KEEP)],
                         record["top%d" % budgets[0]]), flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {}
    keys = ["support", "q%.2f_m%d" % (args.quantile, MIN_KEEP)] + [
        "top%d" % b for b in budgets]
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        categories = sorted({r["category"] for r in local})
        block = {"means": {key: float(np.mean([r[key] for r in local])) for key in keys}}
        for key in keys[1:]:
            deltas = {c: float(np.mean([r[key] - r["support"] for r in local
                                        if r["category"] == c])) for c in categories}
            lo, hi = category_cluster_ci(deltas)
            block["vs_support_" + key] = {"mean": float(np.mean(list(deltas.values()))),
                                          "ci": [lo, hi]}
        summary[str(shot)] = block
    write_json(out / "topm.json", {"budgets": budgets, "records": records,
                                   "summary": summary})
    _write_csv(out / "topm.csv", records)
    print("wrote %s" % out)
    return 0


def floor(args) -> int:
    """Quantile only, floor only, both (paper section 5.5)."""
    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records = []
    for category in _categories(args):
        ctx = build_context(args.dataset, category, device, model, transform,
                            args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = [int(i) for i in _support_indices(ctx["case"], shot, seed)]
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                width = ctx["order"].shape[1]
                keep_saf = [saf.keep_neighbours([int(j) for j in ctx["order_np"][i]],
                                                panel_support, args.quantile, args.min_keep)
                            for i in range(ctx["order_np"].shape[0])]
                keep_nofloor = [saf.keep_neighbours([int(j) for j in ctx["order_np"][i]],
                                                    panel_support, args.quantile, 0)
                                for i in range(ctx["order_np"].shape[0])]
                keep_flooronly = [saf.keep_neighbours_topm(
                    [int(j) for j in ctx["order_np"][i]], panel_support, args.min_keep)
                    for i in range(ctx["order_np"].shape[0])]
                masks = {"saf": mask_of(ctx["order_np"], keep_saf, width),
                         "no_floor": mask_of(ctx["order_np"], keep_nofloor, width),
                         "floor_only": mask_of(ctx["order_np"], keep_flooronly, width)}
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "support": float(binary_auroc(ctx["labels"], panel_support))}
                for name, mask in masks.items():
                    record[name] = float(binary_auroc(
                        ctx["labels"], score_with(ctx["neigh"], token_support, mask, k)))
                    record["keep_" + name] = float(mask.sum(1).mean())
                record["empty_no_floor"] = float((masks["no_floor"].sum(1) == 0).mean())
                records.append(record)
                print("%-14s %dshot %d: support=%.4f saf=%.4f no_floor=%.4f empty=%.2f"
                      % (category, shot, seed, record["support"], record["saf"],
                         record["no_floor"], record["empty_no_floor"]), flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = summarise(records, ["support", "saf", "no_floor", "floor_only"])
    for shot in summary:
        local = [r for r in records if str(r["shot"]) == shot]
        summary[shot]["empty_no_floor"] = float(np.mean([r["empty_no_floor"] for r in local]))
        summary[shot]["keep_saf"] = float(np.mean([r["keep_saf"] for r in local]))
    write_json(out / "floor.json", {"records": records, "summary": summary})
    _write_csv(out / "floor.csv", records)
    print("wrote %s" % out)
    return 0


def granularity(args) -> int:
    """Image-level vs patch-level admission (paper section 5.5).

    Patch level applies the same rule inside a query: each query token keeps the
    candidate tokens whose support score is below the batch quantile, so the
    reference for a token is its own admitted token set instead of its whole
    admitted panels.
    """
    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records = []
    for category in _categories(args):
        ctx = build_context(args.dataset, category, device, model, transform,
                            args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = [int(i) for i in _support_indices(ctx["case"], shot, seed)]
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                image_mask = saf.admission_mask(ctx["order"], panel_support,
                                                args.quantile, args.min_keep)[0]
                image_score = score_with(ctx["neigh"], token_support, image_mask, k)
                patch_score = patch_level_scores(ctx, bank, token_support,
                                                 panel_support, args.quantile, k)
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "support": float(binary_auroc(ctx["labels"], panel_support)),
                          "image": float(binary_auroc(ctx["labels"], image_score)),
                          "patch": float(binary_auroc(ctx["labels"], patch_score))}
                records.append(record)
                print("%-14s %dshot %d: image=%.4f patch=%.4f"
                      % (category, shot, seed, record["image"], record["patch"]),
                      flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(out / "granularity.json",
               {"records": records, "summary": summarise(records, ["support", "image", "patch"])})
    _write_csv(out / "granularity.csv", records)
    print("wrote %s" % out)
    return 0

def _shared_bank_score(flat: torch.Tensor, token_support: torch.Tensor, panels, k: int) -> np.ndarray:
    """Score every query against support U one *shared* set of batch panels.

    The global-pool arm of the 2x2 design does not use per-query neighbours: a
    single bank is built from the same panel indices for every query, which is
    what "shared library" means in the paper. Reusing the neighbour tensor here
    would silently turn it into the query-conditioned arm. The reference set in
    this arm is the shared batch bank alone, not the union with the support bank
    evaluated twice: the fused statistic is min(d_to_shared, d_to_support) and
    then the same top-1% pooling, exactly as the archived control computed it.
    """
    extra = flat[torch.as_tensor(panels, device=flat.device)].reshape(-1, flat.shape[-1])
    fused = torch.minimum(saf.token_distance(flat, extra), token_support)
    return gate.top_mean(fused, k).float().cpu().numpy()
def patch_level_scores(ctx, bank, token_support, panel_support, quantile, k) -> np.ndarray:
    """Admission inside each query: keep candidate tokens below the batch quantile."""
    threshold = float(np.quantile(panel_support, quantile))
    tokens = ctx["tokens"]
    flat = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
    scores = np.empty(flat.shape[0], dtype=np.float64)
    for i in range(flat.shape[0]):
        neighbours = [int(j) for j in ctx["order_np"][i] if int(j) >= 0]
        accepted = [j for j in neighbours if panel_support[j] <= threshold]
        if len(accepted) < saf.MIN_KEEP:
            accepted = sorted(neighbours, key=lambda j: panel_support[j])[:saf.MIN_KEEP]
        if accepted:
            extra = flat[torch.as_tensor(accepted, device=flat.device)].reshape(
                -1, flat.shape[-1])
            bank_flat = torch.cat([bank.flat, extra], dim=0)
        else:
            bank_flat = bank.flat
        distance = saf.token_distance(flat[i:i + 1], bank_flat)
        scores[i] = float(gate.top_mean(distance, k)[0])
    return scores


def _per_query_global_scores(flat: torch.Tensor, token_support: torch.Tensor,
                               sample: np.ndarray, panel_support: np.ndarray,
                               budget: int, mode: str, rng: np.random.Generator,
                               k: int) -> np.ndarray:
    """Global-pool scores with query-specific same-sample exclusion († control)."""
    n = flat.shape[0]
    dim = flat.shape[-1]
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        allowed = np.flatnonzero(sample != sample[i])
        take = min(int(budget), int(allowed.size))
        if take == 0:
            scores[i] = float("nan")
            continue
        if mode == "top":
            chosen = allowed[np.argsort(panel_support[allowed])[:take]]
        elif mode == "random":
            chosen = rng.choice(allowed, size=take, replace=False)
        else:
            raise ValueError(mode)
        selected = flat[torch.as_tensor(chosen, device=flat.device)].reshape(-1, dim)
        kept = saf.token_distance(flat[i:i + 1], selected)[0]
        fused = torch.minimum(token_support[i], kept)
        scores[i] = float(gate.top_mean(fused[None, :], k)[0].item())
    return scores


def factorial(args) -> int:
    """2x2 candidate pool x admission rule at a fixed budget (paper Table 12)."""
    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    k = max(1, int(round(TOP * 1024)))
    budget = int(args.budget)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    records = []
    for category in _categories(args):
        ctx = build_context(args.dataset, category, device, model, transform,
                            args.neighbours, args.exclude_siblings)
        support_cache: dict[str, torch.Tensor] = {}
        n = ctx["order_np"].shape[0]
        for shot in args.shots:
            for seed in args.seeds:
                indices = [int(i) for i in _support_indices(ctx["case"], shot, seed)]
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                rng_cond = np.random.default_rng(
                    zlib.crc32(("cond|%s|%d|%d" % (
                        category, shot, seed)).encode()) % (2 ** 32))
                rng = np.random.default_rng(
                    zlib.crc32(("%s|%d|%d" % (category, shot, seed)).encode())
                    % (2 ** 32))
                width = ctx["order"].shape[1]
                tokens = ctx["tokens"].float()
                flat = tokens.reshape(tokens.shape[0], tokens.shape[1], -1)
                # --- query-conditioned pool: the query's own neighbour slots
                cond_order = ctx["order_np"]
                cond_top = mask_of(cond_order, [
                    sorted([int(j) for j in cond_order[i] if int(j) >= 0],
                           key=lambda j: panel_support[j])[:budget] for i in range(n)], width)
                cond_random = mask_of(cond_order, [
                    rng_cond.choice([int(j) for j in cond_order[i] if int(j) >= 0],
                                    size=min(budget, len([j for j in cond_order[i]
                                                          if int(j) >= 0])),
                                    replace=False).tolist() for i in range(n)], width)
                # --- global pool: one shared bank of batch panels, identical for
                # every query (this is the "shared library" arm of the 2x2).
                global_top_panels = list(np.argsort(panel_support)[:budget])
                # The shared random draw consumes its own generator seeded exactly
                # like the archived protocol, so the draw is the same one.
                rng_shared = np.random.default_rng(
                    zlib.crc32(("%s|%d|%d" % (category, shot, seed)).encode()) % (2 ** 32))
                global_random_panels = np.sort(
                    rng_shared.choice(n, budget, replace=False)).tolist()
                score_cond_top = score_with(ctx["neigh"], token_support, cond_top, k)
                score_cond_random = score_with(ctx["neigh"], token_support, cond_random, k)
                score_global_top = _shared_bank_score(flat, token_support, global_top_panels, k)
                score_global_random = _shared_bank_score(flat, token_support,
                                                        global_random_panels, k)
                score_global_top_excl = _per_query_global_scores(
                    flat, token_support, ctx["sample"], panel_support, budget,
                    "top", rng, k)
                score_global_random_excl = _per_query_global_scores(
                    flat, token_support, ctx["sample"], panel_support, budget,
                    "random", rng, k)
                record = {"category": category, "shot": int(shot), "seed": int(seed),
                          "support": float(binary_auroc(ctx["labels"], panel_support)),
                          "full_saf": float(binary_auroc(ctx["labels"], score_with(
                              ctx["neigh"], token_support,
                              saf.admission_mask(ctx["order"], panel_support,
                                                 args.quantile, args.min_keep)[0], k))),
                          "cond_topm": float(binary_auroc(ctx["labels"], score_cond_top)),
                          "cond_random": float(binary_auroc(ctx["labels"], score_cond_random)),
                          "global_topm": float(binary_auroc(ctx["labels"], score_global_top)),
                          "global_random": float(binary_auroc(ctx["labels"],
                                                             score_global_random)),
                          "global_topm_excl": float(binary_auroc(
                              ctx["labels"], score_global_top_excl)),
                          "global_random_excl": float(binary_auroc(
                              ctx["labels"], score_global_random_excl)),
                          "keep_cond_topm": float(cond_top.sum(1).mean()),
                          "keep_cond_random": float(cond_random.sum(1).mean()),
                          "keep_global_topm": float(budget),
                          "keep_global_random": float(budget)}
                records.append(record)
                print("%-14s %dshot %d: cond_top=%.4f cond_rand=%.4f global_top=%.4f"
                      % (category, shot, seed, record["cond_topm"],
                         record["cond_random"], record["global_topm"]), flush=True)
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    variants = ["support", "full_saf", "cond_topm", "cond_random", "global_topm",
                "global_random", "global_topm_excl", "global_random_excl"]
    summary = summarise(records, variants)
    pooled = _factorial_deltas(records)
    write_json(out / "factorial.json", {"budget": budget, "records": records,
                                        "summary": summary, "effects": pooled})
    _write_csv(out / "factorial.csv", records)
    print("wrote %s" % out)
    return 0


def _factorial_deltas(records: list[dict]) -> dict:
    """Main effects, simple effects and the interaction of the 2x2 design."""
    out = {}
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        categories = sorted({r["category"] for r in local})
        cells = {name: {c: float(np.mean([r[name] - r["support"] for r in local
                                          if r["category"] == c])) for c in categories}
                 for name in ("cond_topm", "cond_random", "global_topm",
                              "global_random", "global_topm_excl",
                              "global_random_excl")}
        effect = {}
        for label, pair in (("pool_main", ("cond_topm", "global_topm")),
                            ("rule_main", ("cond_topm", "cond_random")),
                            ("pool_simple_random", ("cond_random", "global_random")),
                            ("rule_simple_global", ("global_topm", "global_random")),
                            ("pool_simple_rule", ("cond_topm", "global_topm")),
                            ("interaction", None),
                            ("interaction_excl", ("cond_topm", "cond_random",
                                                  "global_topm_excl",
                                                  "global_random_excl"))):
            if label in ("interaction", "interaction_excl"):
                if label == "interaction":
                    hi, lo = "global_topm", "global_random"
                else:
                    hi, lo = "global_topm_excl", "global_random_excl"
                deltas = {c: (cells["cond_topm"][c] - cells["cond_random"][c])
                          - (cells[hi][c] - cells[lo][c]) for c in categories}
            else:
                deltas = {c: cells[pair[0]][c] - cells[pair[1]][c] for c in categories}
            lo, hi = category_cluster_ci(deltas)
            effect[label] = {"mean": float(np.mean(list(deltas.values()))),
                             "ci": [lo, hi],
                             "class_wins": int(sum(1 for v in deltas.values() if v > 0)),
                             "n_classes": len(deltas), "per_class": deltas}
        effect["cells"] = cells
        out[str(shot)] = effect
    return out


def _support_indices(case, shot, seed):
    from ..data import datasets as ds
    return ds.support_indices(case, int(shot), int(seed))


def _categories(args) -> list[str]:
    from ..data import datasets as ds
    categories = ds.categories(args.dataset)
    if args.categories:
        categories = [c for c in categories if c in args.categories]
    return categories


def _write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["grid", "topm", "floor", "granularity",
                                            "factorial"])
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--quantiles", nargs="+", default=["0.2", "0.3", "0.4", "0.5"])
    parser.add_argument("--min-keeps", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--quantile", type=float, default=QUANTILE)
    parser.add_argument("--min-keep", type=int, default=MIN_KEEP)
    parser.add_argument("--neighbours", type=int, default=NEIGHBOURS)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--exclude-siblings", action="store_true", default=True)
    parser.add_argument("--no-exclude-siblings", dest="exclude_siblings",
                        action="store_false")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    handler = {"grid": grids, "topm": topm, "floor": floor,
               "granularity": granularity, "factorial": factorial}[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(run())
