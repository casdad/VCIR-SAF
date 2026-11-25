"""External and mechanism-level baselines on the identical episodes.

Everything here runs on the same features, the same support indices and the same
test batch as the method, so every row is a paired comparison:

  patchcore   PatchCore's scoring structure (3x3 averaging + 1% coreset + max
              pooling) on DINOv2-S/14 tokens
  anomalydino raw tokens + top-1% pooling = the paper's "pure support" branch
  subspacead  PCA fitted on support tokens, reconstruction residual, top-1%
  fastref     support prototype refined once by the batch queries, most
              anomalous 5% of batch tokens suppressed
  visionad    support U horizontal-flip augmented support, retrieval bank that
              does not grow
  dt20        patch-level seed-bank cleaning: throw away the most suspicious 20%
              of candidate patches, merge, then coreset to the 8-image budget

The DT20 row is what makes the paper's claim narrow: seed-distance ranking at
*patch* level does not separate defects at a 50% defect rate, whereas
image-level admission does.

Output: <out>/<name>.json for each baseline plus a combined summary.json
"""
from __future__ import annotations

import argparse
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..cfg import constants, protocol
from ..data import datasets, features
from ..evaluation.metrics import binary_auroc
from ..models import saf
from ..utils.io import write_json
from . import anchor
from . import episode as ep
from . import gate
from .plugin import greedy_coreset, local_average, score_panels

TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)


def patchcore(flat: torch.Tensor, support: torch.Tensor, k: int) -> np.ndarray:
    tokens = local_average(flat.float())
    bank = local_average(support.reshape(-1, flat.shape[1],
                                         support.shape[-1]).float()).reshape(
        -1, support.shape[-1])
    count = max(1, int(round(0.01 * bank.shape[0])))
    return score_panels(tokens, greedy_coreset(bank, count), k, smooth=False)


def anomalydino(flat: torch.Tensor, support: torch.Tensor, k: int) -> np.ndarray:
    return score_panels(flat.float(), support, k, smooth=False)


def subspacead(flat: torch.Tensor, support: torch.Tensor, k: int,
               var_keep: float = 0.95) -> np.ndarray:
    query = flat.float().reshape(flat.shape[0], flat.shape[1], -1)
    bank = support.float()
    centred = bank - bank.mean(dim=0, keepdim=True)
    covariance = centred.T @ centred / max(bank.shape[0] - 1, 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    energy = torch.cumsum(eigenvalues.detach().cpu(), dim=0)
    energy = energy / energy[-1]
    components = int(torch.searchsorted(energy, torch.tensor(var_keep)).item()) + 1
    basis = eigenvectors[:, :components]
    centred_query = query - bank.mean(dim=0, keepdim=True)
    residual = centred_query - (centred_query @ basis) @ basis.T
    distance = torch.linalg.norm(residual, dim=-1)
    return gate.top_mean(distance, k).float().cpu().numpy()


def fastref(flat: torch.Tensor, support: torch.Tensor, k: int,
            alpha: float = 0.3, suppress: float = 0.05) -> np.ndarray:
    """Query-refined normal prototype with anomaly suppression (FastRef-style).

    Each support token is pulled towards its nearest unsuppressed in-batch token;
    the suppression threshold is the 95th percentile of all query-token distances
    to the support bank. No test panel is inserted into the reference bank.
    """
    dim = flat.shape[-1]
    sup = F.normalize(support.reshape(-1, dim).float(), dim=-1)
    distance = saf.token_distance(flat, support).reshape(-1).float()
    threshold = torch.quantile(distance, 1.0 - suppress)
    del distance
    panels = F.normalize(flat[::5].float(), dim=-1)
    keep = (saf.token_distance(flat[::5], support).reshape(-1).float()
            <= threshold)
    candidates = panels.reshape(-1, dim)[keep].contiguous()
    if candidates.shape[0] == 0:
        candidates = panels.reshape(-1, dim)
    nearest = []
    for start in range(0, sup.shape[0], 256):
        block = sup[start:start + 256]
        best = None
        best_value = None
        for offset in range(0, candidates.shape[0], 16384):
            piece = candidates[offset:offset + 16384]
            values, index = (block @ piece.T).max(dim=1)
            chosen = piece[index]
            if best is None:
                best, best_value = chosen, values
            else:
                better = values > best_value
                best = torch.where(better[:, None], chosen, best)
                best_value = torch.where(better, values, best_value)
        nearest.append(best)
    nearest = torch.cat(nearest, dim=0)
    prototype = F.normalize((1.0 - alpha) * sup + alpha * nearest, dim=-1)
    distance = saf.token_distance(flat, prototype)
    return gate.top_mean(distance, k).float().cpu().numpy()


def fastref_per_query(flat: torch.Tensor, support: torch.Tensor, k: int,
                      alpha: float = 0.3, suppress: float = 0.05) -> np.ndarray:
    """Faithful single-query FastRef-style refinement (slower reference path).

    The batch-level :func:`fastref` above reuses one prototype across the whole
    test batch; the original FastRef refines the prototype for each query. This
    function implements the latter and is kept as an audit/formal-SOTA option,
    not as the default archived adapted row.
    """
    dim = flat.shape[-1]
    sup = F.normalize(support.reshape(-1, dim).float(), dim=-1)
    scores = np.empty(flat.shape[0], dtype=np.float64)
    for index in range(flat.shape[0]):
        query = F.normalize(flat[index].float(), dim=-1)
        distance = saf.token_distance(query[None], sup)[0]
        threshold = torch.quantile(distance, 1.0 - suppress)
        keep = distance <= threshold
        source = query[keep] if bool(keep.any()) else query
        nearest = []
        for start in range(0, sup.shape[0], 256):
            block = sup[start:start + 256]
            values = block @ source.T
            nearest.append(source[values.argmax(dim=1)])
        prototype = F.normalize((1.0 - alpha) * sup
                                + alpha * torch.cat(nearest, dim=0), dim=-1)
        scores[index] = gate.top_mean(
            saf.token_distance(query[None], prototype), k)[0]
    return scores

def visionad(flat: torch.Tensor, support: torch.Tensor, flip: torch.Tensor,
             k: int) -> np.ndarray:
    """VisionAD-inspired retrieval baseline (support augmentation only).

    The shipped adaptation retains the support-set horizontal-flip augmentation
    and nearest-neighbour retrieval, but not VisionAD's multi-layer feature
    fusion. It must be described as inspired/adapted, not as a full official
    VisionAD reproduction.
    """
    bank = torch.cat([support, flip.reshape(-1, flip.shape[-1])], dim=0)
    return score_panels(flat.float(), bank, k, smooth=False)


def dt20(flat: torch.Tensor, support: torch.Tensor, budget_panels: int,
         subsample: float = 0.1, drop: float = 0.2,
         rng: np.random.Generator | None = None) -> dict:
    """Patch-level seed-bank cleaning (Kalantary & Khoramdel 2026).

    The archived protocol draws a uniform 10% candidate subsample with a fixed
    per-episode RNG, then drops the most suspicious 20% and enforces an
    eight-panel patch budget. The RNG argument makes that sequence explicit.
    """
    tokens = flat.float().reshape(flat.shape[0], flat.shape[1], -1)
    candidates = tokens.reshape(-1, tokens.shape[-1])
    seed = support.float()
    if subsample < 1.0:
        if rng is None:
            step = max(1, int(round(1.0 / subsample)))
            candidates = candidates[::step]
        else:
            count = max(1, int(subsample * candidates.shape[0]))
            take = np.sort(rng.choice(candidates.shape[0], size=count,
                                      replace=False))
            candidates = candidates[torch.as_tensor(take, device=candidates.device)]
    distance = saf.token_distance(candidates.unsqueeze(0), seed)[0].reshape(-1)
    keep_count = int(round((1.0 - drop) * distance.numel()))
    threshold = torch.topk(distance, keep_count, largest=False).values.max()
    kept = candidates[distance <= threshold]
    merged = torch.cat([seed, kept], dim=0)
    budget = int(budget_panels * tokens.shape[1])
    bank = greedy_coreset(merged, min(budget, merged.shape[0]))
    return {"bank": bank, "kept": int(kept.shape[0]),
            "seed_patches": int(seed.shape[0]),
            "candidates": int(distance.numel())}


def mrh(flat: torch.Tensor, support: torch.Tensor,
        panel_support: np.ndarray, shot: int, k: int,
        drop: float = 0.20) -> np.ndarray:
    """Image-level "When More References Hurt" [15] adaptation.

    Drop the most suspicious 20% of batch panels by support score, then select a
    fixed number of panels by farthest-point sampling over the global
    descriptors. The bank is global (one per episode), as in the original
    method; a selected query removes itself from its own bank at scoring time.
    """
    budget = 12 if int(shot) == 4 else 8
    descriptor = saf.descriptors(flat).float()
    threshold = float(np.quantile(panel_support, 1.0 - drop))
    clean = np.flatnonzero(panel_support <= threshold)
    if clean.size == 0:
        return score_panels(flat.float(), support, k, smooth=False)
    first = int(clean[int(np.argmin(panel_support[clean]))])
    chosen = [first]
    similarity = descriptor @ descriptor[first]
    for _ in range(min(budget, clean.size) - 1):
        remaining = np.asarray([i for i in clean if i not in set(chosen)], dtype=int)
        if remaining.size == 0:
            break
        pick = int(remaining[int(np.argmin(similarity[remaining].cpu().numpy()))])
        chosen.append(pick)
        similarity = torch.maximum(similarity, descriptor @ descriptor[pick])
    extra = flat[torch.as_tensor(chosen, device=flat.device)].reshape(
        -1, flat.shape[-1])
    bank = torch.cat([support.reshape(-1, support.shape[-1]), extra], dim=0)
    scores = score_panels(flat.float(), bank, k, smooth=False)
    for index in chosen:
        rest = [j for j in chosen if j != index]
        if not rest:
            continue
        other = torch.cat([support.reshape(-1, support.shape[-1]),
                           flat[torch.as_tensor(rest, device=flat.device)].reshape(
                               -1, flat.shape[-1])], dim=0)
        scores[index] = score_panels(flat[index:index + 1].float(), other, k,
                                     smooth=False)[0]
    return scores


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--fastref-mode", choices=["batch", "per-query"],
                        default="batch",
                        help="batch = archived adapted row; per-query = "
                             "single-query refinement")
    parser.add_argument("--names", nargs="+",
                        default=["patchcore", "anomalydino", "subspacead",
                                 "fastref", "visionad", "dt20", "mrh"])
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
    pooled: dict[str, list[dict]] = defaultdict(list)
    for category in categories:
        ctx = anchor.gate_context(args.dataset, category, device, model, transform,
                                  40, True)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                support = ep.load_support(ctx["case"], indices, device, model,
                                          transform, support_cache, ctx["archive"])
                flip = features.extract_tokens_from_paths(
                    [str(ctx["case"].train_normal[int(i)]) for i in indices],
                    model, device, transform)
                flip = torch.flip(flip.reshape(1, -1, flip.shape[-1]),
                                  dims=[2])[0].to(device)
                token_support = saf.token_distance(ctx["tokens"], support.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                base = {"category": category, "shot": int(shot), "seed": int(seed),
                        "support": float(binary_auroc(ctx["labels"], panel_support))}
                scorers = {
                    "patchcore": lambda: patchcore(ctx["tokens"], support.flat, k),
                    "anomalydino": lambda: anomalydino(ctx["tokens"], support.flat, k),
                    "subspacead": lambda: subspacead(ctx["tokens"], support.flat, k),
                    "fastref": (lambda: fastref_per_query(
                        ctx["tokens"], support.flat, k)
                        if args.fastref_mode == "per-query"
                        else fastref(ctx["tokens"], support.flat, k)),
                    "visionad": lambda: visionad(ctx["tokens"], support.flat, flip, k),
                }
                for name in args.names:
                    if name == "mrh":
                        score = mrh(ctx["tokens"], support.flat, panel_support,
                                    int(shot), k)
                        pooled[name].append({**base, "value": float(
                            binary_auroc(ctx["labels"], score))})
                        continue
                    if name == "dt20":
                        dt20_rng = np.random.default_rng(
                            zlib.crc32(("%s|%d|%d|dt20" % (
                                category, shot, seed)).encode()) % (2 ** 32))
                        cleaned = dt20(ctx["tokens"], support.flat, 8,
                                       rng=dt20_rng)
                        score = score_panels(ctx["tokens"].float(),
                                             cleaned["bank"], k, smooth=False)
                        pooled[name].append({**base,
                                             "dt20_matched": float(binary_auroc(
                                                 ctx["labels"], score)),
                                             "seed_only": base["support"],
                                             "bank_patches": int(cleaned["bank"].shape[0]),
                                             "seed_patches": int(cleaned["seed_patches"])})
                        continue
                    scorer = scorers.get(name)
                    if scorer is None:
                        raise SystemExit("unknown baseline %r" % name)
                    pooled[name].append({**base, "value": float(binary_auroc(
                        ctx["labels"], scorer()))})
                print("%-12s %dshot %d: %s" % (category, shot, seed,
                      {name: round(pooled[name][-1].get("value",
                        pooled[name][-1].get("dt20_matched")), 4)
                       for name in args.names}), flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {}
    for name, rows in pooled.items():
        write_json(out / (name + ".json"), rows)
        summary[name] = {}
        for shot in args.shots:
            local = [r for r in rows if r["shot"] == shot]
            if not local:
                continue
            key = "value" if "value" in local[0] else "dt20_matched"
            summary[name][str(shot)] = {
                "auroc": float(np.mean([r[key] for r in local])),
                "support": float(np.mean([r["support"] for r in local]))}
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
