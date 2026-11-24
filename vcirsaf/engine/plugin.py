"""SAF as a plug-in bank construction on an existing host detector.

Two hosts are reproduced with their feature handling and scorer untouched:

``patchcore``
    3x3 local averaging, 1% greedy coreset, top-1% pooled nearest-neighbour
    distance (the paper's PatchCore-style host).
``dino``
    raw DINOv2 patch tokens and top-1% pooling (the AnomalyDINO-style host).

For each query the driver builds three banks over the *same* host features:

``host``
    the host bank built from the support images only.
``+ same-size random``
    support bank plus as many random admissible candidates as SAF keeps for
    that query.
``+ SAF``
    support bank plus the candidates admitted for that query. The admission
    score is computed with the host's own features, and the host scorer is
    unchanged.

The decomposition reported in the paper is

    size effect   = random - host
    filter effect = SAF - random.

Output: ``<out>/records.json`` and ``<out>/summary.json``.
"""
from __future__ import annotations

import argparse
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

TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)


def local_average(tokens: torch.Tensor, side: int = 3) -> torch.Tensor:
    """3x3 neighbourhood average on the token grid, then L2-normalise."""
    grid = int(round(tokens.shape[1] ** 0.5))
    if grid * grid != tokens.shape[1]:
        return F.normalize(tokens.float(), dim=-1)
    images = tokens.reshape(tokens.shape[0], grid, grid, tokens.shape[-1])
    pooled = F.avg_pool2d(images.permute(0, 3, 1, 2), kernel_size=side,
                          stride=1, padding=1)
    return F.normalize(pooled.permute(0, 2, 3, 1).reshape(tokens.shape), dim=-1)


def greedy_coreset(bank: torch.Tensor, count: int) -> torch.Tensor:
    """Deterministic greedy k-center selection (PatchCore's coreset rule)."""
    bank = bank.float()
    if count >= bank.shape[0]:
        return bank
    chosen = [0]
    distance = torch.linalg.norm(bank - bank[0], dim=1)
    for _ in range(count - 1):
        index = int(torch.argmax(distance).item())
        chosen.append(index)
        distance = torch.minimum(distance,
                                 torch.linalg.norm(bank - bank[index], dim=1))
    return bank[sorted(set(chosen))]



def score_panels(tokens: torch.Tensor, bank: torch.Tensor, k: int,
                 smooth: bool) -> np.ndarray:
    """Host statistic: optional 3x3 smoothing, token distance, top-1% pooling."""
    query = F.normalize(tokens.float(), dim=-1)
    if smooth:
        query = local_average(query)
    distance = saf.token_distance(query, bank)
    return gate.top_mean(distance, k).float().cpu().numpy()

def _score(neigh: torch.Tensor, token_support: torch.Tensor,
           mask: np.ndarray, k: int) -> np.ndarray:
    kept = gate.min_over_slots(neigh, mask)
    return gate.top_mean(torch.minimum(token_support, kept), k).float().cpu().numpy()


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--styles", nargs="+", default=["patchcore", "dino"])
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--random-draws", type=int, default=5)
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
    records: list[dict] = []

    for category in categories:
        ctx = anchor.gate_context(args.dataset, category, device, model, transform,
                                  40, True)
        order = ctx["order"]
        width = order.shape[1]
        order_np = ctx["order_np"]
        raw = ctx["tokens"]
        support_cache: dict[str, torch.Tensor] = {}

        for style in args.styles:
            rng = np.random.default_rng(0)
            smooth = style == "patchcore"
            host = (local_average(raw.float()) if smooth else raw.float()).half()
            neigh = gate.neighbour_tensor(host, order).float()
            for shot in args.shots:
                for seed in args.seeds:
                    indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                    support = ep.load_support(ctx["case"], indices, device, model,
                                              transform, support_cache, ctx["archive"])
                    if smooth:
                        host_support = local_average(
                            support.flat.reshape(-1, 1024, support.flat.shape[-1]))
                        count = max(32, int(round(args.ratio * host_support.numel()
                                                  / host_support.shape[-1])))
                        bank = greedy_coreset(host_support.reshape(
                            -1, host_support.shape[-1]), count).half()
                    else:
                        bank = support.flat.half()
                        count = int(bank.shape[0])

                    token_support = saf.token_distance(host, bank).float()
                    panel_support = gate.top_mean(token_support, k
                                                  ).float().cpu().numpy()
                    mask, keep = saf.admission_mask(
                        order, panel_support, QUANTILE, MIN_KEEP)
                    keep_size = np.asarray([len(x) for x in keep], dtype=np.int64)
                    score_host = gate.top_mean(token_support, k
                                               ).float().cpu().numpy()
                    score_saf = _score(neigh, token_support, mask, k)

                    random_scores = []
                    for _ in range(args.random_draws):
                        draw = np.zeros_like(mask)
                        for i in range(mask.shape[0]):
                            candidates = [int(j) for j in order_np[i] if int(j) >= 0]
                            take = min(int(keep_size[i]), len(candidates))
                            if take:
                                for panel in rng.choice(np.asarray(candidates),
                                                        size=take, replace=False):
                                    where = np.flatnonzero(
                                        order_np[i] == int(panel))
                                    if where.size:
                                        draw[i, int(where[0])] = True
                        random_scores.append(float(binary_auroc(
                            ctx["labels"], _score(neigh, token_support, draw, k))))

                    record = {
                        "category": category, "style": style,
                        "shot": int(shot), "seed": int(seed),
                        "coreset": int(count),
                        "keep_mean": float(keep_size.mean()),
                        "n": int(host.shape[0]),
                        "support_coreset": float(binary_auroc(
                            ctx["labels"], score_host)),
                        "support_plus_random": float(np.mean(random_scores)),
                        "support_plus_saf": float(binary_auroc(
                            ctx["labels"], score_saf)),
                    }
                    records.append(record)
                    print("%-12s %-9s %dshot %d: host=%.4f rand=%.4f saf=%.4f"
                          % (category, style, shot, seed, record["support_coreset"],
                             record["support_plus_random"],
                             record["support_plus_saf"]), flush=True)
            del host, neigh
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "records.json", records)
    summary: dict[str, dict] = {}
    for style in args.styles:
        block = {}
        for shot in args.shots:
            local = [r for r in records if r["style"] == style and r["shot"] == int(shot)]
            if not local:
                continue
            host = float(np.mean([r["support_coreset"] for r in local]))
            random = float(np.mean([r["support_plus_random"] for r in local]))
            saf_value = float(np.mean([r["support_plus_saf"] for r in local]))
            block[str(shot)] = {
                "host": host, "random": random, "saf": saf_value,
                "size_effect": random - host,
                "filter_effect": saf_value - random,
            }
        summary[style] = block
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
