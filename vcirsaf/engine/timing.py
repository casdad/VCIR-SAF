"""End-to-end cost and peak memory for the three detection paths (Table 14).

One frozen 4-shot Real-IAD-QS episode, 600 raw query images, short edge 512 and
centre crop 448. Every method starts from the files on disk and ends at the 600
image-level scores; model loading and the first CUDA initialisation are outside
the timed region.

Reported per query:
    end-to-end            support encoding + query encoding + head
    non-encoding stage    retrieval, admission, bank composition and scoring
    peak allocated MiB    torch.cuda.max_memory_allocated, including the model

The three paths are PatchCore-style (3x3 averaging + 1% coreset), pure support
(raw tokens, top-1% pooling) and VCIR-SAF (support + per-query admitted panels).
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..cfg import constants, protocol
from ..data import datasets, features
from ..models import saf
from ..utils.io import write_json
from . import episode as ep
from . import gate
from .plugin import greedy_coreset, local_average

TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _encode(paths, model, transform, device, batch: int = 8) -> torch.Tensor:
    buffer = torch.empty((len(paths), 1024, 384), dtype=torch.float16, device="cpu")
    for start in range(0, len(paths), batch):
        images = []
        for path in paths[start:start + batch]:
            with Image.open(path) as handle:
                tensor = transform(handle.convert("RGB"))
            images.append((tensor.permute(1, 2, 0).numpy() * 255.0
                           ).round().astype(np.uint8))
        token = features.extract_tokens(model, images, device, batch=batch)
        buffer[start:start + len(images)].copy_(token.half().cpu())
    return buffer.to(device)


def _scores(method: str, query: torch.Tensor, support: torch.Tensor,
            paths: list[str], k: int) -> np.ndarray:
    flat_support = support.reshape(-1, support.shape[-1])
    if method == "patchcore":
        bank = local_average(support)
        memory = greedy_coreset(bank.reshape(-1, bank.shape[-1]),
                                max(1, int(round(0.01 * bank.numel()
                                                 / bank.shape[-1]))))
        distance = saf.token_distance(local_average(query), memory)
        return gate.top_mean(distance, k).float().cpu().numpy()
    token_support = saf.token_distance(query, flat_support)
    if method == "support":
        return gate.top_mean(token_support, k).float().cpu().numpy()
    if method == "saf":
        order = saf.descriptor_neighbours(query, NEIGHBOURS, ep.sample_ids(paths), True)
        neigh = gate.neighbour_tensor(query, order)
        panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
        mask = saf.admission_mask(order, panel_support, QUANTILE, MIN_KEEP)[0]
        kept = gate.min_over_slots(neigh, mask)
        return gate.top_mean(torch.minimum(token_support, kept), k
                             ).float().cpu().numpy()
    raise ValueError("unknown method %r" % method)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="audiojack")
    parser.add_argument("--seed", type=int, default=20261041)
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="accepted for recipe compatibility; --seed is used")
    parser.add_argument("--shots", nargs="+", type=int, default=None,
                        help="accepted for recipe compatibility; --shot is used")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--encode-batch", type=int, default=1,
                        help="images per forward; 1 reproduces the paper's "
                             "single-image encoding protocol, 8 is a faster "
                             "non-paper throughput mode")
    parser.add_argument("--max-images", type=int, default=0,
                        help="limit the query set for a smoke test (0 = all)")
    parser.add_argument("--methods", nargs="+",
                        default=["patchcore", "support", "saf"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite an existing run: %s" % out)
    out.mkdir(parents=True)

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("timing requires a CUDA device (allocated-memory peak)")
    protocol.seed_all(args.seed, strict=True, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    case = ep.open_case("Real-IAD-QS", args.category)
    _, paths, labels = ep.kept_panels(case, "Real-IAD-QS")
    if args.max_images:
        paths = paths[:args.max_images]
        labels = labels[:args.max_images]
    indices = datasets.support_indices(case, args.shot, args.seed)
    support_paths = [str(case.train_normal[int(i)]) for i in indices]
    k = max(1, int(round(TOP * 1024)))

    # Warm up the model and allocator outside every timed region.
    _ = _encode(paths[:2], model, transform, device, args.encode_batch)
    _ = _encode(support_paths, model, transform, device, args.encode_batch)
    _sync(device)

    records = []
    order = list(args.methods)
    for iteration in range(args.repeats + 1):
        if iteration:
            shift = (iteration - 1) % len(order)
            order = order[shift:] + order[:shift]
        for method in order:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            start = time.perf_counter()
            support = _encode(support_paths, model, transform, device, args.encode_batch)
            _sync(device)
            split = time.perf_counter()
            query = _encode(paths, model, transform, device, args.encode_batch)
            _sync(device)
            encoded = time.perf_counter()
            scores = _scores(method, query, support, paths, k)
            _sync(device)
            end = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(device) / 2 ** 20
            record = {
                "phase": "warmup" if iteration == 0 else "timed",
                "iteration": iteration, "method": method,
                "support_images": len(support_paths), "query_images": len(paths),
                "e2e_ms_per_query": (end - start) * 1000.0 / len(paths),
                "encoder_ms_per_query": (encoded - start) * 1000.0 / len(paths),
                "non_encoder_ms_per_query": (end - encoded) * 1000.0 / len(paths),
                "peak_allocated_MiB": float(peak),
                "n_scores": int(scores.size),
                "finite": bool(np.isfinite(scores).all()),
            }
            records.append(record)
            print("%s %-10s %7.3f ms/query (encode %.3f, head %.3f), peak %.2f MiB"
                  % (record["phase"], method, record["e2e_ms_per_query"],
                     record["encoder_ms_per_query"],
                     record["non_encoder_ms_per_query"], peak), flush=True)
            del support, query, scores

    write_json(out / "runs.json", records)
    summary = {}
    for method in args.methods:
        runs = [r for r in records if r["phase"] == "timed" and r["method"] == method]
        if not runs:
            continue
        summary[method] = {
            "e2e_ms_per_query": statistics.mean(r["e2e_ms_per_query"] for r in runs),
            "encoder_ms_per_query": statistics.mean(
                r["encoder_ms_per_query"] for r in runs),
            "non_encoder_ms_per_query": statistics.mean(
                r["non_encoder_ms_per_query"] for r in runs),
            "peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in runs),
            "repeats": len(runs),
        }
    write_json(out / "summary.json", {
        "category": args.category, "seed": args.seed, "shot": args.shot,
        "methods": summary})
    print("wrote %s" % out)
    return 0
