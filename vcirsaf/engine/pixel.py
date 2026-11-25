"""Pixel-level localisation on Real-IAD-QS (paper Figure 9b, section 5.6.2).

Two nearest-neighbour branches and one host control are scored on the same
episodes and masks:

``support``
    AnomalyDINO-style pure-support bank, raw tokens, top-1% pooled distance.
``saf``
    VCIR-SAF: support bank plus the query's admitted panels, same pooling.
``patchcore``
    PatchCore-style host: 3x3 local averaging, a 1% greedy coreset from the four
    support images, and the minimum cosine distance to that coreset.

The 32x32 token map is upsampled to 448x448 with bilinear interpolation (the
same rule for every branch).  Pixel-AUROC pools all pixels of all test panels;
AUPRO is computed per anomalous image up to FPR 0.30 and averaged over those
images, following the paper.

Ground-truth masks come from the official Real-IAD JSON ``mask_path`` fields.
Images without a mask entry are treated as all-normal, as in the archived run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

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
NEIGHBOURS = int(constants.get("saf_neighbours").value)
GRID = (32, 32)


def _mask_index(category: str) -> dict[str, Path]:
    root = protocol.REAL_IAD_ROOT
    payload = json.loads(
        (root / "jsons" / "realiad_jsons" / (category + ".json")).read_text(
            encoding="utf-8"))
    image_root = root / "extracted" / "Real-IAD" / category
    mapping = {}
    for item in payload["test"]:
        if not item.get("mask_path"):
            continue
        image = (image_root / item["image_path"]).resolve()
        mapping[str(image)] = (image_root / item["mask_path"]).resolve()
    return mapping


def _masks(paths, labels, mask_transform, index: dict[str, Path],
           allow_missing: bool = False) -> np.ndarray:
    """Load ground-truth masks; a defect panel without a mask is an error.

    Normal panels legitimately have no mask entry and receive an all-zero mask.
    Silently treating a *defect* panel as all-normal corrupts both Pixel-AUROC
    and AUPRO, so the default is strict. ``allow_missing`` exists only for a
    diagnostic run and is recorded in the output metadata.
    """
    output = []
    missing_defect = []
    for index_panel, path in enumerate(paths):
        mask_path = index.get(str(Path(path).resolve()))
        if mask_path is not None and Path(mask_path).is_file():
            with Image.open(mask_path) as handle:
                output.append(np.asarray(mask_transform(handle.convert("L"))))
        elif int(labels[index_panel]) == 1 and not allow_missing:
            missing_defect.append(str(path))
            output.append(np.zeros((448, 448), dtype=np.uint8))
        else:
            output.append(np.zeros((448, 448), dtype=np.uint8))
    if missing_defect:
        raise RuntimeError(
            "%d defect panels have no ground-truth mask (first: %s). "
            "Install the official Real-IAD masks or pass --allow-missing-masks "
            "only for a diagnostic run." % (len(missing_defect), missing_defect[0]))
    return np.stack(output)


def pro_auc(anomaly: np.ndarray, mask: np.ndarray, max_fpr: float = 0.30,
            thresholds: int = 200) -> float:
    """Per-region overlap AUC up to the requested false-positive rate."""
    scores = anomaly.reshape(-1)
    positive = mask.reshape(-1) > 0
    if positive.sum() == 0:
        return float("nan")
    labels, regions = ndimage.label(mask > 0)
    if regions == 0:
        return float("nan")
    flat_labels = labels.reshape(-1)
    low, high = float(scores.min()), float(scores.max())
    if high <= low:
        return float("nan")
    cuts = np.linspace(high, low, thresholds)
    normal = np.sort(scores[~positive])
    if normal.size == 0:
        return float("nan")
    fpr = (normal.size - np.searchsorted(normal, cuts, side="left")) / normal.size
    overlap = np.empty((thresholds, regions), dtype=np.float64)
    for region in range(1, regions + 1):
        values = np.sort(scores[flat_labels == region])
        overlap[:, region - 1] = (
            values.size - np.searchsorted(values, cuts, side="left")) / max(
                1, values.size)
    overlap = overlap.mean(axis=1)
    order = np.argsort(fpr)
    fpr, overlap = fpr[order], overlap[order]
    keep = fpr <= max_fpr
    if keep.sum() < 2:
        return float("nan")
    fpr_keep, overlap_keep = fpr[keep], overlap[keep]
    # The curve is defined on [0, max_fpr]. The threshold grid may not hit
    # either endpoint; add them by interpolation so the normalisation by
    # max_fpr covers the whole interval rather than only the sampled range.
    if fpr_keep[0] > 0.0:
        fpr_keep = np.concatenate([[0.0], fpr_keep])
        overlap_keep = np.concatenate([[overlap_keep[0]], overlap_keep])
    if fpr_keep[-1] < max_fpr:
        value = float(np.interp(max_fpr, fpr, overlap))
        fpr_keep = np.concatenate([fpr_keep, [max_fpr]])
        overlap_keep = np.concatenate([overlap_keep, [value]])
    return float(np.trapz(overlap_keep, fpr_keep) / max_fpr)


def local_average(tokens: torch.Tensor, side: int = 3) -> torch.Tensor:
    grid = int(round(tokens.shape[1] ** 0.5))
    if grid * grid != tokens.shape[1]:
        return F.normalize(tokens.float(), dim=-1)
    images = tokens.reshape(tokens.shape[0], grid, grid, tokens.shape[-1])
    pooled = F.avg_pool2d(images.permute(0, 3, 1, 2), kernel_size=side,
                          stride=1, padding=1)
    return F.normalize(pooled.permute(0, 2, 3, 1).reshape(tokens.shape), dim=-1)


def greedy_coreset(bank: torch.Tensor, count: int) -> torch.Tensor:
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


def patchcore_maps(support: torch.Tensor, flat: torch.Tensor, ratio: float,
                   chunk: int = 32) -> tuple[torch.Tensor, int]:
    support = local_average(support.float())
    bank = support.reshape(-1, support.shape[-1])
    count = max(1, int(round(ratio * bank.shape[0])))
    memory = greedy_coreset(bank, count)
    output = torch.empty((flat.shape[0], flat.shape[1]), device=flat.device,
                         dtype=torch.float16)
    for start in range(0, flat.shape[0], chunk):
        block = local_average(flat[start:start + chunk].float())
        distance = 1.0 - torch.einsum("bpd,cd->bpc", block, memory)
        output[start:start + chunk] = distance.min(dim=2).values.half()
        del distance, block
    return output, int(memory.shape[0])


def _upsample_tensor(maps: torch.Tensor, size: int = 448) -> torch.Tensor:
    grid = maps.reshape(-1, GRID[0], GRID[1]).unsqueeze(1).float()
    return F.interpolate(grid, size=(size, size), mode="bilinear",
                         align_corners=False).squeeze(1)


def _pixel_auroc_gpu(scores: torch.Tensor, masks: torch.Tensor) -> float:
    """Tie-aware pixel AUROC on the GPU (same value as sklearn's rank sum).

    ``scores``/``masks`` are flattened over all panels and pixels. Sorting on
    the GPU avoids a 120M-element CPU sort per branch.
    """
    labels = masks.reshape(-1) > 0
    scores = scores.reshape(-1)
    positive = scores[labels]
    negative = scores[~labels]
    if positive.numel() == 0 or negative.numel() == 0:
        return float("nan")
    positive, _ = torch.sort(positive)
    negative, _ = torch.sort(negative)
    less = torch.searchsorted(negative, positive, right=False,
                              out_int32=True).to(torch.float64)
    less_equal = torch.searchsorted(negative, positive, right=True,
                                    out_int32=True).to(torch.float64)
    # The half weight on ties is exactly the average-rank convention.
    statistic = (less + 0.5 * (less_equal - less)).sum()
    return float((statistic / (positive.numel() * negative.numel())).item())


def _metrics(maps: torch.Tensor, masks: np.ndarray, workers: int) -> tuple[float, float]:
    up = _upsample_tensor(maps)
    mask_tensor = torch.from_numpy(masks > 0).to(up.device)
    pixel_auroc = _pixel_auroc_gpu(up, mask_tensor)
    up_np = up.cpu().numpy()
    targets = [i for i in range(up_np.shape[0]) if masks[i].sum() > 0]
    if workers > 1 and len(targets) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            values = list(pool.map(lambda i: pro_auc(up_np[i], masks[i]), targets))
    else:
        values = [pro_auc(up_np[i], masks[i]) for i in targets]
    aupro = float(np.nanmean(values)) if values else float("nan")
    return pixel_auroc, aupro

def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4])
    parser.add_argument("--variants", nargs="+",
                        default=["support", "saf", "patchcore"])
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-encoder", action="store_true",
                        help="read cached test/support tokens only; no DINOv2 "
                             "model is loaded (requires archived support tokens)")
    parser.add_argument("--allow-missing-masks", action="store_true",
                        help="diagnostic only: treat defect panels without a "
                             "mask as all-normal instead of failing")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite an existing run: %s" % out)
    out.mkdir(parents=True)

    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = None if args.no_encoder else features.load_dino(device)
    transform = ep.image_transform()
    _, mask_transform = protocol.transforms(448)
    k = max(1, int(round(TOP * 1024)))
    categories = datasets.categories(args.dataset) if not args.categories else list(
        args.categories)
    records: list[dict] = []

    for category in categories:
        ctx = anchor.gate_context(args.dataset, category, device, model, transform,
                                  NEIGHBOURS, True)
        masks = _masks(ctx["paths"], ctx["labels"], mask_transform,
                       _mask_index(category), args.allow_missing_masks)
        support_cache: dict[str, torch.Tensor] = {}
        for shot in args.shots:
            for seed in args.seeds:
                indices = datasets.support_indices(ctx["case"], int(shot), int(seed))
                bank = ep.load_support(ctx["case"], indices, device, model, transform,
                                       support_cache, ctx["archive"])
                token_support = saf.token_distance(ctx["tokens"], bank.flat)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                mask, _ = saf.admission_mask(ctx["order"], panel_support, QUANTILE,
                                             MIN_KEEP)
                kept = gate.min_over_slots(ctx["neigh"], mask)
                maps = {
                    "support": token_support,
                    "saf": torch.minimum(token_support, kept),
                }
                if "patchcore" in args.variants:
                    maps["patchcore"], _ = patchcore_maps(
                        bank.flat.reshape(-1, ctx["tokens"].shape[1],
                                          ctx["tokens"].shape[-1]),
                        ctx["tokens"], args.ratio)
                for name in args.variants:
                    if name not in maps:
                        raise SystemExit("unknown pixel variant %r" % name)
                    pixel_auroc, aupro = _metrics(maps[name], masks, args.workers)
                    record = {"category": category, "shot": int(shot),
                              "seed": int(seed), "variant": name,
                              "pixel_auroc": pixel_auroc, "aupro": aupro,
                              "n_anomalous": int((masks.reshape(
                                  len(masks), -1).sum(1) > 0).sum())}
                    records.append(record)
                    print("%-12s %dshot %d %-9s: pixel=%.4f AUPRO=%.4f"
                          % (category, shot, seed, name, pixel_auroc, aupro),
                          flush=True)
                del token_support, kept
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del ctx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "pixel.json", records)
    summary = {}
    for shot in args.shots:
        for name in args.variants:
            local = [r for r in records if r["shot"] == int(shot)
                     and r["variant"] == name]
            if not local:
                continue
            summary.setdefault(str(shot), {})[name] = {
                "pixel_auroc": float(np.mean([r["pixel_auroc"] for r in local])),
                "aupro": float(np.nanmean([r["aupro"] for r in local])),
                "n_episodes": len(local),
            }
    # Paired SAF - support and SAF - patchcore at the class level.
    for shot in args.shots:
        local = [r for r in records if r["shot"] == int(shot)]
        if not local:
            continue
        for baseline in ("support", "patchcore"):
            pairs = {}
            for category in sorted({r["category"] for r in local}):
                rows = {(r["category"], r["seed"], r["variant"]): r for r in local}
                for seed in sorted({r["seed"] for r in local}):
                    saf_row = rows.get((category, seed, "saf"))
                    base_row = rows.get((category, seed, baseline))
                    if not saf_row or not base_row:
                        continue
                    pairs.setdefault(category, []).append(
                        (saf_row["pixel_auroc"] - base_row["pixel_auroc"],
                         saf_row["aupro"] - base_row["aupro"]))
            if not pairs:
                continue
            from ..evaluation.metrics import category_cluster_ci
            pa = {c: float(np.mean([v[0] for v in values]))
                  for c, values in pairs.items()}
            pr = {c: float(np.mean([v[1] for v in values]))
                  for c, values in pairs.items()}
            lo, hi = category_cluster_ci(pa)
            lo2, hi2 = category_cluster_ci(pr)
            summary[str(shot)]["saf_minus_" + baseline] = {
                "pixel_auroc": {"mean": float(np.mean(list(pa.values()))),
                                "ci": [lo, hi],
                                "wins": int(sum(1 for v in pa.values() if v > 0)),
                                "n": len(pa)},
                "aupro": {"mean": float(np.mean(list(pr.values()))),
                          "ci": [lo2, hi2],
                          "wins": int(sum(1 for v in pr.values() if v > 0)),
                          "n": len(pr)},
            }
    write_json(out / "pixel_summary.json", summary)
    print("wrote %s" % out)
    return 0
