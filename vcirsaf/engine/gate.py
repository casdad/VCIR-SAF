"""Main driver: score every episode and write the frozen per-episode payload.

One pass per class computes the seed-independent neighbour distance tensor
D[i, p, s] = min_t <phi(x_i)[p], phi(n_s(i))[t]> for the n descriptor neighbours
of every panel. Every library-composition variant is then a min over a *subset
of slots* plus the same top-1% pooling, so all of them share one expensive step.

Variants (identical features, episodes, support sets and scorer):

  support        pure support bank                                   (baseline)
  batch          pure in-batch bank, all n candidates                (ablation)
  union_all      support U all n candidates                          (section 5.4)
  saf            support U admitted candidates, q=0.3, m=8           (METHOD)
  random_same    support U |keep| random candidates, --random-draws    (identity control)
  similarity     support U the |keep| descriptor-nearest              (view-only control)
  density        support U the |keep| least anomalous in batch        (support-free)
  permuted       support U candidates passing a permuted anchor        (anchor control)

Per-query diagnostics (admission size, purity, defect leakage, new-view share,
score shift) are written for support/union/random/saf, which is what the
composition table of the paper reports.

Protocol is frozen: q=0.3, m=8, n=40, DINOv2 ViT-S/14 @448, top-1%. Test labels
are used ONLY for AUROC and for post-hoc diagnostics; never for selection.

Output layout (under --out):
    per_episode/<category>_<shot>_<seed>.json   one record per episode
    per_query/<category>_<shot>_<seed>.npz      per-query scores and diagnostics
    summary.json                                means, paired deltas, CIs
    logs/run.log                                the console log
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from ..cfg import constants, protocol, settings
from ..data import datasets, features
from ..evaluation.metrics import binary_auroc, category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import episode as ep

TOP = float(constants.get("top_fraction").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)


def top_mean(values: torch.Tensor, count: int) -> torch.Tensor:
    return torch.topk(values, count, dim=1).values.mean(1)


@torch.inference_mode()
def neighbour_tensor(flat: torch.Tensor, order: torch.Tensor,
                     chunk: int = 32) -> torch.Tensor:
    """[N, P, n] min token distance of each query to each neighbour panel."""
    n, patches, _ = flat.shape
    width = order.shape[1]
    out = torch.empty((n, patches, width), device=flat.device, dtype=torch.float16)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        query = flat[start:stop]
        for slot in range(width):
            bank = flat[order[start:stop, slot]]
            distance = 1.0 - torch.bmm(query, bank.transpose(1, 2))
            out[start:stop, :, slot] = distance.min(dim=2).values
            del distance, bank
        del query
        if flat.is_cuda:
            torch.cuda.empty_cache()
    return out


def min_over_slots(neigh: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    """Mask [N, n] bool -> [N, P] min over the selected slots."""
    tensor = torch.from_numpy(mask).to(neigh.device)
    return neigh.masked_fill(~tensor[:, None, :], 2.0).min(dim=2).values


def diagnostics(order_np: np.ndarray, mask: np.ndarray, labels: np.ndarray,
                camera: np.ndarray, support_views: set[int]) -> dict:
    """Per-query admission size, purity, defect leakage, new-view share."""
    keep_n = mask.sum(1)
    purity, leak, newview = [], [], []
    for i in range(mask.shape[0]):
        admitted = order_np[i][mask[i]]
        purity.append(np.mean(labels[admitted] == 0) if admitted.size else np.nan)
        leak.append(int(labels[admitted].sum()))
        newview.append(np.mean([camera[j] not in support_views for j in admitted])
                       if admitted.size else np.nan)
    return {"keep_n": keep_n.astype(np.int16),
            "purity": np.asarray(purity, np.float32),
            "leak": np.asarray(leak, np.int16),
            "newview": np.asarray(newview, np.float32)}



def random_admission_mask(order_np: np.ndarray, keep_size: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
    """One size-matched random admission mask over *valid* candidate slots.

    A row of ``order_np`` may contain -1 for a slot that had no admissible
    panel (small batch or a large physical-sample group). Those slots must never
    be sampled: they do not index a real panel in the neighbour tensor.
    """
    draw = np.zeros(order_np.shape, dtype=bool)
    for i, row in enumerate(order_np):
        valid = np.flatnonzero(row >= 0)
        take = min(int(keep_size[i]), int(valid.size))
        if take:
            draw[i, rng.choice(valid, size=take, replace=False)] = True
    return draw

def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS",
                        choices=["Real-IAD-QS", "MVTec", "VisA", "LOCO"])
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--quantile", type=float, default=QUANTILE)
    parser.add_argument("--min-keep", type=int, default=MIN_KEEP)
    parser.add_argument("--neighbours", type=int, default=NEIGHBOURS)
    parser.add_argument("--exclude-siblings", action="store_true", default=True)
    parser.add_argument("--no-exclude-siblings", dest="exclude_siblings",
                        action="store_false",
                        help="only exclude the query itself (audit protocol)")
    parser.add_argument("--random-draws", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    out = Path(args.out)
    if (out / "summary.json").exists():
        raise FileExistsError(f"refusing to overwrite an existing run: {out}")
    for sub in ("per_episode", "per_query", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    log = (out / "logs" / "run.log").open("a", encoding="utf-8")

    def say(message: str) -> None:
        line = "[" + time.strftime("%H:%M:%S") + "] " + message
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    device = torch.device(args.device)
    protocol.seed_all(0, device=device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    categories = datasets.categories(args.dataset)
    if args.categories:
        categories = [c for c in categories if c in args.categories]
    k = max(1, int(round(TOP * 1024)))
    say("device=%s dataset=%s categories=%d seeds=%d"
        % (device, args.dataset, len(categories), len(args.seeds)))

    records = []
    for category in categories:
        case = ep.open_case(args.dataset, category)
        _, paths, labels = ep.kept_panels(case, args.dataset)
        tokens, cached_paths = ep.load_tokens(args.dataset, category, case=case,
                                              device=device, model=model,
                                              transform=transform)
        if len(cached_paths) != len(paths):
            raise RuntimeError("%s: token cache %d panels != protocol %d panels"
                               % (category, len(cached_paths), len(paths)))
        sample = ep.sample_ids(cached_paths)
        camera = ep.camera_ids(cached_paths)
        order = saf.descriptor_neighbours(tokens, args.neighbours, sample,
                                          args.exclude_siblings)
        started = time.time()
        neigh = neighbour_tensor(tokens, order)
        say("%s: neighbour tensor %s in %.1fs"
            % (category, tuple(neigh.shape), time.time() - started))
        order_np = order.cpu().numpy()
        slot_of = [{int(j): s for s, j in enumerate(order_np[i])}
                   for i in range(order_np.shape[0])]
        neigh_min = neigh.min(dim=2).values
        density_panel = top_mean(neigh_min, k).float().cpu().numpy()

        support_cache: dict[str, torch.Tensor] = {}
        archived_support = ep.support_token_cache(args.dataset, category)
        if archived_support:
            say("%s: %d archived support tokens available"
                % (category, len(archived_support)))
        rows = [r for r in ep.episode_rows(args.dataset, case, args.shots, args.seeds)
                if int(r["shot"]) in args.shots and int(r["seed"]) in args.seeds]
        for row in rows:
            shot, seed = int(row["shot"]), int(row["seed"])
            bank = ep.load_support(case, row["support_indices"], device, model,
                                   transform, support_cache, archived_support)
            support_views = {int(ep.CAMERA.search(p).group(1))
                             for p in bank.path if ep.CAMERA.search(p)}
            token_support = saf.token_distance(tokens, bank.flat)
            panel_support = top_mean(token_support, k).float().cpu().numpy()
            tau = float(np.quantile(panel_support, args.quantile))

            mask_main, keep_main = saf.admission_mask(
                order, panel_support, args.quantile, args.min_keep)
            keep_size = np.asarray([len(x) for x in keep_main])
            passed = np.asarray([
                len([j for j in row_j if j >= 0 and panel_support[j] <= tau])
                for row_j in order_np], dtype=np.int64)

            masks: dict[str, np.ndarray] = {"saf": mask_main,
                                            "union_all": np.ones_like(mask_main)}
            masks["similarity"] = (np.arange(args.neighbours)[None, :]
                                   < keep_size[:, None])
            keep_density, _ = saf.admission_mask(order, density_panel,
                                                 args.quantile, args.min_keep)
            masks["density"] = keep_density
            rng = np.random.default_rng(
                zlib.crc32(("%s|%d|%d" % (category, shot, seed)).encode()) % (2 ** 32))
            random_masks = [random_admission_mask(order_np, keep_size, rng)
                            for _ in range(args.random_draws)]
            perm_masks = []
            for _ in range(args.random_draws):
                permuted_scores = panel_support[rng.permutation(len(panel_support))]
                perm_masks.append(saf.admission_mask(
                    order, permuted_scores, args.quantile, args.min_keep)[0])

            def score_with(mask: np.ndarray) -> np.ndarray:
                kept = min_over_slots(neigh, mask)
                return top_mean(torch.minimum(token_support, kept), k).float().cpu().numpy()

            score_support = top_mean(token_support, k).float().cpu().numpy()
            score_batch = density_panel
            scores = {name: score_with(mask) for name, mask in masks.items()}
            s_random = np.stack([score_with(m) for m in random_masks])
            s_perm = np.stack([score_with(m) for m in perm_masks])

            diagnosis = {name: diagnostics(order_np, mask, labels, camera, support_views)
                         for name, mask in masks.items()}
            diagnosis["random_same"] = diagnostics(order_np, random_masks[0], labels,
                                                   camera, support_views)
            diagnosis["permuted"] = diagnostics(order_np, perm_masks[0], labels,
                                                camera, support_views)

            entry = {
                "dataset": args.dataset, "category": category, "shot": shot,
                "seed": seed, "n": int(tokens.shape[0]),
                "n_defect": int(labels.sum()), "n_normal": int((labels == 0).sum()),
                "support_indices": [int(i) for i in row["support_indices"]],
                # random_same is reported as the mean over --random-draws draws of
                # the admission mask, exactly as the archived protocol did; the
                # per-draw spread is kept alongside so the noise is visible.
                "random_draws": int(args.random_draws),
                "quantile": float(args.quantile), "min_keep": int(args.min_keep),
                "neighbours": int(args.neighbours),
                "exclude_siblings": bool(args.exclude_siblings),
                "support": float(binary_auroc(labels, score_support)),
                "knn": float(binary_auroc(labels, score_batch)),
                "union_all": float(binary_auroc(labels, scores["union_all"])),
                "saf": float(binary_auroc(labels, scores["saf"])),
                "similarity": float(binary_auroc(labels, scores["similarity"])),
                "density": float(binary_auroc(labels, scores["density"])),
                "random_same": float(np.mean([binary_auroc(labels, s) for s in s_random])),
                "random_same_std": float(np.std([binary_auroc(labels, s) for s in s_random])),
                "permuted": float(np.mean([binary_auroc(labels, s) for s in s_perm])),
                "permuted_std": float(np.std([binary_auroc(labels, s) for s in s_perm])),
                "keep_mean": float(keep_size.mean()),
                "keep_median": float(np.median(keep_size)),
                "fallback_rate": float((passed < args.min_keep).mean()),
                "purity_union": float(np.nanmean(diagnosis["union_all"]["purity"])),
                "purity_saf_normal": float(np.nanmean(
                    diagnosis["saf"]["purity"][labels == 0])),
                "purity_saf_defect": float(np.nanmean(
                    diagnosis["saf"]["purity"][labels == 1])),
                "newview_union": float(np.nanmean(diagnosis["union_all"]["newview"])),
                "newview_saf": float(np.nanmean(diagnosis["saf"]["newview"])),
                "newview_query_hit": float(np.mean(diagnosis["saf"]["newview"] > 0)),
                "leak_mean": float(diagnosis["saf"]["leak"].mean()),
                "delta_support_mean": float((scores["saf"] - score_support).mean()),
                "delta_support_normal": float(
                    (scores["saf"] - score_support)[labels == 0].mean()),
                "delta_support_defect": float(
                    (scores["saf"] - score_support)[labels == 1].mean()),
                "auroc_a": float(binary_auroc(labels, panel_support)),
            }
            for name, diag in diagnosis.items():
                entry["purity_" + name] = float(np.nanmean(diag["purity"]))
                entry["newview_" + name] = float(np.nanmean(diag["newview"]))
                entry["keep_" + name] = float(diag["keep_n"].mean())

            (out / "per_episode" / ("%s_%d_%d.json" % (category, shot, seed))
             ).write_text(json.dumps(entry, indent=1), encoding="utf-8")
            np.savez_compressed(
                out / "per_query" / ("%s_%d_%d.npz" % (category, shot, seed)),
                labels=labels, camera=camera, support_views=np.array(sorted(support_views)),
                score_support=score_support, score_saf=scores["saf"],
                score_union=scores["union_all"], score_random=s_random[0],
                score_density=scores["density"], score_similarity=scores["similarity"],
                panel_support=panel_support, keep_n=diagnosis["saf"]["keep_n"],
                purity=diagnosis["saf"]["purity"], leak=diagnosis["saf"]["leak"],
                newview=diagnosis["saf"]["newview"], mask_saf=np.packbits(mask_main, axis=1),
                mask_union=np.packbits(masks["union_all"], axis=1),
                order=order_np.astype(np.int32))
            records.append(entry)
            say("%s %dshot %d: support=%.4f knn=%.4f union=%.4f saf=%.4f "
                "rand=%.4f sim=%.4f dens=%.4f keep=%.1f fb=%.2f"
                % (category, shot, seed, entry["support"], entry["knn"],
                   entry["union_all"], entry["saf"], entry["random_same"],
                   entry["similarity"], entry["density"], entry["keep_mean"],
                   entry["fallback_rate"]))
            del token_support
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del tokens, neigh, order, neigh_min
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = summarise(records)
    write_json(out / "summary.json", {"config": vars(args),
                                      "episodes": len(records),
                                      "shots": summary})
    log.close()
    print("wrote %s (%d episodes)" % (out, len(records)))
    return 0




VARIANTS = ("support", "knn", "union_all", "saf", "random_same", "similarity",
            "density", "permuted")


def summarise(records: list[dict]) -> dict:
    """Per-shot means plus the paired deltas the paper reports."""
    out = {}
    for shot in sorted({r["shot"] for r in records}):
        local = [r for r in records if r["shot"] == shot]
        categories = sorted({r["category"] for r in local})
        means = {}
        per_category = {}
        for variant in VARIANTS:
            per_category[variant] = {
                c: float(np.mean([r[variant] for r in local if r["category"] == c]))
                for c in categories}
            means[variant] = float(np.mean(list(per_category[variant].values())))
        block = {"variants": means, "n_episodes": len(local),
                 "n_categories": len(categories), "paired_vs_support": {}}
        for variant in VARIANTS:
            if variant == "support":
                continue
            deltas = {c: per_category[variant][c] - per_category["support"][c]
                      for c in categories}
            lo, hi = category_cluster_ci(deltas)
            block["paired_vs_support"][variant] = {
                "mean": float(np.mean(list(deltas.values()))),
                "ci": [lo, hi],
                "class_wins": int(sum(1 for v in deltas.values() if v > 0)),
                "n_classes": len(deltas),
                "per_class": deltas,
            }
        block["diagnostics"] = {
            key: float(np.mean([r[key] for r in local]))
            for key in ("keep_mean", "fallback_rate", "purity_saf_normal",
                        "purity_saf_defect", "purity_union", "newview_saf",
                        "newview_union", "leak_mean", "delta_support_mean",
                        "delta_support_normal", "delta_support_defect")}
        out[str(shot)] = block
    return out


if __name__ == "__main__":
    raise SystemExit(run())
