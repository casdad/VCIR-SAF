"""MANTA-Tiny driver: five views per physical sample on one 1280x256 sheet.

The released MANTA-Tiny archive has two domains (``groceries`` and
``medicine``) and twelve leaf product classes.  A leaf directory is one class;
every image is a sheet of five 256x256 camera views of the same physical sample.

Protocol used for the paper:

* a panel is one view, so a class has ``5 * n_samples`` test panels;
* support consists of ``shot`` individual views (4 or 8), sampled with the
  archived RNG recipe, not ``shot`` whole sheets;
* the candidate pool excludes every view of the query's own physical sample;
* image scores are the mean over the five views of a sample, and AUROC is
  computed at the physical-sample level (not the panel level).

Output: ``<out>/rows.json`` and ``<out>/summary.json``.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from ..cfg import constants, protocol, settings
from ..data import features
from ..evaluation.metrics import binary_auroc, category_cluster_ci
from ..models import saf
from ..utils.io import write_json
from . import episode as ep
from . import gate

PANELS = 5
PANEL_SIZE = 256
TOP = float(constants.get("top_fraction").value)
QUANTILE = float(constants.get("saf_quantile").value)
MIN_KEEP = int(constants.get("saf_min_keep").value)
NEIGHBOURS = int(constants.get("saf_neighbours").value)


def categories(root: Path) -> list[str]:
    """Leaf product classes under ``<root>/<domain>/<class>``."""
    found = []
    for domain in sorted(p for p in root.iterdir() if p.is_dir()):
        for candidate in sorted(p for p in domain.iterdir() if p.is_dir()):
            if (candidate / "train" / "good").is_dir():
                found.append(candidate.name)
    return sorted(found)


def category_dir(root: Path, category: str) -> Path:
    for domain in sorted(p for p in root.iterdir() if p.is_dir()):
        candidate = domain / category
        if (candidate / "train" / "good").is_dir():
            return candidate
    raise FileNotFoundError("MANTA class not found under %s: %s" % (root, category))


def panel_transform(size: int = 448):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])


def panels_of(path: Path, transform) -> list[np.ndarray]:
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        if image.size != (PANEL_SIZE * PANELS, PANEL_SIZE):
            raise ValueError("unexpected MANTA image size: %s %s" % (path, image.size))
        output = []
        for index in range(PANELS):
            panel = image.crop((index * PANEL_SIZE, 0,
                                (index + 1) * PANEL_SIZE, PANEL_SIZE))
            tensor = transform(panel)
            output.append((tensor.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    return output


def load_category(root: Path, category: str, device: torch.device, model,
                  cache_dir: Path) -> dict:
    """Load or extract five-view token tensors for one leaf class."""
    leaf = category_dir(root, category)
    train = sorted((leaf / "train" / "good").glob("*.png"))
    test_good = sorted((leaf / "test" / "good").glob("*.png"))
    defect_dirs = sorted(d for d in (leaf / "test").iterdir()
                         if d.is_dir() and d.name != "good")
    test_bad = sorted(p for d in defect_dirs for p in d.glob("*.png"))
    if not (train and test_good and test_bad):
        raise RuntimeError("incomplete MANTA category: %s" % category)

    target = cache_dir / (category + ".npz")
    if target.is_file():
        payload = np.load(target, allow_pickle=False)
        return {"train": torch.from_numpy(payload["train"].astype(np.float16)),
                "test": torch.from_numpy(payload["test"].astype(np.float16)),
                "test_labels": payload["test_labels"].astype(np.int64),
                "test_paths": [str(p) for p in payload["test_paths"]],
                "train_paths": ([str(p) for p in payload["train_paths"]]
                                if "train_paths" in payload.files else [])}

    transform = panel_transform()
    all_paths = train + test_good + test_bad
    labels = np.asarray([0] * len(test_good) + [1] * len(test_bad), dtype=np.int64)
    chunks = []
    for start in range(0, len(all_paths), 8):
        chunk = all_paths[start:start + 8]
        images = [panel for path in chunk for panel in panels_of(path, transform)]
        tokens = features.extract_tokens(model, images, device)
        chunks.append(tokens.reshape(len(chunk), PANELS, tokens.shape[1],
                                     tokens.shape[2]).half().cpu())
        print("[%s] tokens %d/%d" % (category, start + len(chunk), len(all_paths)),
              flush=True)
    tokens = torch.cat(chunks, dim=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target, train=tokens[:len(train)].numpy().astype(np.float16),
        test=tokens[len(train):].numpy().astype(np.float16), test_labels=labels,
        test_paths=np.asarray([str(p) for p in test_good + test_bad]),
        train_paths=np.asarray([str(p) for p in train]))
    return {"train": tokens[:len(train)], "test": tokens[len(train):],
            "test_labels": labels,
            "test_paths": [str(p) for p in test_good + test_bad],
            "train_paths": [str(p) for p in train]}


def _sample_means(panel_scores: np.ndarray, n_samples: int) -> np.ndarray:
    return np.asarray(panel_scores, dtype=np.float64).reshape(n_samples, PANELS).mean(1)


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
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
    k = max(1, int(round(TOP * 1024)))
    root = settings.DATA_ROOT / "manta_tiny" / "extracted"
    cache = ep.tokens_root("MANTA-Tiny")
    available = categories(root)
    selected = available if not args.categories else [
        c for c in available if c in args.categories]
    if not selected:
        raise SystemExit("no MANTA class selected")

    rows = []
    for category in selected:
        data = load_category(root, category, device, model, cache)
        train = data["train"].to(device)
        test = data["test"].to(device)
        n_test = int(test.shape[0])
        dim = int(test.shape[-1])
        flat_test = test.reshape(n_test * PANELS, test.shape[2], dim)
        labels = data["test_labels"].astype(np.int64)
        sample = np.repeat(np.arange(n_test), PANELS)
        order = saf.descriptor_neighbours(flat_test, NEIGHBOURS,
                                          sample.astype(str), True)
        neigh = gate.neighbour_tensor(flat_test, order)
        pool_panel = gate.top_mean(neigh.min(dim=2).values, k).float().cpu().numpy()
        n_train = int(train.shape[0])

        for shot in args.shots:
            for seed in args.seeds:
                rng = np.random.default_rng(
                    int(seed) + zlib.crc32(("manta:%s" % category).encode()) % 1_000_000)
                support_samples = np.sort(rng.choice(n_train, int(shot), replace=False))
                support_views = rng.integers(0, PANELS, size=int(shot))
                support = train[torch.as_tensor(support_samples, device=device),
                                torch.as_tensor(support_views, device=device)
                                ].reshape(-1, dim)
                token_support = saf.token_distance(flat_test, support)
                panel_support = gate.top_mean(token_support, k).float().cpu().numpy()
                mask = saf.admission_mask(order, panel_support, QUANTILE, MIN_KEEP)[0]
                kept = gate.min_over_slots(neigh, mask)
                score_saf = gate.top_mean(
                    torch.minimum(token_support, kept), k).float().cpu().numpy()

                support_sample = _sample_means(panel_support, n_test)
                saf_sample = _sample_means(score_saf, n_test)
                pool_sample = _sample_means(pool_panel, n_test)
                row = {
                    "category": category, "shot": int(shot), "seed": int(seed),
                    "n_samples": int(n_test), "n_panels": int(labels.size * PANELS),
                    "support_indices": [int(v) for v in support_samples],
                    "support_views": [int(v) for v in support_views],
                    "support": float(binary_auroc(labels, support_sample)),
                    "pool": float(binary_auroc(labels, pool_sample)),
                    "saf": float(binary_auroc(labels, saf_sample)),
                    "delta": float(binary_auroc(labels, saf_sample)
                                   - binary_auroc(labels, support_sample)),
                }
                rows.append(row)
                print("%-18s %dshot %d: support=%.4f pool=%.4f saf=%.4f"
                      % (category, shot, seed, row["support"], row["pool"],
                         row["saf"]), flush=True)
        del flat_test, neigh, order, test, train
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_json(out / "rows.json", rows)
    summary = {}
    for shot in args.shots:
        local = [r for r in rows if r["shot"] == int(shot)]
        if not local:
            continue
        per_class = {c: [r["delta"] for r in local if r["category"] == c]
                     for c in sorted({r["category"] for r in local})}
        delta = {c: float(np.mean(v)) for c, v in per_class.items()}
        lo, hi = category_cluster_ci(delta)
        summary[str(shot)] = {
            "support": float(np.mean([r["support"] for r in local])),
            "pool": float(np.mean([r["pool"] for r in local])),
            "saf": float(np.mean([r["saf"] for r in local])),
            "delta": float(np.mean(list(delta.values()))),
            "ci": [lo, hi],
            "wins": int(sum(1 for v in delta.values() if v > 0)),
            "n": len(delta),
            "n_episodes": len(local),
        }
    write_json(out / "summary.json", summary)
    print("wrote %s" % out)
    return 0
