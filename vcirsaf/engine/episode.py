"""Shared episode machinery: tokens, paths, support banks, panel identity.

Every driver in this package works on the same objects:

* a panel is one test image (for MANTA, one of the five views of a sample);
* a batch is all panels of one category for one episode (600 panels on
  Real-IAD-QS, the full test set elsewhere);
* a support bank is the k normal support images of that episode;
* a physical sample id is the acquisition-group key (Real-IAD S####); it is used
  to exclude a query's own other views from its candidate pool.

Token extraction is cached per (dataset, category) as a npz with tokens
[N, P, D] float16 and paths [N]. The cache directory comes from
VCIR_TOKENS_ROOT (default <runs>/tokens_<dataset>), so an archived cache can be
reused without copying it into the release package.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..cfg import protocol, settings
from ..data import datasets, features

#: Real-IAD filenames encode the physical sample (S####) and the camera (C#).
SAMPLE = re.compile(r"S\d+")
CAMERA = re.compile(r"_C(\d)_")
#: MANTA-Tiny sheets are five 256x256 views side by side.
MANTA_PANELS = 5
MANTA_PANEL_SIZE = 256


#: Token caches are keyed by the dataset slug; the archived caches of the
#: original project use anchored_<slug>_tokens on Real-IAD/VisA/MVTec/LOCO and
#: manta_adaptive_confirm/tokens for MANTA. VCIR_TOKENS_ROOT points at a
#: directory that already has that layout, so no cache is rebuilt by accident
#: and none is copied into the release tree.
TOKENS_LAYOUT = {
    "real_iad_qs": "anchored_realiad_tokens",
    "visa": "anchored_visa_tokens",
    "mvtec": "anchored_mvtec_tokens",
    "loco": "anchored_loco_tokens",
    "manta_tiny": "manta_adaptive_confirm/tokens",
}


def tokens_root(dataset: str) -> Path:
    """Token-cache directory for one dataset.

    Order: VCIR_TOKENS_ROOT/<archived layout> when set, otherwise a fresh
    <runs>/tokens_<dataset> directory that the drivers populate themselves.
    """
    slug = dataset.lower().replace("-", "_")
    override = os.environ.get("VCIR_TOKENS_ROOT")
    if override:
        root = Path(override)
        archived = TOKENS_LAYOUT.get(slug)
        if archived and (root / archived).is_dir():
            return root / archived
        return root / slug
    return settings.RUNS_ROOT / ("tokens_" + slug)


def default_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def image_transform(size: int = 448):
    transform, _ = protocol.transforms(size)
    return transform


def load_tokens(dataset: str, category: str, *,
                case: datasets.CasePools | None = None,
                device: torch.device | None = None, model=None,
                cache: bool = True, transform=None) -> tuple[torch.Tensor, list[str]]:
    """Tokens [N, P, D] (float16, on device) and their paths for one class.

    The cache is keyed by category only, so a cache built by any driver is
    reusable by every other driver.
    """
    device = device or default_device()
    target = tokens_root(dataset) / (category + ".npz")
    if target.is_file():
        payload = np.load(target, allow_pickle=False)
        tokens = torch.from_numpy(payload["tokens"].astype(np.float16)).to(device)
        if "paths" in payload.files:
            paths = [str(p) for p in payload["paths"]]
        elif case is not None:
            # LOCO drops structural anomalies; the cache mirrors that subset.
            _, kept, _ = kept_panels(case, dataset)
            paths = [str(p) for p in kept]
        else:
            raise KeyError("token cache has no 'paths' and no case was supplied: "
                           "%s" % target)
        if len(paths) != tokens.shape[0]:
            raise RuntimeError("%s: %d cached tokens but %d paths"
                               % (target, tokens.shape[0], len(paths)))
        return tokens, paths

    case = case or datasets.pools(dataset, category)
    paths = [str(p) for p in case.test_paths]
    transform = transform or image_transform()
    if model is None:
        model = features.load_dino(device)
    tokens = features.extract_tokens_from_paths(paths, model, device, transform)
    if cache:
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, tokens=tokens.numpy().astype(np.float16),
                            paths=np.asarray(paths))
    return tokens.to(device), paths


@dataclass
class SupportBank:
    """The k normal support images of one episode, flattened to [k*P, D]."""

    path: list[str]
    flat: torch.Tensor


SUPPORT_CACHE_DIR = "repair_support_tokens"


def _norm_key(path: str | Path) -> str:
    """Separator- and case-normalised key, the archive npz key format."""
    return str(path).replace("\\", "/").lower()


def _tail_key(path: str | Path, depth: int = 3) -> str:
    """The last depth components of a path, which survive a moved data root.

    The archived npz keys are absolute paths of the machine that produced them,
    so an exact lookup fails as soon as the dataset is relocated. The trailing
    view/sample/image components are stable across roots.
    """
    parts = _norm_key(path).split("/")
    return "/".join(parts[-depth:])

def support_token_cache(dataset: str, category: str) -> dict[str, np.ndarray]:
    """The archived per-image support-token cache for one class, if present.

    The archive stores one npz per class holding {absolute image path: [P, D]
    float16}. It is keyed by the path string, so the loader normalises
    separators and case before looking an image up. Reusing it means an
    equivalence check compares the method, not a re-extraction.
    """
    root = os.environ.get("VCIR_TOKENS_ROOT")
    if not root:
        return {}
    target = Path(root) / SUPPORT_CACHE_DIR / (category + ".npz")
    if not target.is_file():
        return {}
    archived = np.load(target, allow_pickle=False)
    return {key.replace("\\", "/").lower(): archived[key] for key in archived.files}


def load_support(case: datasets.CasePools, indices, device: torch.device, model,
                 transform, cache: dict[str, torch.Tensor],
                 archived: dict | None = None) -> SupportBank:
    """Token bank for the support indices.

    cache memoises per-image tokens inside one driver run; archived is the
    optional on-disk cache returned by support_token_cache().
    """
    paths = [str(case.train_normal[int(i)]) for i in indices]
    tails: dict[str, str] = {}
    if archived:
        # The archive is keyed by absolute paths of the machine that wrote it.
        # A relocated dataset therefore misses the exact key; the trailing
        # view/sample/image components identify the same file under any root.
        tails = {_tail_key(key): key for key in archived}
    for path in paths:
        if path in cache or not archived:
            continue
        key = _norm_key(path)
        source = key if key in archived else tails.get(_tail_key(key))
        if source is not None:
            cache[path] = torch.from_numpy(archived[source]).half().to(device)
    missing = [path for path in paths if path not in cache]
    if missing:
        fresh = features.extract_tokens_from_paths(missing, model, device, transform)
        for path, vector in zip(missing, fresh, strict=True):
            cache[path] = vector.half().to(device)
    stacked = torch.stack([cache[path] for path in paths])
    return SupportBank(paths, stacked.reshape(-1, stacked.shape[-1]))


def open_case(dataset: str, category: str) -> datasets.CasePools:
    """The paper's pools: Real-IAD-QS uses the physical-disjoint train split.

    Disjointness matters: a support image may not share a physical sample
    (S####) with any test panel, and the frozen protocol enforces it, so the
    drivers never open Real-IAD-QS under the legacy split.
    """
    protocol_version = (datasets.REAL_IAD_V2 if dataset == "Real-IAD-QS"
                        else "legacy")
    return datasets.pools(dataset, category, protocol_version=protocol_version)


def sample_ids(paths: list[str]) -> np.ndarray:
    """Physical sample id per panel (Real-IAD S####; #i when absent)."""
    return np.asarray([
        SAMPLE.search(path).group(0) if SAMPLE.search(path) else "#%d" % index
        for index, path in enumerate(paths)])


def camera_ids(paths: list[str]) -> np.ndarray:
    """Camera index per panel (Real-IAD _C#_; -1 when absent)."""
    return np.asarray([
        int(CAMERA.search(path).group(1)) if CAMERA.search(path) else -1
        for path in paths], dtype=np.int64)


def kept_panels(case: datasets.CasePools, dataset: str):
    """The evaluated panel subset: LOCO drops structural anomalies (subtype 2)."""
    if dataset == "LOCO":
        keep = [i for i, s in enumerate(case.subtype) if int(s) != 2]
    else:
        keep = list(range(len(case.test_paths)))
    paths = [str(case.test_paths[i]) for i in keep]
    labels = case.labels[np.asarray(keep, dtype=np.int64)]
    return keep, paths, labels


def episode_rows(dataset: str, case: datasets.CasePools, shots, seeds,
                 extra: dict | None = None) -> list[dict]:
    """The (shot, seed) grid of one category with its support indices."""
    rows = []
    for shot in shots:
        for seed in seeds:
            indices = datasets.support_indices(case, int(shot), int(seed))
            row = {
                "dataset": dataset,
                "category": case.category,
                "shot": int(shot),
                "seed": int(seed),
                "labels": [int(v) for v in case.labels],
                "subtype": [int(v) for v in case.subtype],
                "support_indices": [int(i) for i in indices],
            }
            row.update(extra or {})
            rows.append(row)
    return rows
