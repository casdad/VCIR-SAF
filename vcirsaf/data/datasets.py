"""Dataset adapters for the five benchmarks used in the paper.

Real-IAD-QS is the main benchmark: 18 classes, a 600-image balanced test batch
(300 normal + 300 missing-part defects), with support drawn from the train
split under physical-sample disjointness (protocol v2-physical-disjoint). The
single-view benchmarks (MVTec AD, MVTec LOCO, VisA) are cross-dataset
references; MANTA-Tiny has its own runner (vcirsaf.engine.manta).

Every adapter is deterministic: the test batch and the support indices depend
only on (dataset, category, shot, seed), so an episode can be rebuilt from the
raw dataset alone.
"""
from __future__ import annotations

import csv
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cfg import protocol as contract
from . import io_common as common

REAL_IAD_CATEGORIES = (
    "audiojack", "eraser", "fire_hood", "mint", "mounts", "pcb", "plastic_nut",
    "regulator", "tape", "toothbrush", "toy", "toy_brick", "u_block", "usb",
    "vcpill", "wooden_beads", "woodstick", "zipper",
)
REAL_IAD_V2 = "v2-physical-disjoint"


@dataclass(frozen=True)
class CasePools:
    dataset: str
    category: str
    train_normal: list[Path]
    test_normal: list[Path]
    test_defect: list[Path]
    subtype: np.ndarray
    protocol_version: str = "legacy"

    @property
    def test_paths(self) -> list[Path]:
        return self.test_normal + self.test_defect

    @property
    def labels(self) -> np.ndarray:
        return (self.subtype != 0).astype(np.int64)


def physical_sample_id(path: str | Path) -> str:
    """Extract a Real-IAD physical sample directory such as S0001."""
    parts = str(path).replace("\\", "/").split("/")
    matches = [part.upper() for part in parts
               if re.fullmatch(r"S\d+", part, flags=re.IGNORECASE)]
    if len(matches) != 1:
        raise ValueError(f"cannot identify one physical sample ID in {path!s}")
    return matches[0]


def physical_sample_ids(paths: list[Path]) -> list[str]:
    return [physical_sample_id(path) for path in paths]


def categories(dataset: str) -> list[str]:
    if dataset == "Real-IAD-QS":
        return list(REAL_IAD_CATEGORIES)
    if dataset == "LOCO":
        return contract.loco_categories()
    if dataset == "MVTec":
        return sorted(
            path.name for path in common.MVTEC_ROOT.iterdir()
            if path.is_dir() and (path / "train" / "good").is_dir()
        )
    if dataset == "VisA":
        return sorted(
            path.name for path in common.VISA_ROOT.iterdir()
            if path.is_dir() and (path / "Data" / "Images").is_dir()
        )
    raise ValueError(f"Unknown dataset: {dataset}")


def _real_iad_pools(category: str, protocol_version: str) -> CasePools:
    """Real-IAD missing-part (QS) subset, balanced 300/300 test batch."""
    root = contract.REAL_IAD_ROOT
    payload = json.loads(
        (root / "jsons" / "realiad_jsons" / f"{category}.json")
        .read_text(encoding="utf-8"))
    image_root = root / "extracted" / "Real-IAD" / category

    def resolve(rel: str) -> Path:
        path = image_root / rel
        if path.exists():
            return path
        alt = path.with_suffix(".png" if path.suffix.lower() == ".jpg" else ".jpg")
        return alt if alt.exists() else path

    train = [resolve(item["image_path"]) for item in payload["train"]
             if item["anomaly_class"] == "OK"]
    normal = [resolve(item["image_path"]) for item in payload["test"]
              if item["anomaly_class"] == "OK"]
    defects = [resolve(item["image_path"]) for item in payload["test"]
               if item["anomaly_class"] == "QS"]
    # Tractable balanced test batch (MuSc is quadratic in the batch size); the
    # seed is fixed so the test list is identical across support seeds.
    rng = np.random.default_rng(20261106 + zlib.crc32(f"realiad:{category}".encode()))
    normal = sorted(rng.choice(normal, size=min(300, len(normal)), replace=False).tolist())
    defects = sorted(rng.choice(defects, size=min(300, len(defects)),
                                replace=False).tolist())
    if protocol_version == REAL_IAD_V2:
        test_ids = {physical_sample_id(path) for path in normal + defects}
        train = [path for path in train if physical_sample_id(path) not in test_ids]
    elif protocol_version != "legacy":
        raise ValueError(f"unknown dataset protocol {protocol_version!r}")
    subtype = np.asarray([0] * len(normal) + [1] * len(defects), dtype=np.int64)
    return CasePools("Real-IAD-QS", category, sorted(train), sorted(normal),
                     sorted(defects), subtype, protocol_version)


def pools(dataset: str, category: str, *, protocol_version: str = "legacy") -> CasePools:
    """Support/test pools for one (dataset, category), deterministically."""
    if dataset == "Real-IAD-QS":
        case = _real_iad_pools(category, protocol_version)
        if protocol_version == REAL_IAD_V2:
            if len(case.train_normal) < 8:
                raise RuntimeError(f"{category}: physical-disjoint train pool has "
                                   f"only {len(case.train_normal)} images")
            if ({physical_sample_id(p) for p in case.train_normal}
                    & {physical_sample_id(p) for p in case.test_paths}):
                raise RuntimeError(f"{category}: physical sample overlap remains")
        return case

    if dataset == "LOCO":
        root = contract.LOCO_ROOT / category
        train = contract.list_images(root / "train" / "good")
        normal = contract.list_images(root / "test" / "good")
        logical = contract.list_images(root / "test" / "logical_anomalies")
        structural = contract.list_images(root / "test" / "structural_anomalies")
        defects = logical + structural
        subtype = np.asarray([0] * len(normal) + [1] * len(logical)
                             + [2] * len(structural), dtype=np.int64)
    elif dataset == "MVTec":
        root = common.MVTEC_ROOT / category
        train = contract.list_images(root / "train" / "good")
        normal = contract.list_images(root / "test" / "good")
        defects = [path for path in contract.list_images(root / "test")
                   if path.parent.name != "good"]
        subtype = np.asarray([0] * len(normal) + [1] * len(defects), dtype=np.int64)
    elif dataset == "VisA":
        root = common.VISA_ROOT
        rows = list(csv.DictReader(
            (root / "split_csv" / "2cls_fewshot.csv").open(encoding="utf-8")))
        rows = [row for row in rows if row["object"] == category]
        train = [root / row["image"] for row in rows
                 if row["split"] == "train" and row["label"] == "normal"]
        normal = [root / row["image"] for row in rows
                  if row["split"] == "test" and row["label"] == "normal"]
        defects = [root / row["image"] for row in rows
                   if row["split"] == "test" and row["label"] == "anomaly"]
        subtype = np.asarray([0] * len(normal) + [1] * len(defects), dtype=np.int64)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    if min(len(train), len(normal), len(defects)) == 0:
        raise RuntimeError(f"Incomplete case: {dataset}/{category}")
    return CasePools(dataset, category, sorted(train), sorted(normal),
                     sorted(defects), subtype, protocol_version)


def _category_offset(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) % 1_000_000


def support_indices(case: CasePools, shot: int, seed: int) -> np.ndarray:
    """The support indices for one episode: a seeded draw over the train pool.

    Real-IAD-QS and LOCO draw with numpy's PCG64 seeded by
    seed + crc32("dataset:category"); the two single-view benchmarks reproduce
    the historical sha256 ordering used by the original MVTec/VisA splits.
    """
    if case.dataset in ("MVTec", "VisA"):
        builder = (common.build_shot_episode if case.dataset == "MVTec"
                   else common.build_visa_episode)
        episode = builder(case.category, shot=shot, seed=seed, with_defects=0)
        lookup = {path.resolve(): index for index, path in enumerate(case.train_normal)}
        indices = [lookup[path.resolve()] for path in episode.support_normal]
        return np.asarray(sorted(indices), dtype=np.int64)
    # The salt string, the modulus and the numpy call order are part of the
    # protocol: every reported support index reproduces from them exactly.
    salt = (f"realiad:{case.category}" if case.dataset == "Real-IAD-QS"
            else case.category)
    rng = np.random.default_rng(seed + _category_offset(salt))
    return np.sort(rng.choice(len(case.train_normal), shot, replace=False))
