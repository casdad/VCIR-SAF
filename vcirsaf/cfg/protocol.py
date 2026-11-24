"""Dataset, manifest, determinism and preprocessing contracts.

Only the pieces the paper's pipeline needs are kept here: image listing, RGB
reading, the frozen 448 preprocessing, the deterministic RNG seeding used for
every episode, and the JSON writers that bind a result to its inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

# CuBLAS reads this at CUDA initialisation, so it must be in the environment
# before the first CUDA call -- hence at import time, not inside seed_all().
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import settings  # noqa: E402

ROOT = settings.ROOT
DATA_ROOT = settings.DATA_ROOT
LOCO_ROOT = DATA_ROOT / "mvtec_loco_anomaly_detection"
REAL_IAD_ROOT = DATA_ROOT / "real_iad"
MVTEC_ROOT = DATA_ROOT / "mvtec_ad"
VISA_ROOT = DATA_ROOT / "visa"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sha256(path: str | Path) -> str:
    digest_ = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest_.update(block)
    return digest_.hexdigest()


def digest(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temp, path)


def seed_all(seed: int, *, strict: bool = True, device=None) -> dict:
    """Set every RNG and backend control for a reproducible episode."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(strict, warn_only=not strict)
    torch.set_num_threads(4)
    return determinism_metadata(seed, device=device)


def determinism_metadata(seed: int, device=None) -> dict:
    """Describe the runtime controls applied to a result."""
    import torch

    device_text = str(device) if device is not None else None
    cuda_name = None
    if device_text and device_text.startswith("cuda") and torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(torch.device(device_text))
    warn_only = getattr(
        torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False
    )()
    return {
        "seed": int(seed),
        "device": device_text,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": cuda_name,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_warn_only": bool(warn_only),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "torch_threads": int(torch.get_num_threads()),
    }


def list_images(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXT
    )


def read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"))


def read_gray(path: str | Path) -> np.ndarray:
    with Image.open(path) as handle:
        return np.asarray(handle.convert("L"))


def transforms(size: int = 448, aspect: str = "crop"):
    """Image/mask transforms.

    ``aspect="crop"`` (the frozen protocol) resizes the short edge to
    ``round(256*size/224)`` and centre-crops ``size``, matching the DINOv2
    evaluation recipe; ``aspect="squash"`` resizes to ``size x size``.
    """
    from torchvision import transforms as T
    from torchvision.transforms import InterpolationMode

    if aspect not in ("crop", "squash"):
        raise ValueError(f"unknown aspect mode: {aspect}")

    if aspect == "squash":
        image_tf = T.Compose([
            T.Resize((size, size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
        ])
        mask_tf = T.Compose([T.Resize((size, size), interpolation=InterpolationMode.NEAREST)])
    else:
        resize = round(256 * size / 224)
        image_tf = T.Compose([
            T.Resize(resize, interpolation=InterpolationMode.BILINEAR),
            T.CenterCrop(size),
            T.ToTensor(),
        ])
        mask_tf = T.Compose([
            T.Resize(resize, interpolation=InterpolationMode.NEAREST),
            T.CenterCrop(size),
        ])
    return image_tf, mask_tf


def loco_categories(root: str | Path = LOCO_ROOT) -> list[str]:
    """The five MVTec LOCO categories (logical + structural anomalies)."""
    root = Path(root)
    expected = [
        "breakfast_box",
        "juice_bottle",
        "pushpins",
        "screw_bag",
        "splicing_connectors",
    ]
    missing = [name for name in expected if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing MVTec LOCO categories under {root}: {missing}")
    return expected


def source_records(paths: list[Path]) -> dict[str, str]:
    """``{relative path: sha256}`` for a list of input files."""
    return {
        path.resolve().relative_to(ROOT.resolve()).as_posix(): sha256(path)
        for path in paths
    }
