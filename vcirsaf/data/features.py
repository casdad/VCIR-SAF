"""Frozen feature extractor: DINOv2 ViT-S/14 (patch 14, 1024 tokens at 448).

The backbone is frozen everywhere in the paper: no fine-tuning, no linear probe,
no adapter. Tokens are L2-normalised per token, which is what makes the
"1 - cosine similarity" distance in vcirsaf.models.saf a plain inner product.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..cfg import settings

DINO_REPO = settings.DINO_REPO
DINO_WEIGHTS = settings.DINO_WEIGHTS
DINO_L_WEIGHTS = settings.DINO_L_WEIGHTS
#: dinov2_vits14 is the paper's setting; dinov2_vitl14 exists only for the
#: backbone-sensitivity check (ViT-L is 1024-d, same patch size).
DINO_VARIANT = os.environ.get("VCIR_DINO_VARIANT", "dinov2_vits14")
DINO_VARIANT_WEIGHTS = {
    "dinov2_vits14": DINO_WEIGHTS,
    "dinov2_vitl14": DINO_L_WEIGHTS,
}


def load_dino(device: torch.device, variant: str | None = None):
    """Load a frozen DINOv2 backbone (ViT-S/14 by default, the paper's setting)."""
    variant = variant or DINO_VARIANT
    if variant not in DINO_VARIANT_WEIGHTS:
        raise ValueError(f"unknown DINOv2 variant: {variant}")
    weights = DINO_VARIANT_WEIGHTS[variant]
    if not DINO_REPO.is_dir() or not Path(weights).is_file():
        raise FileNotFoundError(
            f"Missing DINOv2 hub source/weights: {DINO_REPO}, {weights}. "
            "Set VCIR_DINO_REPO and VCIR_DINO_WEIGHTS (README, data preparation).")
    model = (
        torch.hub.load(str(DINO_REPO), variant, source="local", pretrained=False)
        .to(device)
        .eval()
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _image_tensor(images: list[np.ndarray], device: torch.device) -> torch.Tensor:
    """uint8 [H, W, 3] images -> ImageNet-normalised [B, 3, H, W]."""
    array = np.stack(images).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().to(device)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device)[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), device=device)[None, :, None, None]
    return (tensor - mean) / std


@torch.inference_mode()
def extract_tokens(model, images: list[np.ndarray], device: torch.device,
                   batch: int = 16) -> torch.Tensor:
    """L2-normalised DINOv2 patch tokens [N, P, D] on CPU."""
    output = []
    for start in range(0, len(images), batch):
        tokens = model.get_intermediate_layers(
            _image_tensor(images[start:start + batch], device))[0]
        output.append(F.normalize(tokens.float(), dim=-1).cpu())
    return torch.cat(output, dim=0)


@torch.inference_mode()
def extract_tokens_from_paths(paths, model, device: torch.device,
                              transform, batch: int = 16) -> torch.Tensor:
    """Tokens for image paths through the frozen protocol transform."""
    from PIL import Image

    chunks = []
    for start in range(0, len(paths), batch):
        images = []
        for path in paths[start:start + batch]:
            with Image.open(path) as handle:
                tensor = transform(handle.convert("RGB"))
            images.append(
                (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
        chunks.append(extract_tokens(model, images, device).half().cpu())
    return torch.cat(chunks, dim=0)
