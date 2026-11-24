"""Single source of truth for every filesystem path the project uses.

The release package ships **code only**. Datasets, pretrained checkpoints and
every experiment output live outside it and are located through environment
variables, so the tree never contains a machine-specific absolute path:

======================  ===============================  =====================
variable                meaning                          default
======================  ===============================  =====================
``VCIR_ROOT``            root of this code package        two levels above this file
``VCIR_DATA_ROOT``      raw datasets                     <root>/data/datasets
``VCIR_WEIGHTS_ROOT``   pretrained checkpoints           <root>/data/weights
``VCIR_RUNS_ROOT``      experiment outputs               <root>/results/runs
======================  ===============================  =====================
"""
from __future__ import annotations

import os
from pathlib import Path

# vcirsaf/cfg/settings.py -> cfg -> vcirsaf -> project root
_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("VCIR_ROOT", _ROOT_DEFAULT))
DATA_ROOT = Path(os.environ.get("VCIR_DATA_ROOT", ROOT / "data" / "datasets"))
WEIGHTS_ROOT = Path(os.environ.get("VCIR_WEIGHTS_ROOT", ROOT / "data" / "weights"))
RUNS_ROOT = Path(os.environ.get("VCIR_RUNS_ROOT", ROOT / "results" / "runs"))
CONFIG_DIR = ROOT / "configs"

# --- frozen backbones -------------------------------------------------------
# DINOv2 ViT-S/14 is the paper's backbone; the weights file is the public
# ``dinov2_vits14_pretrain.pth`` checkpoint loaded through torch.hub's source tree.
DINO_REPO = Path(os.environ.get("VCIR_DINO_REPO", WEIGHTS_ROOT / "dinov2"))
DINO_WEIGHTS = Path(os.environ.get(
    "VCIR_DINO_WEIGHTS", WEIGHTS_ROOT / "dinov2_vits14_pretrain.pth"))
DINO_L_WEIGHTS = Path(os.environ.get(
    "VCIR_DINO_L_WEIGHTS",
    WEIGHTS_ROOT / "torch_home" / "hub" / "checkpoints" / "dinov2_vitl14_pretrain.pth"))


def describe() -> dict[str, str]:
    """Resolved paths, for an environment report or a bug report."""
    return {
        "root": str(ROOT),
        "datasets": str(DATA_ROOT),
        "weights": str(WEIGHTS_ROOT),
        "runs": str(RUNS_ROOT),
        "configs": str(CONFIG_DIR),
    }


def runs(*parts: str) -> Path:
    """A path inside the run-output tree, created on demand by the caller."""
    return RUNS_ROOT.joinpath(*parts)

