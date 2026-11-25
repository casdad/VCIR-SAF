#!/usr/bin/env python
"""Figure 8: normal/defect score and heat-map examples (paper 5.6.1).

The script regenerates the panels from the raw images and the main-run arrays:
query image, support-bank heat map, SAF heat map and three admitted references.
It needs the dataset, DINOv2 weights and a completed main run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vcirsaf.cfg import constants, protocol  # noqa: E402
from vcirsaf.data import datasets, features  # noqa: E402
from vcirsaf.engine import anchor, episode as ep, gate  # noqa: E402
from vcirsaf.models import saf  # noqa: E402

from figstyle import INK, save, style  # noqa: E402

TOP = float(constants.get("top_fraction").value)


def _heat(distance: np.ndarray, size: int = 448) -> np.ndarray:
    grid = torch.from_numpy(distance.reshape(1, 1, 32, 32).astype(np.float32))
    return F.interpolate(grid, size=(size, size), mode="bilinear",
                         align_corners=False)[0, 0].numpy()


def _display(path: str, size: int = 448) -> np.ndarray:
    with Image.open(path) as handle:
        image = handle.convert("RGB")
        image = image.resize((size, size), Image.BILINEAR)
        return np.asarray(image)


def draw(path: Path, run: Path, category: str, shot: int, seed: int,
         device: str) -> None:
    style()
    archive = run / "per_query" / ("%s_%d_%d.npz" % (category, shot, seed))
    if not archive.is_file():
        raise SystemExit("missing %s" % archive)
    data = np.load(archive, allow_pickle=False)
    labels = data["labels"].astype(int)
    support_score = data["score_support"].astype(float)
    saf_score = data["score_saf"].astype(float)
    keep = data["keep_n"].astype(int)
    order = data["order"].astype(int)
    device = torch.device(device)
    model = features.load_dino(device)
    transform = ep.image_transform()
    ctx = anchor.gate_context("Real-IAD-QS", category, device, model, transform,
                              40, True)
    case = ctx["case"]
    indices = datasets.support_indices(case, shot, seed)
    bank = ep.load_support(case, indices, device, model, transform, {}, ctx["archive"])
    token_support = saf.token_distance(ctx["tokens"], bank.flat)
    panel_support = gate.top_mean(token_support, TOP * ctx["tokens"].shape[1]
                                  ).float().cpu().numpy()
    mask = saf.admission_mask(ctx["order"], panel_support,
                              float(constants.get("saf_quantile").value),
                              int(constants.get("saf_min_keep").value))[0]
    kept = gate.min_over_slots(ctx["neigh"], mask)
    saf_tokens = torch.minimum(token_support, kept)

    # Three representative rows: two normal queries (high support score) and one
    # defect query with the largest score drop.
    normal = np.flatnonzero(labels == 0)
    defect = np.flatnonzero(labels == 1)
    picks = [normal[np.argsort(support_score[normal])[-1]],
             normal[np.argsort(support_score[normal])[-2]],
             defect[np.argmin(saf_score[defect] - support_score[defect])]]
    fig, axes = plt.subplots(3, 5, figsize=(7.4, 4.6))
    for row, index in enumerate(picks):
        admitted = [int(j) for j in order[index][mask[index]]][:3]
        if not admitted:
            admitted = [int(j) for j in order[index][:3] if int(j) >= 0]
        maps = [ctx["paths"][index], None, None] + [
            ctx["paths"][j] for j in admitted]
        for col in range(5):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.imshow(_display(ctx["paths"][index]))
                ax.set_title("%s\nF=%.3f" % (
                    "normal" if labels[index] == 0 else "defect",
                    support_score[index]), fontsize=5.6)
            elif col == 1:
                ax.imshow(_display(ctx["paths"][index]))
                ax.imshow(_heat(token_support[index].float().cpu().numpy()),
                          cmap="inferno", alpha=0.55)
                ax.set_title("support F=%.3f" % support_score[index], fontsize=5.4)
            elif col == 2:
                ax.imshow(_display(ctx["paths"][index]))
                ax.imshow(_heat(saf_tokens[index].float().cpu().numpy()),
                          cmap="inferno", alpha=0.55)
                ax.set_title("SAF F=%.3f" % saf_score[index], fontsize=5.4)
            else:
                ref = admitted[col - 3]
                ax.imshow(_display(ctx["paths"][ref]))
                ax.set_title("a=%.3f" % panel_support[ref], fontsize=5.0)
    fig.text(0.01, 0.5, "query", rotation=90, ha="left", va="center", fontsize=6.0,
             color=INK)
    save(fig, path / "fig8_cases")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="results/runs/main_realiad")
    parser.add_argument("--category", default="usb")
    parser.add_argument("--shot", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261041)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.run), args.category, args.shot, args.seed,
         args.device)
    print("wrote %s/fig8_cases.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
