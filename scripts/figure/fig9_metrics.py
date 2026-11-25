#!/usr/bin/env python
"""Figure 9: AUPRC/recall operating points and pixel localisation (paper 9)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import ALT, INK, OURS, SOFT, frame, load, save, style

METRICS = [("auprc", "AUPRC"), ("recall0.01", "Recall@1%"),
           ("recall0.05", "Recall@5%"), ("recall0.1", "Recall@10%")]


def draw(path: Path, tables: Path) -> None:
    style()
    analysis = load(tables, "table16.json")
    operating = analysis.get("operating_points", {})
    pixel = analysis.get("pixel", {})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    x = np.arange(len(METRICS))
    for index, shot in enumerate(("4", "8")):
        block = operating.get(shot)
        if not block:
            continue
        means = [block[key]["mean"] for key, _ in METRICS]
        lo = [block[key]["mean"] - block[key]["ci"][0] for key, _ in METRICS]
        hi = [block[key]["ci"][1] - block[key]["mean"] for key, _ in METRICS]
        axes[0].bar(x + (index - 0.5) * 0.36, means, 0.36,
                    color=OURS if shot == "4" else ALT, label="%s-shot" % shot)
        axes[0].errorbar(x + (index - 0.5) * 0.36, means, yerr=[lo, hi],
                         fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
    axes[0].axhline(0, color=INK, linewidth=0.6, linestyle=":")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([name for _, name in METRICS], fontsize=6.2)
    axes[0].set_ylabel("SAF - support")
    axes[0].legend(frameon=False, fontsize=5.6)
    frame(axes[0])

    shot = next(iter(pixel), None)
    if shot:
        block = pixel[shot]
        methods = [("support", SOFT, "Support"), ("saf", OURS, "SAF"),
                   ("patchcore", ALT, "PatchCore-style")]
        methods = [(key, color, name) for key, color, name in methods
                   if key in block or (key == "saf" and "saf" in block)]
        values = [("Pixel-AUROC", "pixel_auroc"), ("AUPRO", "aupro")]
        width = 0.24 if len(methods) == 3 else 0.32
        for index, (key, color, name) in enumerate(methods):
            if key not in block:
                continue
            bars = [block[key]["pixel_auroc"], block[key]["aupro"]]
            axes[1].bar(np.arange(2) + (index - 1) * (width + 0.04), bars,
                        width, color=color, label=name)
        axes[1].set_xticks(np.arange(2))
        axes[1].set_xticklabels([name for name, _ in values])
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("pixel-level score")
        axes[1].legend(frameon=False, fontsize=5.4)
    frame(axes[1])
    save(fig, path / "fig9_metrics")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.tables))
    print("wrote %s/fig9_metrics.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
