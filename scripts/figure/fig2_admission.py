#!/usr/bin/env python
"""Figure 2: support-anchored admission schematic (no data).

Admission works on a within-batch quantile of the regularity score; the two
panels show a 4-shot and an 8-shot batch (fixed RNG, no measured input).
Renders fig2_admission.png into this folder by default.

Usage:
    python scripts/figure/fig2_admission.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import NEG, OURS, REF, frame, save, style


def figure_admission(path: Path) -> None:
    """Figure 2: admission works on a within-batch quantile of the regularity score."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.1))
    rng = np.random.default_rng(20261117)
    score = np.concatenate([rng.normal(0.20, 0.05, 420), rng.normal(0.32, 0.07, 180)])
    for ax, shot, index in zip(axes, (4, 8), (0, 1)):
        tau = np.quantile(score, 0.3)
        admitted = score <= tau
        ax.scatter(score[admitted], rng.uniform(0.2, 0.8, admitted.sum()),
                   s=3, color=OURS, alpha=0.75, label="admitted")
        ax.scatter(score[~admitted], rng.uniform(0.2, 0.8, (~admitted).sum()),
                   s=3, color=REF, alpha=0.5, label="blocked")
        ax.axvline(tau, color=NEG, linewidth=0.7, linestyle="--")
        ax.text(tau, 0.93, " $\\tau=q_{0.3}$", color=NEG, fontsize=6.2)
        ax.set_xlabel("regularity score against the support bank $a_j$")
        ax.set_yticks([])
        if index == 0:
            ax.set_ylabel("%s-shot batch" % shot)
        frame(ax)
    axes[0].legend(loc="upper right", frameon=False, markerscale=2.5)
    save(fig, path / "fig2_admission")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    figure_admission(Path(args.out))
    print("wrote fig2_admission.png in %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
