#!/usr/bin/env python
"""Figure 7: score ECDFs before/after SAF (paper section 5.5)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import OURS, REF, frame, save, style


def ecdf(values):
    values = np.sort(np.asarray(values, dtype=float))
    return values, np.arange(1, values.size + 1) / values.size


def draw(path: Path, run: Path) -> None:
    style()
    available = [shot for shot in (4, 8)
                 if (run / "analysis" / ("ecdf_%d.npz" % shot)).is_file()]
    if not available:
        raise SystemExit("no ecdf_*.npz; run scripts/run_analysis.py first")
    fig, axes = plt.subplots(1, len(available), figsize=(3.2 * len(available), 2.6),
                             squeeze=False)
    for ax, shot in zip(axes[0], available):
        archive = run / "analysis" / ("ecdf_%d.npz" % shot)
        data = np.load(archive, allow_pickle=False)
        labels = data["labels"]
        for branch, color, linestyle in (("support", REF, "--"), ("saf", OURS, "-")):
            for label, suffix in ((0, "normal"), (1, "defect")):
                values = data[branch][labels == label]
                x, y = ecdf(values)
                ax.plot(x, y, linestyle, color=color, linewidth=1.1,
                        label="%s, %s" % ("support" if branch == "support" else "SAF",
                                           suffix))
        ax.set_title("%d-shot" % shot, fontsize=7.0)
        ax.set_xlabel("image-level anomaly score")
        ax.set_ylabel("empirical CDF")
        ax.legend(frameon=False, fontsize=5.0)
        frame(ax)
    save(fig, path / "fig7_ecdf")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="results/runs/main_realiad")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.run))
    print("wrote %s/fig7_ecdf.png" % args.out)
    return 0
