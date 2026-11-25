#!/usr/bin/env python
"""Figure 5: main Real-IAD-QS comparison (paper Table 3/6)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import ALT, INK, OURS, frame, load, save, style

ORDER = [("support", "Support"), ("union_all", "Union all"),
         ("random_same", "Random"), ("similarity", "Similarity"),
         ("permuted", "Permuted"), ("density", "Density"), ("saf", "SAF")]


def draw(path: Path, tables: Path) -> None:
    style()
    table = load(tables, "table3.json")
    shots = [s for s in ("4", "8") if s in table]
    if not shots:
        raise SystemExit("table3.json is empty")
    x = np.arange(len(ORDER))
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    width = 0.36
    for index, shot in enumerate(shots):
        values = [table[shot]["means"].get(key, np.nan) for key, _ in ORDER]
        ax.bar(x + (index - 0.5) * width, values, width,
               color=OURS if shot == "4" else ALT, label="%s-shot" % shot)
        for xi, value in zip(x + (index - 0.5) * width, values):
            if np.isfinite(value):
                ax.text(xi, value + 0.004, "%.3f" % value, ha="center",
                        va="bottom", fontsize=4.8, rotation=90, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in ORDER], rotation=25, ha="right",
                       fontsize=5.6)
    ax.set_ylabel("image-level AUROC")
    ax.set_ylim(0.68, None)
    ax.legend(frameon=False, fontsize=5.8)
    frame(ax)
    save(fig, path / "fig5_comparison")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.tables))
    print("wrote %s/fig5_comparison.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
