#!/usr/bin/env python
"""Figure 1: VCIR-SAF pipeline schematic (no data).

Support bank / query / batch candidates / admission / scoring. Renders
fig1_framework.png into this folder by default.

Usage:
    python scripts/figure/fig1_framework.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt

from figstyle import INK, LIGHT, REF, save, style


def figure_schematic(path: Path) -> None:
    """Figure 1: support bank / query / batch candidates / admission / scoring."""
    style()
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    boxes = [
        (0.15, 1.0, 1.7, 1.0, "support bank\n$K_{sup}$", LIGHT),
        (2.35, 1.9, 1.9, 0.85, "query $x_i$", "#eef2f8"),
        (2.35, 0.25, 1.9, 0.85, "batch candidates\n$N(i)$", LIGHT),
        (5.0, 0.25, 1.9, 0.85, "admission\n$a_j \\leq \\tau$", "#e6f0e8"),
        (7.6, 1.0, 1.9, 1.0, "reference\n$R(i)=K_{sup}\\cup K_{N}$", "#e8eef7"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color,
                                   edgecolor=INK, linewidth=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5)
    arrows = [((1.85, 1.5), (2.35, 2.1)), ((4.25, 2.2), (7.6, 2.0)),
              ((4.25, 0.65), (5.0, 0.65)), ((6.9, 0.65), (7.6, 1.2)),
              ((1.85, 1.4), (7.6, 1.2))]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", linewidth=0.6, color=INK,
                                    shrinkA=2, shrinkB=2))
    ax.text(5.0, 2.55, "score: top-1% mean of min token distance",
            ha="center", fontsize=6.5, color=REF)
    save(fig, path / "fig1_framework")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()
    figure_schematic(Path(args.out))
    print("wrote fig1_framework.png in %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
