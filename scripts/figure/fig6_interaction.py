#!/usr/bin/env python
"""Figure 6: 2x2 candidate-pool x admission-rule interaction (Table 8)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import OURS, REF, frame, load, save, style


def draw(path: Path, tables: Path) -> None:
    style()
    table = load(tables, "table8.json")
    table = table.get("effects", table)
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for shot, marker, color in (("4", "o", OURS), ("8", "D", REF)):
        block = table.get(shot)
        if not block or "cells" not in block:
            continue
        cells = {name: (float(np.mean(list(value.values())))
                        if isinstance(value, dict) else float(value))
                 for name, value in block["cells"].items()}
        cond = [cells["cond_random"], cells["cond_topm"]]
        glob = [cells["global_random"], cells["global_topm"]]
        ax.plot([0, 1], glob, marker + "--", color=color, linewidth=1.4,
                markersize=5, label="global pool, %s-shot" % shot)
        ax.plot([0, 1], cond, marker + "-", color=color, linewidth=1.6,
                markersize=5, label="query pool, %s-shot" % shot)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random budget", "Top-m"])
    ax.set_ylabel("AUROC gain vs pure support")
    ax.legend(frameon=False, fontsize=5.8)
    ax.axhline(0, color=REF, linewidth=0.6, linestyle=":")
    frame(ax)
    save(fig, path / "fig6_interaction")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.tables))
    print("wrote %s/fig6_interaction.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
