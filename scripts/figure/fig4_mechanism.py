#!/usr/bin/env python
"""Figure 4: fixed-budget ranking sweep (paper Table 12)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt

from figstyle import ALT, OURS, frame, load, save, style


def draw(path: Path, tables: Path) -> None:
    style()
    table = load(tables, "table12.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for shot, color in (("4", OURS), ("8", ALT)):
        block = table.get(shot)
        if not block:
            continue
        alphas = [key for key in block if key.startswith("alpha")]
        xs = [float(key.replace("alpha", "")) for key in alphas]
        axes[0].plot(xs, [block[key]["score"] for key in alphas], "o-",
                     color=color, markersize=3, linewidth=1.2,
                     label="%s-shot AUROC" % shot)
        axes[1].plot(xs, [block[key]["purity"] for key in alphas], "s--",
                     color=color, markersize=3, linewidth=1.1,
                     label="%s-shot purity" % shot)
    axes[0].set_xlabel("mixing weight alpha (1 = SAF ranking)")
    axes[0].set_ylabel("image-level AUROC")
    axes[1].set_xlabel("mixing weight alpha")
    axes[1].set_ylabel("admitted-bank purity")
    for ax in axes:
        ax.legend(frameon=False, fontsize=5.8)
        frame(ax)
    save(fig, path / "fig4_mechanism")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.tables))
    print("wrote %s/fig4_mechanism.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
