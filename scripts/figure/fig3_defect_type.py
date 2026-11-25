#!/usr/bin/env python
"""Figure 3: cross-defect-type AUROC (paper Table 5)."""
from __future__ import annotations

import argparse
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np

from figstyle import ALT, INK, OURS, SOFT, frame, load, save, style

GROUPS = [("QS", "missing (QS)"), ("ZW", "dirt (ZW)"),
          ("HS", "scratch (HS)"), ("BX", "deform (BX)"),
          ("mixed", "mixed")]


def draw(path: Path, tables: Path) -> None:
    style()
    table = load(tables, "table5.json")
    shots = ["4", "8"]
    positions, support, density, saf, notes = [], [], [], [], []
    x = 0.0
    for key, _ in GROUPS:
        if key not in table:
            continue
        for shot in shots:
            block = table[key].get(shot)
            if not block:
                continue
            positions.append(x)
            support.append(block["support"])
            density.append(block["density"])
            saf.append(block["saf"])
            notes.append((block["delta"], block["wins"], block["n"]))
            x += 1.0
        x += 0.5
    if not positions:
        raise SystemExit("table5.json is empty")
    px = np.asarray(positions)
    width = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(px - width, support, width, color=SOFT, label="Support only")
    ax.bar(px, density, width, color=ALT, label="In-batch density")
    ax.bar(px + width, saf, width, color=OURS, label="VCIR-SAF")
    for pos, note, value in zip(px + width, notes, saf):
        ax.text(pos, value + 0.008, "%+.3f (%d/%d)" % note, ha="center",
                va="bottom", fontsize=5.2, color=INK)
    ax.set_ylim(0.55, max(support + density + saf) + 0.06)
    ax.set_xticks(px)
    labels = []
    for key, name in GROUPS:
        if key in table:
            labels.extend(["%s\n%s-shot" % (name, shot) for shot in shots
                           if shot in table[key]])
    ax.set_xticklabels(labels, fontsize=5.6)
    ax.set_ylabel("image-level AUROC")
    ax.legend(frameon=False, ncol=3, fontsize=5.8, loc="upper left")
    frame(ax)
    save(fig, path / "fig3_defect_type")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    draw(Path(args.out), Path(args.tables))
    print("wrote %s/fig3_defect_type.png" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
