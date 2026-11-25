#!/usr/bin/env python
"""Shared style for the per-figure scripts (fig1_framework.py ... figure7.py).

One font scale, one colour meaning and one line width for every paper figure.
Each figureN.py imports from here and renders exactly one figure into its own
folder; ``python scripts/reproduce_figures.py`` renders all seven from this
same code. Every data figure reads results/runs/tables/table*.json -- never a
number typed into the plotting code, and never the manuscript.
"""
from __future__ import annotations

import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS = "#2a5d9f"
REF = "#6b6b6b"
NEG = "#b8342a"
POS = "#2f7d4f"
ALT = "#c9832a"
INK = "#1b1b1b"
LIGHT = "#d9d9d9"
SOFT = "#a8a8a8"


def cjk() -> None:
    """Switch to a CJK-capable font chain (paper 图 6/7 use Chinese labels)."""
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "figure.dpi": 150,
    })


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def frame(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out")


def tag(ax, letter: str) -> None:
    ax.text(-0.14, 1.06, "(" + letter + ")", transform=ax.transAxes,
            fontsize=7.5, fontweight="bold", ha="left", va="bottom")


def load(tables: Path, name: str) -> dict:
    path = tables / name
    if not path.is_file():
        raise SystemExit("missing %s; run scripts/reproduce_tables.py first" % path)
    return json.loads(path.read_text(encoding="utf-8"))
