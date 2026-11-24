#!/usr/bin/env python
"""Render the manuscript figures from completed runs.

Figure 1/2 are schematics. Figures 3-7 and 9 read the table payloads written by
``scripts/summarize_results.py``; Figure 8 regenerates example panels from the
raw images and a main run. Nothing is copied from the manuscript.

    python scripts/summarize_results.py --out results/tables
    python scripts/reproduce_figures.py --tables results/tables --out results/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "figure"))

from fig1_framework import figure_schematic  # noqa: E402
from fig2_admission import figure_admission  # noqa: E402
from fig3_defect_type import draw as draw3  # noqa: E402
from fig4_mechanism import draw as draw4  # noqa: E402
from fig5_comparison import draw as draw5  # noqa: E402
from fig6_interaction import draw as draw6  # noqa: E402
from fig7_ecdf import draw as draw7  # noqa: E402
from fig9_metrics import draw as draw9  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default="results/tables")
    parser.add_argument("--out", default="results/figures")
    parser.add_argument("--run", default="results/runs/main_realiad")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite %s" % out)
    out.mkdir(parents=True)
    figure_schematic(out)
    figure_admission(out)
    draw3(out, Path(args.tables))
    draw4(out, Path(args.tables))
    draw5(out, Path(args.tables))
    draw6(out, Path(args.tables))
    draw7(out, Path(args.run))
    draw9(out, Path(args.tables))
    print("wrote %s (Figure 8 is generated separately by scripts/figure/fig8_cases.py)"
          % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
