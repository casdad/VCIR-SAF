#!/usr/bin/env python
"""Batch-size and defect-ratio sweep (paper Table 15)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import robustness  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[50, 150, 600])
    parser.add_argument("--ratios", nargs="+", type=float,
                        default=[0.01, 0.05, 0.10, 0.25, 0.50])
    parser.add_argument("--ratio-size", type=int, default=300)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    forwarded = ["--dataset", args.dataset, "--seeds", *[str(s) for s in args.seeds],
                 "--shots", *[str(s) for s in args.shots],
                 "--sizes", *[str(s) for s in args.sizes],
                 "--ratios", *[str(r) for r in args.ratios],
                 "--ratio-size", str(args.ratio_size),
                 "--draws", str(args.draws), "--device", args.device,
                 "--out", args.out]
    if args.categories:
        forwarded += ["--categories", *args.categories]
    return robustness.run(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
