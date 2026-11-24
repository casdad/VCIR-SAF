#!/usr/bin/env python
"""Score the Real-IAD-QS episodes (the paper's main benchmark).

Writes the per-episode and per-query payloads behind Tables 6, 7, 10 and 13. Requires the dataset and the frozen DINOv2 checkpoint; a 600-panel class
takes a few seconds of scoring plus the feature extraction pass.

    python scripts/run_realiad.py --seeds 20261041 ... 20261050 \
        --out results/runs/main_realiad
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import gate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Real-IAD-QS")
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--quantile", type=float, default=None)
    parser.add_argument("--min-keep", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    forwarded = ["--dataset", args.dataset, "--seeds", *[str(s) for s in args.seeds],
                 "--shots", *[str(s) for s in args.shots],
                 "--device", args.device, "--out", args.out]
    if args.categories:
        forwarded += ["--categories", *args.categories]
    if args.quantile is not None:
        forwarded += ["--quantile", str(args.quantile)]
    if args.min_keep is not None:
        forwarded += ["--min-keep", str(args.min_keep)]
    return gate.run(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
