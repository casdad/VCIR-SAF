#!/usr/bin/env python
"""Score the single-view benchmarks (MVTec AD / VisA / MVTec LOCO).

Same rule, same scorer, same frozen constants as the main benchmark: only the
dataset adapter changes, so the cross-dataset rows are comparable (paper Table 4).

    python scripts/run_generic.py --dataset VisA --seeds 20261031 ... 20261040 \
        --out results/runs/main_visa
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import gate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["MVTec", "VisA", "LOCO"])
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shots", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    forwarded = ["--dataset", args.dataset, "--seeds", *[str(s) for s in args.seeds],
                 "--shots", *[str(s) for s in args.shots],
                 "--device", args.device, "--out", args.out]
    if args.categories:
        forwarded += ["--categories", *args.categories]
    return gate.run(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
