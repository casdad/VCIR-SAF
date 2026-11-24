#!/usr/bin/env python
"""Admission-rule ablations on the frozen episodes.

    python scripts/run_ablation.py grid      --seeds ... --out results/runs/ablation_grid
    python scripts/run_ablation.py factorial --seeds ... --out results/runs/ablation_factorial
    python scripts/run_ablation.py floor     --seeds ... --out results/runs/ablation_floor
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import ablation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    return ablation.run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
