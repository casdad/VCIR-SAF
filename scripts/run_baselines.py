#!/usr/bin/env python
"""Paired baselines on the identical episodes (paper Table 3 adapted rows)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import baselines  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(baselines.run(sys.argv[1:]))
