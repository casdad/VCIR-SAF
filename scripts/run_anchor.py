#!/usr/bin/env python
"""Fixed-bank-size ranking sweep (paper Table 9 / Figure 4)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import anchor  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(anchor.run(sys.argv[1:]))
