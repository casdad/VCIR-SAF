#!/usr/bin/env python
"""MANTA-Tiny runner: five views per sample (paper Table 4)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import manta  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(manta.run(sys.argv[1:]))
