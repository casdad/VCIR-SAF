#!/usr/bin/env python
"""End-to-end latency and peak memory (paper Table 14)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import timing  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(timing.run(sys.argv[1:]))
