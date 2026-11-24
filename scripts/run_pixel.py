#!/usr/bin/env python
"""Pixel-level localisation (paper Figure 9b and section 5.6.2)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import pixel  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(pixel.run(sys.argv[1:]))
