#!/usr/bin/env python
"""Cross-view repeated-defect control (paper Table 16)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import crossview  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(crossview.run(sys.argv[1:]))
