#!/usr/bin/env python
"""Cross-defect-type validation (paper Table 5 / Figure 3)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import defecttype  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(defecttype.run(sys.argv[1:]))
