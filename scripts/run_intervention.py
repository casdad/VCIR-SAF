#!/usr/bin/env python
"""Offline 6-normal / 2-defect quota control (paper section 5.5.3)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import intervention  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(intervention.run(sys.argv[1:]))
