#!/usr/bin/env python
"""SAF as a plug-in bank construction on a host detector (paper Table 12)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import plugin  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(plugin.run(sys.argv[1:]))
