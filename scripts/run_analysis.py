#!/usr/bin/env python
"""Post-hoc analyses of a main run (paper sections 5.5 and 5.7)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.engine import analysis  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(analysis.main(sys.argv[1:]))
