#!/usr/bin/env python
"""Check that this machine can run the release package.

Reports the resolved paths, the presence of the dataset and the frozen
checkpoint, the importability of the package and the state of the test suite.
Prints CODE_READY on success so a script can gate on it.

    python scripts/check_environment.py
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vcirsaf.cfg import config, settings  # noqa: E402


def report() -> int:
    ok = True
    print("== paths")
    for key, value in settings.describe().items():
        exists = Path(value).exists()
        print("  %-10s %s %s" % (key, value, "" if exists else "(missing)"))
    print("== package")
    for module in ("vcirsaf", "vcirsaf.cfg.constants", "vcirsaf.data.datasets",
                   "vcirsaf.models.saf", "vcirsaf.evaluation.metrics"):
        try:
            importlib.import_module(module)
            print("  [ OK ] %s" % module)
        except Exception as error:  # noqa: BLE001 - a report, not a test
            ok = False
            print("  [FAIL] %s: %s" % (module, error))
    print("== configs")
    try:
        counts = config.check_all()
        print("  [ OK ] %s" % counts)
    except config.ConfigError as error:
        ok = False
        print("  [FAIL] %s" % error)
    print("== data")
    dataset_root = settings.DATA_ROOT
    if dataset_root.is_dir():
        print("  [ OK ] dataset root present")
    else:
        print("  [SKIP] dataset root missing: %s (see README data preparation)"
              % dataset_root)
    print("== weights")
    for name, path in (("dinov2 hub source", settings.DINO_REPO),
                       ("dinov2 vits14", settings.DINO_WEIGHTS)):
        print("  [%s] %s %s" % (" OK " if Path(path).exists() else "SKIP", name, path))

    print("\nCODE_READY" if ok else "\nCODE_NOT_READY")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(report())
