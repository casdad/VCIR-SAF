#!/usr/bin/env python
"""Verify that the dataset roots resolve to the expected benchmark layouts.

This is a path/structure check only: it does not extract features or run a model.

    python scripts/check_data_layout.py
    python scripts/check_data_layout.py --quick
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.cfg import settings  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LAYOUT = {
    "real_iad": "real_iad/extracted/Real-IAD/<class>/{OK,NG}/S####/*.jpg",
    "mvtec_ad": "mvtec_ad/<class>/{train/good,test/<defect>,ground_truth/<defect>}",
    "visa": "visa/<class>/Data/Images/{Normal,Anomaly} + visa/split_csv/2cls_fewshot.csv",
    "mvtec_loco_anomaly_detection": "mvtec_loco_anomaly_detection/<class>/{train,test}/...",
    "manta_tiny": "manta_tiny/extracted/<domain>/<class>/{train,test}/...",
}


def count_images(root: Path, cap: int = 400_000) -> tuple[int, float]:
    total, size = 0, 0.0
    for base, _dirs, files in os.walk(root):
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXT:
                total += 1
                try:
                    size += os.path.getsize(os.path.join(base, name))
                except OSError:
                    pass
                if total >= cap:
                    return total, size
    return total, size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="only check roots and first-level directories")
    args = parser.parse_args(argv)

    print("== resolved paths")
    for key, value in settings.describe().items():
        print("  %-10s %-78s %s" % (key, value,
                                    "OK" if Path(value).exists() else "missing"))

    data_root = Path(settings.DATA_ROOT)
    print("\n== datasets")
    if not data_root.is_dir():
        print("  VCIR_DATA_ROOT does not exist: %s" % data_root)
        print("  the release ships no data; see README section 4")
        return 1
    for name, layout in LAYOUT.items():
        root = data_root / name
        if not root.is_dir():
            print("  [MISS] %-32s expected %s" % (name, layout))
            continue
        entries = sorted(p.name for p in root.iterdir() if p.is_dir())
        if args.quick:
            print("  [ OK ] %-32s %d first-level directories" % (name, len(entries)))
        else:
            images, size = count_images(root)
            print("  [ OK ] %-32s %6d images / %7.1f MB" % (name, images, size / 1e6))

    print("\n== weights")
    for label, path in (("DINOv2 ViT-S/14", settings.DINO_WEIGHTS),
                        ("DINOv2 ViT-L/14", settings.DINO_L_WEIGHTS),
                        ("DINOv2 hub source", settings.DINO_REPO)):
        print("  %-18s %-78s %s" % (label, path,
                                    "OK" if Path(path).exists() else "missing"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
