"""Export the exact Real-IAD-QS episode lists for external baseline runners.

The official PatchCore / MuSc / SubspaceAD repositories bring their own dataset
loaders. This script writes a neutral manifest they can be adapted to, without
copying any image:

    <out>/<class>.json
    <out>/manifest.csv

Each class JSON has the fixed 600-panel test batch (300 normal + 300 QS), the
physical sample id of every panel, and the support paths for every (shot, seed)
cell. Paths are absolute so an external runner can open them directly.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.data import datasets  # noqa: E402
from vcirsaf.engine import episode as ep  # noqa: E402

SHOTS = (4, 8)
SEEDS = tuple(range(20261041, 20261051))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--shots", nargs="+", type=int, default=list(SHOTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite %s" % out)
    out.mkdir(parents=True)

    categories = datasets.REAL_IAD_CATEGORIES
    if args.categories:
        categories = [c for c in categories if c in args.categories]
    rows = []
    for category in categories:
        case = ep.open_case("Real-IAD-QS", category)
        test = []
        for path, label in zip(case.test_paths, case.labels):
            test.append({"path": str(Path(path).resolve()),
                         "label": int(label),
                         "sample": datasets.physical_sample_id(path)})
        support = {}
        for shot in args.shots:
            support[str(shot)] = {}
            for seed in args.seeds:
                indices = datasets.support_indices(case, int(shot), int(seed))
                paths = [str(Path(case.train_normal[int(i)]).resolve())
                         for i in indices]
                support[str(shot)][str(seed)] = paths
                for index, path in zip(indices, paths):
                    rows.append([category, shot, seed, "support", index, path])
        for index, item in enumerate(test):
            rows.append([category, "", "", "test", index, item["path"]])
        payload = {"dataset": "Real-IAD-QS", "category": category,
                   "protocol": case.protocol_version, "test": test,
                   "support": support}
        (out / (category + ".json")).write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        print("%-14s test=%d supports=%s" % (
            category, len(test), {k: len(v) for k, v in support.items()}))

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "shot", "seed", "role", "index", "path"])
        writer.writerows(rows)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
