"""Assemble the manuscript tables from completed experiment runs.

This script does not rerun any experiment. Give it the run directories written by
the drivers under ``results/runs`` and it writes the paper-table payloads
(``table3.json`` ... ``table16.json``) plus a Markdown summary under ``--out``.

Only tables whose inputs are present are written; missing inputs are reported and
skipped, never filled with a copied manuscript number. The official
PatchCore/MuSc/SubspaceAD rows of Table 3 come from their own repositories and are
not produced here (see ``baselines/README.md``); the adapted rows are read from
``run_baselines``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from vcirsaf.evaluation.metrics import category_cluster_ci
from vcirsaf.utils.io import write_json

SEED = 20261117
REPS = 4000


def _load(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _paired(records, a, b):
    per_class: dict[str, list[float]] = {}
    for record in records:
        per_class.setdefault(record["category"], []).append(record[a] - record[b])
    means = {key: float(np.mean(value)) for key, value in per_class.items()}
    lo, hi = category_cluster_ci(means, REPS, SEED)
    return {"mean": float(np.mean(list(means.values()))), "ci": [lo, hi],
            "wins": int(sum(1 for value in means.values() if value > 0)),
            "n": len(means), "per_class": means}


def main_table(main: Path, baselines: Path | None = None):
    payload = _load(main / "summary.json")
    if not payload:
        return {}
    out = {}
    for shot, block in payload.get("shots", {}).items():
        out[shot] = {
            "means": block["variants"],
            "paired_vs_support": {
                key: {k: v for k, v in value.items() if k != "per_class"}
                for key, value in block.get("paired_vs_support", {}).items()},
            "n_episodes": block.get("n_episodes"),
            "n_categories": block.get("n_categories"),
        }
    if baselines is not None:
        adapted = _load(baselines / "summary.json")
        if adapted:
            out["adapted_baselines"] = adapted
    return out


def cross_dataset(dirs: dict[str, Path]):
    out = {}
    for name, root in dirs.items():
        payload = _load(root / "summary.json")
        if not payload:
            continue
        out[name] = payload
    return out


def cross_defect(root: Path):
    return _load(root / "summary.json") or {}


def robustness(root: Path):
    return _load(root / "summary.json") or {}


def plugin(root: Path):
    payload = _load(root / "summary.json") or {}
    out = {}
    for style, shots in payload.items():
        out[style] = shots
    return out


def ranking(root: Path):
    return _load(root / "summary.json") or {}


def budget(grid: Path, topm: Path | None = None):
    out = {}
    grid_payload = _load(grid / "grid.json")
    if grid_payload:
        out["grid"] = grid_payload.get("summary", {})
    if topm is not None:
        topm_payload = _load(topm / "topm.json")
        if topm_payload:
            out["topm"] = topm_payload.get("summary", {})
    return out


def factorial(root: Path):
    payload = _load(root / "factorial.json")
    return payload.get("effects", {}) if payload else {}


def diagnostics(main: Path):
    payload = _load(main / "summary.json")
    if not payload:
        return {}
    return {shot: block.get("diagnostics", {})
            for shot, block in payload.get("shots", {}).items()}


def analysis(root: Path):
    out = {}
    for name in ("candidates", "newview", "score_groups", "failures", "ecdf",
                 "operating_points"):
        payload = _load(root / "analysis" / (name + ".json"))
        if payload:
            out[name] = payload
    return out


def timing(root: Path):
    return _load(root / "summary.json") or {}


def cross_view(root: Path):
    return _load(root / "summary.json") or {}


def pixel(root: Path):
    return _load(root / "pixel_summary.json") or {}


def _markdown(name: str, payload: dict) -> str:
    return "# %s\n\n```json\n%s\n```\n" % (
        name, json.dumps(payload, indent=1, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", default="results/runs/main_realiad")
    parser.add_argument("--baselines", default="results/runs/baselines")
    parser.add_argument("--cross-dir", default="results/runs")
    parser.add_argument("--defect", default="results/runs/cross_defect")
    parser.add_argument("--robustness", default="results/runs/robustness")
    parser.add_argument("--plugin", default="results/runs/plugin")
    parser.add_argument("--anchor", default="results/runs/anchor_control")
    parser.add_argument("--grid", default="results/runs/ablation_grid")
    parser.add_argument("--topm", default="results/runs/ablation_topm")
    parser.add_argument("--factorial", default="results/runs/ablation_factorial")
    parser.add_argument("--analysis", default="results/runs/main_realiad")
    parser.add_argument("--timing", default="results/runs/timing")
    parser.add_argument("--crossview", default="results/runs/crossview")
    parser.add_argument("--pixel", default="results/runs/pixel")
    parser.add_argument("--out", default="results/tables")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("refusing to overwrite %s" % out)
    out.mkdir(parents=True)
    cross_root = Path(args.cross_dir)
    tables = {
        "table3": main_table(Path(args.main), Path(args.baselines)),
        "table4": cross_dataset({
            "VisA": cross_root / "main_visa",
            "MVTec AD": cross_root / "main_mvtec",
            "MVTec LOCO": cross_root / "main_loco",
            "MANTA-Tiny": cross_root / "main_manta",
        }),
        "table5": cross_defect(Path(args.defect)),
        "table6": main_table(Path(args.main)),
        "table7": {k: v.get("paired_vs_support", {})
                   for k, v in main_table(Path(args.main)).items()
                   if k in ("4", "8")},
        "table8": budget(Path(args.grid), Path(args.topm)),
        "table9": ranking(Path(args.anchor)),
        "table10": diagnostics(Path(args.main)),
        "table11": factorial(Path(args.factorial)),
        "table12": plugin(Path(args.plugin)),
        "table13": analysis(Path(args.analysis)),
        "table14": timing(Path(args.timing)),
        "table15": robustness(Path(args.robustness)),
        "table16": cross_view(Path(args.crossview)),
        "pixel": pixel(Path(args.pixel)),
    }
    index = {}
    for name, payload in tables.items():
        write_json(out / (name + ".json"), payload)
        (out / (name + ".md")).write_text(_markdown(name, payload), encoding="utf-8")
        index[name] = bool(payload)
        print("[%s] %s" % (name, "ok" if payload else "MISSING INPUT"))
    write_json(out / "index.json", index)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
