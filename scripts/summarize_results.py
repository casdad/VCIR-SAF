"""Assemble the manuscript tables from completed experiment runs.

This script does not rerun any experiment. Give it the run directories written by
the drivers under ``results/runs`` and it writes the paper-table payloads
(``table1.json`` ... ``table19.json``) plus a Markdown summary under ``--out``.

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



def paired_gains(main: Path) -> dict:
    """SAF minus each control, paired by category and seed (paper Table 7).

    The per-episode records are used directly: subtracting two summary deltas
    would not preserve the category/seed pairing and could change the bootstrap
    interval.
    """
    records = []
    for path in sorted((main / "per_episode").glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return {}
    controls = ("support", "union_all", "random_same", "similarity",
                "permuted", "density")
    out = {}
    for shot in sorted({int(r["shot"]) for r in records}):
        local = [r for r in records if int(r["shot"]) == shot]
        block = {}
        for control in controls:
            per_category: dict[str, list[float]] = {}
            for record in local:
                per_category.setdefault(record["category"], []).append(
                    record["saf"] - record[control])
            means = {c: float(np.mean(v)) for c, v in per_category.items()}
            lo, hi = category_cluster_ci(means, REPS, SEED)
            block[control] = {
                "mean": float(np.mean(list(means.values()))),
                "ci": [lo, hi],
                "wins": int(sum(1 for v in means.values() if v > 0)),
                "n": len(means),
                "per_class": means,
            }
        out[str(shot)] = block
    return out


def protocol_tables():
    """Tables 1-2: the fixed dataset/protocol definitions."""
    from vcirsaf.data import datasets
    main = list(datasets.REAL_IAD_CATEGORIES)
    auxiliary = ["end_cap", "rolled_strip_base", "switch", "terminalblock",
                 "transistor1"]
    excluded = ["bottle_cap", "plastic_plug"]
    table1 = {
        "Real-IAD-QS": {"classes": 18, "shots": [4, 8],
                        "test_panels_per_class": 600,
                        "defect_ratio": 0.5, "views": "multi"},
        "MANTA-Tiny": {"classes": 12, "shots": [4, 8],
                       "test": "160-300 workpieces x 5 views",
                       "defect_ratio": 0.335, "views": 5},
        "VisA": {"classes": 12, "shots": [4, 8], "test": "full test split",
                 "defect_ratio": 0.111, "views": "single"},
        "MVTec LOCO": {"classes": 5, "shots": [4, 8],
                       "test": "logical-anomaly test split",
                       "defect_ratio": 0.494, "views": "single"},
        "MVTec AD": {"classes": 15, "shots": [4, 8], "test": "full test split",
                     "defect_ratio": 0.729, "views": "single"},
    }
    table2 = {
        "class_source": "official 30-class Real-IAD JSON",
        "ok_qs_classes": 25,
        "both_at_least_300": 23,
        "main_classes": main,
        "auxiliary_classes": auxiliary,
        "excluded_for_insufficient_qs": excluded,
        "bottle_cap_qs_panels": 248,
        "plastic_plug_qs_panels": 279,
        "labels": "anomaly_class: OK=normal, QS=missing part",
        "test_seed": "default_rng(20261106 + crc32('realiad:<class>'))",
        "test_draw": "300 OK then 300 QS, without replacement, paths sorted",
        "support_seed": "default_rng(seed + crc32('realiad:<class>') % 1000000)",
        "support_pool": "train OK after removing S#### shared with test",
        "support_seeds": list(range(20261041, 20261051)),
        "shots": [4, 8],
        "physical_isolation": "support and test share no S#### sample",
    }
    return table1, table2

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
    if not payload:
        return {}
    return {"summary": payload.get("summary", {}),
            "effects": payload.get("effects", {})}


def diagnostics(main: Path):
    """Table 13: mean library composition and score shifts from per-episode rows."""
    records = []
    for path in sorted((main / "per_episode").glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return {}
    keys = ("keep_mean", "fallback_rate", "purity_saf_normal",
            "purity_saf_defect", "purity_union", "leak_mean", "newview_saf",
            "newview_union", "delta_support_normal", "delta_support_defect",
            "delta_support_mean")
    out = {}
    for shot in sorted({int(r["shot"]) for r in records}):
        local = [r for r in records if int(r["shot"]) == shot]
        out[str(shot)] = {
            key: float(np.mean([r[key] for r in local]))
            for key in keys if key in local[0]}
    return out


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
        "table1": None,
        "table2": None,
        "table3": main_table(Path(args.main), Path(args.baselines)),
        "table4": cross_dataset({
            "VisA": cross_root / "main_visa",
            "MVTec AD": cross_root / "main_mvtec",
            "MVTec LOCO": cross_root / "main_loco",
            "MANTA-Tiny": cross_root / "main_manta",
        }),
        "table5": cross_defect(Path(args.defect)),
        "table6": main_table(Path(args.main)),
        "table7": paired_gains(Path(args.main)),
        "table8": factorial(Path(args.factorial)),
        "table9": (_load(Path(args.grid) / "grid.json") or {}).get(
            "summary", {}),
        "table10": budget(Path(args.grid), Path(args.topm)),
        "table11": plugin(Path(args.plugin)),
        "table12": ranking(Path(args.anchor)),
        "table13": diagnostics(Path(args.main)),
        "table14": analysis(Path(args.analysis)).get("score_groups", {}),
        "table15": analysis(Path(args.analysis)).get("newview", {}),
        "table16": {"image_auroc": {
                        shot: block.get("means", {})
                        for shot, block in main_table(Path(args.main)).items()
                        if shot in ("4", "8")},
                    "operating_points": analysis(Path(args.analysis)).get(
                        "operating_points", {}),
                    "pixel": pixel(Path(args.pixel))},
        "table17": timing(Path(args.timing)),
        "table18": robustness(Path(args.robustness)),
        "table19": cross_view(Path(args.crossview)),
    }
    table1, table2 = protocol_tables()
    tables["table1"] = table1
    tables["table2"] = table2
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
