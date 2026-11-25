"""Audit the data split, class selection and token caches.

Writes a JSON report and a short Markdown summary. It never modifies data.

    python scripts/audit_data.py --out /path/to/audit
    python scripts/audit_data.py --encoder-check --out /path/to/audit

The optional encoder check re-extracts the first/last cached panel of one class
per dataset and compares it with the cached token (float16 tolerance). Without
it, the report records the cache schema and the protocol-derived order.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcirsaf.cfg import settings  # noqa: E402
from vcirsaf.data import datasets  # noqa: E402
from vcirsaf.engine import episode as ep  # noqa: E402

CACHE_LAYOUT = {
    "Real-IAD-QS": "anchored_realiad_tokens",
    "VisA": "anchored_visa_tokens",
    "MVTec": "anchored_mvtec_tokens",
    "LOCO": "anchored_loco_tokens",
}
PROBE = {"Real-IAD-QS": "audiojack", "VisA": "candle",
         "MVTec": "bottle", "LOCO": "breakfast_box"}


def _cache_root(dataset: str) -> Path:
    override = settings.RUNS_ROOT
    import os
    if os.environ.get("VCIR_TOKENS_ROOT"):
        override = Path(os.environ["VCIR_TOKENS_ROOT"])
    return override / CACHE_LAYOUT[dataset]


def _real_class_counts() -> list[dict]:
    root = settings.DATA_ROOT / "real_iad"
    rows = []
    for path in sorted((root / "jsons" / "realiad_jsons").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        ok = sum(1 for item in payload["test"]
                 if item.get("anomaly_class") == "OK")
        qs = sum(1 for item in payload["test"]
                 if item.get("anomaly_class") == "QS")
        rows.append({"category": path.stem, "ok": ok, "qs": qs,
                     "main": path.stem in datasets.REAL_IAD_CATEGORIES,
                     "auxiliary": path.stem in {
                         "end_cap", "rolled_strip_base", "switch",
                         "terminalblock", "transistor1"}})
    return rows


def _split_audit() -> dict:
    bad = []
    total = 0
    for category in datasets.REAL_IAD_CATEGORIES:
        case = ep.open_case("Real-IAD-QS", category)
        test_ids = {datasets.physical_sample_id(p) for p in case.test_paths}
        for shot in (4, 8):
            for seed in range(20261041, 20261051):
                total += 1
                indices = datasets.support_indices(case, shot, seed)
                paths = [case.train_normal[int(i)] for i in indices]
                ids = {datasets.physical_sample_id(p) for p in paths}
                if (len(set(indices)) != shot or len(ids & test_ids) != 0
                        or len(paths) != shot):
                    bad.append({"category": category, "shot": shot,
                                "seed": seed, "overlap": len(ids & test_ids)})
        if (len(case.test_normal) != 300 or len(case.test_defect) != 300):
            bad.append({"category": category, "error": "test batch not 300+300"})
    return {"episodes": total, "failures": bad}


def _cache_audit(encoder_check: bool) -> list[dict]:
    rows = []
    probes = [("Real-IAD-QS", category) for category in datasets.REAL_IAD_CATEGORIES]
    probes += [(dataset, category) for dataset, category in PROBE.items()
               if dataset != "Real-IAD-QS"]
    for dataset, category in probes:
        path = _cache_root(dataset) / (category + ".npz")
        if not path.is_file():
            rows.append({"dataset": dataset, "category": category,
                         "status": "missing", "path": str(path)})
            continue
        payload = np.load(path, allow_pickle=False)
        tokens = payload["tokens"]
        if dataset == "LOCO":
            case = datasets.pools("LOCO", category)
            expected = sum(1 for value in case.subtype if int(value) != 2)
        else:
            case = datasets.pools(dataset, category,
                                  protocol_version=datasets.REAL_IAD_V2
                                  if dataset == "Real-IAD-QS" else "legacy")
            expected = len(case.test_paths)
        entry = {"dataset": dataset, "category": category,
                 "status": "ok", "shape": list(tokens.shape),
                 "dtype": str(tokens.dtype), "finite": bool(np.isfinite(tokens).all()),
                 "token_norm_mean": float(np.linalg.norm(tokens[0], axis=-1).mean()),
                 "expected_panels": expected,
                 "schema": list(payload.files),
                 "paths_in_cache": "paths" in payload.files}
        if "paths" in payload.files:
            cached = [str(p) for p in payload["paths"]]
            if dataset == "Real-IAD-QS":
                actual = [str(p) for p in case.test_paths]
                entry["path_tail_matches"] = sum(
                    1 for a, b in zip(cached, actual)
                    if a.replace("\\", "/").split("/")[-3:]
                    == b.replace("\\", "/").split("/")[-3:])
                entry["path_count"] = len(cached)
            else:
                entry["path_count"] = len(cached)
        else:
            entry["path_order_source"] = "protocol only (cache has no paths)"
        if dataset == "LOCO":
            entry["loco_structural_dropped"] = len(case.subtype) - expected
        rows.append(entry)

        if encoder_check and (dataset != "Real-IAD-QS" or category == "audiojack"):
            from PIL import Image
            import torch
            from vcirsaf.data import features
            if dataset == "LOCO":
                keep = [i for i, value in enumerate(case.subtype) if int(value) != 2]
                paths = [str(case.test_paths[i]) for i in keep]
            else:
                paths = [str(p) for p in case.test_paths]
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = features.load_dino(device)
            transform = ep.image_transform()
            for index in (0, len(paths) - 1):
                with Image.open(paths[index]) as handle:
                    tensor = transform(handle.convert("RGB"))
                array = (tensor.permute(1, 2, 0).numpy() * 255).round().astype(
                    np.uint8)
                fresh = features.extract_tokens(model, [array], device)[0].half().cpu().numpy()
                entry.setdefault("encoder_checks", []).append({
                    "index": index,
                    "max_abs_diff": float(np.abs(fresh - tokens[index]).max()),
                    "mean_abs_diff": float(np.abs(fresh - tokens[index]).mean()),
                })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--encoder-check", action="store_true")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = _real_class_counts()
    report = {
        "real_iad_classes": classes,
        "class_summary": {
            "total": len(classes),
            "ok_and_qs": sum(1 for row in classes if row["ok"] and row["qs"]),
            "both_at_least_300": sum(1 for row in classes
                                     if row["ok"] >= 300 and row["qs"] >= 300),
        },
        "split": _split_audit(),
        "caches": _cache_audit(args.encoder_check),
    }
    (out / "data_audit.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# Data audit", "",
             "Real-IAD classes: %d; OK+QS: %d; both >=300: %d; split failures: %d"
             % (len(classes), report["class_summary"]["ok_and_qs"],
                report["class_summary"]["both_at_least_300"],
                len(report["split"]["failures"]))]
    for entry in report["caches"]:
        lines.append("* %s/%s: %s" % (entry["dataset"], entry["category"],
                                      entry.get("status", "ok")))
    (out / "data_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
