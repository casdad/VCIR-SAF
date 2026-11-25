# VCIR-SAF

**Visual Context Informed Retrieval and Support-Anchored Filtering for Few-Shot
Industrial Anomaly Detection**

This repository is the reference implementation of the VCIR-SAF method described
in the accompanying third-draft manuscript (in preparation). The table/figure
map follows the third draft: 19 numbered tables and 9 figures. It is a training-free, batch-level
few-shot anomaly detector: it uses the unlabelled test batch to enlarge the normal
reference set, but admits a batch panel only after checking it against the
confirmed normal support images.

The repository contains code, configuration and tests only. It does **not**
contain datasets, model weights, cached features, checkpoints or experiment
outputs.

---

## 1. Method

For a query image `x_i` with `k = 4` or `8` normal support images:

1. **VCIR — visual-context retrieval.** Build a global descriptor for every panel
   (the L2-normalised mean of its L2-normalised DINOv2 patch tokens). Rank the
   batch by cosine similarity and keep the top `n = 40`. Panels from the query's
   own physical workpiece are excluded (Real-IAD `S####`, MANTA sample sheet).
2. **Support matching score.** Score every batch panel against the support bank
   with the same statistic used for detection: the mean of the largest 1% of the
   per-token minimum cosine distances.
3. **SAF — support-anchored filtering.** Keep candidates whose score is at or
   below the within-batch `q = 0.3` quantile. If fewer than `m = 8` remain, pad
   with the most regular candidates. The threshold is batch-relative; it is not
   an estimate of the defect ratio.
4. **Query-specific reference bank.** The reference set is the support bank plus
   the query's admitted panels. The query is scored with the unchanged top-1%
   pooled nearest-neighbour statistic.

There is no training, no fine-tuning, no query-level weight and no absolute
threshold. The frozen constants are defined once in
`vcirsaf/cfg/constants.py`; `configs/method/saf.yaml` is a mirror and is rejected
if it drifts.

---

## 2. Repository layout

```text
VCIR-SAF/
├── vcirsaf/
│   ├── cfg/          paths, constants, protocol, YAML validation
│   ├── data/         dataset adapters, DINOv2 extractor, token caches
│   ├── models/       SAF admission rule, rank helpers
│   ├── evaluation/   AUROC/AUPRC/recall, cluster bootstrap, sign tests
│   ├── engine/       one driver per experiment family
│   └── utils/        JSON helpers
├── configs/
│   ├── datasets/     class lists, seeds, shots
│   ├── method/       frozen method constants
│   └── experiments/  one recipe per paper experiment
├── scripts/          command-line entry points and table/figure builders
│   └── figure/       one script per paper figure
├── tests/            CPU tests for the method, protocol and statistics
├── requirements.txt
├── LICENSE
└── README.md
```

No code imports anything from the original research tree. Every path is resolved
from `VCIR_DATA_ROOT`, `VCIR_WEIGHTS_ROOT` and `VCIR_RUNS_ROOT`.

---

## 3. Environment

The reference environment is Python 3.10, PyTorch 2.5.1 with CUDA 12.1 and a
single 12 GB GPU. CPU-only use is supported for the tests, table summarisation
and figure rendering; the experiment drivers need CUDA for the reported
throughput and float16 token distances.

```bash
conda create -n vcirsaf python=3.10 -y
conda activate vcirsaf
python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

For a CPU-only installation, install the CPU wheels of PyTorch and omit the CUDA
index URL. The method itself runs on CPU, but the archived scores were produced
with a float16 CUDA matmul and may differ in the last decimal on CPU.

---

## 4. Data

The release does not redistribute any dataset. Download each dataset from its
official source and accept its licence:

| Dataset | Official source |
|---|---|
| Real-IAD / Real-IAD-QS | <https://github.com/Tencent/Real-IAD> |
| MVTec AD | <https://www.mvtec.com/company/research/datasets/mvtec-ad> |
| MVTec LOCO | <https://www.mvtec.com/company/research/datasets/mvtec-loco> |
| VisA | <https://github.com/amazon-science/spot-diff> |
| MANTA-Tiny | the release accompanying the MANTA CVPR 2025 paper |

Set the roots:

```bash
export VCIR_DATA_ROOT=/path/to/datasets
export VCIR_WEIGHTS_ROOT=/path/to/weights
export VCIR_RUNS_ROOT=/path/to/results        # optional
```

Expected layout:

```text
$VCIR_DATA_ROOT/
├── real_iad/
│   ├── extracted/Real-IAD/<class>/{OK,NG}/S####/*.jpg
│   └── jsons/realiad_jsons/<class>.json
├── mvtec_ad/<class>/{train/good,test/...,ground_truth/...}
├── mvtec_loco_anomaly_detection/<class>/{train,test}/...
├── visa/
│   ├── <class>/Data/Images/...
│   └── split_csv/2cls_fewshot.csv
└── manta_tiny/extracted/<domain>/<class>/{train,test}/...
```

Run `python scripts/check_data_layout.py` to verify the structure before the
first experiment.

### Real-IAD-QS protocol

The 18 evaluation classes, the 300 + 300 balanced test batch, the CRC32 seed
derivation, the physical-sample-disjoint support split and the 10 support seeds
are implemented in `vcirsaf/data/datasets.py`; the exact rules are listed in
Table 2 of the manuscript and in `docs/PAPER_CODE_MAP.md`.

The five excluded classes (`end_cap`, `rolled_strip_base`, `switch`,
`terminalblock`, `transistor1`) are not part of the 18-class set. They were used
only in the PatchCore-style host auxiliary run.

---

## 5. DINOv2 weights

VCIR-SAF uses the frozen DINOv2 ViT-S/14 backbone:

```bash
git clone https://github.com/facebookresearch/dinov2.git $VCIR_DINO_REPO
wget https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth \
    -O $VCIR_WEIGHTS_ROOT/dinov2_vits14_pretrain.pth
export VCIR_DINO_REPO=/path/to/dinov2
export VCIR_DINO_WEIGHTS=/path/to/dinov2_vits14_pretrain.pth
```

The input recipe is short edge 512, centre crop 448, 32×32 = 1024 patch tokens.
Features are cached as `[N, 1024, 384]` float16 under `VCIR_TOKENS_ROOT` when
that variable is set; otherwise under `$VCIR_RUNS_ROOT/tokens_<dataset>`.

---

## 6. Main experiment

Real-IAD-QS, 18 classes, 4/8 shots, 10 support seeds:

```bash
python scripts/run_realiad.py \
    --seeds 20261041 20261042 20261043 20261044 20261045 \
            20261046 20261047 20261048 20261049 20261050 \
    --shots 4 8 --out results/runs/main_realiad
```

Outputs:

```text
results/runs/main_realiad/
├── per_episode/<class>_<shot>_<seed>.json
├── per_query/<class>_<shot>_<seed>.npz
├── summary.json
└── logs/run.log
```

A single class/seed is a useful smoke test:

```bash
python scripts/run_realiad.py --categories audiojack \
    --seeds 20261041 --shots 4 --out results/runs/smoke
```

---

## 7. Cross-dataset and cross-defect experiments

```bash
# VisA, MVTec AD, MVTec LOCO (10 seeds 20261031-20261040)
python scripts/run_generic.py --dataset VisA  --seeds 20261031 20261032 20261033 20261034 20261035 20261036 20261037 20261038 20261039 20261040 --out results/runs/main_visa
python scripts/run_generic.py --dataset MVTec --seeds 20261031 20261032 20261033 20261034 20261035 20261036 20261037 20261038 20261039 20261040 --out results/runs/main_mvtec
python scripts/run_generic.py --dataset LOCO  --seeds 20261031 20261032 20261033 20261034 20261035 20261036 20261037 20261038 20261039 20261040 --out results/runs/main_loco

# MANTA-Tiny, 12 leaf classes, sample-level AUROC
python scripts/run_manta.py --seeds 20261031 20261032 20261033 20261034 20261035 20261036 20261037 20261038 20261039 20261040 --out results/runs/main_manta

# Cross-defect types: QS replaced by ZW / HS / BX / mixed
python scripts/run_defecttype.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/cross_defect
```

MVTec AD is the reported negative control: its single-view support already
covers the test appearance, so the gain is not expected there.

---

## 8. Ablations and mechanism experiments

```bash
# q x min-keep grid (Table 9a)
python scripts/run_ablation.py grid --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/ablation_grid

# fixed Top-m budgets (Table 10)
python scripts/run_ablation.py topm --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/ablation_topm

# quantile only / floor only / both (section 5.3.3)
python scripts/run_ablation.py floor --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/ablation_floor

# 2x2 pool x rule factorial, including the query-wise † controls (Table 8, Figure 6)
python scripts/run_ablation.py factorial --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/ablation_factorial

# fixed-bank-size ranking sweep (Table 12, Figure 4)
python scripts/run_anchor.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/anchor_control
```

`scripts/run_ablation.py` also provides `granularity` (image-level vs patch-level
admission, section 5.5). All subcommands accept `--categories` and a subset of
seeds for smoke tests.

---

## 9. Baselines and plug-in hosts

`vcirsaf/engine/baselines.py` implements **adapted** versions of PatchCore,
AnomalyDINO, SubspaceAD, FastRef and VisionAD, plus the DT20 patch-level seed
cleaning of [15] and the MRH image-level adaptation. They share the support sets,
test batch, DINOv2 features and scorer with the method, so the comparison is
paired. They are not the authors' official code and are labelled `(adapted)` in
the manuscript.

```bash
python scripts/run_baselines.py --seeds 20261041 20261042 20261043 --out results/runs/baselines
```

The official PatchCore, SubspaceAD and MuSc rows of Table 3 were produced by
running the authors' repositories under their own configurations. Those
repositories are not redistributed here; see `baselines/README.md` for the exact
official links, configurations and the reason the numbers are reported as
cross-configuration references. `scripts/export_protocol.py` writes the exact
episode lists (paths, labels, support indices) that an external loader needs.

SAF can also be used as the bank-construction step of a host detector:

```bash
python scripts/run_plugin.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/plugin
```

Hosts: PatchCore-style (3×3 local averaging, 1% coreset) and AnomalyDINO-style
(raw tokens, top-1% pooling). Both use per-query admitted banks; the reported
size effect is `random - host` and the filter effect is `SAF - random`.

---

## 10. Robustness and cross-view controls

```bash
# batch size N in {50,150,600} and defect ratio in {1,5,10,25,50}% at N=300
python scripts/run_robustness.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/robustness

# A/B cross-view repeated-defect control (Table 19)
python scripts/run_crossview.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --out results/runs/crossview
```

The robustness driver re-runs the whole pipeline on every sub-batch; it does not
subsample scores computed on the full 600-panel batch. The cross-view driver keeps
the 128 evaluation queries identical between A and B and changes only the 64
filler panels.

The official MuSc row of Table 19 is zero-shot and external. If you have its
per-class results, pass `--musc-json <file>` to `run_crossview.py`; the driver will
include them as a reference row and will not reimplement MuSc.

---

## 11. Pixel-level localisation and timing

```bash
python scripts/run_pixel.py --seeds 20261041 20261042 20261043 20261044 20261045 20261046 20261047 20261048 20261049 20261050 --shots 4 --out results/runs/pixel

python scripts/run_timing.py --category audiojack --seed 20261041 --repeats 3 --out results/runs/timing
```

The pixel driver reports Pixel-AUROC and per-region overlap (AUPRO, FPR ≤ 0.30)
for the AnomalyDINO-style support branch, VCIR-SAF and the PatchCore-style host.
With archived token and support caches, add `--no-encoder` to skip loading DINOv2
and use the cached features only. AUPRO is integrated on FPR ≤ 0.30 with linear
interpolation of the 0 and 0.30 endpoints.
Masks come from the official Real-IAD JSON `mask_path` fields; a panel without a
mask entry is treated as all-normal.

The timing driver starts from the raw images on disk and ends at the 600 image
scores. It reports end-to-end ms/query, the non-encoding stage, and
`torch.cuda.max_memory_allocated` including the resident model.

---

## 12. Post-hoc analyses

```bash
python scripts/run_analysis.py --run results/runs/main_realiad
```

This writes under `results/runs/main_realiad/analysis/`:

| file | paper item |
|---|---|
| `candidates.json` | candidate-level AUROC inside each query's pool (section 5.5.2) |
| `newview.json` | new-view hit/miss mean score shifts (Table 15) |
| `score_groups.json` | Table 14 high-score vs rest shifts |
| `failures.json` | episodes/classes below pure support (section 5.6.1) |
| `ecdf.json`, `ecdf_4.npz`, `ecdf_8.npz` | Figure 7 score distributions |
| `operating_points.json` | AUPRC and recall@FPR (Table 16, Figure 9a) |

The offline 6-normal/2-defect quota control is separate because it uses labels
only for the analysis quota:

```bash
python scripts/run_intervention.py --out results/runs/intervention
```

Data and cache integrity can be checked without training:

```bash
python scripts/audit_data.py --out results/audit_data --encoder-check
```

---

## 13. Tables and figures

Assemble the table payloads from completed runs:

```bash
python scripts/summarize_results.py --out results/tables
```

The script writes `table1.json` ... `table19.json`. A table whose
run directory is absent is reported as `MISSING INPUT`; no number is copied from
the manuscript. The official external baseline rows are not generated by this
script and remain documented in `baselines/README.md`.

| Payload | Paper table |
|---|---|
| `table1.json` | dataset scale |
| `table2.json` | Real-IAD-QS split rules |
| `table3.json` | comparison with representative methods |
| `table4.json` | cross-dataset |
| `table5.json` | cross-defect types |
| `table6.json` | library composition |
| `table7.json` | paired gains vs each control |
| `table8.json` | retrieval × filter 2×2 |
| `table9.json` | q/min-keep grid |
| `table10.json` | quantile vs fixed-budget across datasets |
| `table11.json` | plug-in hosts |
| `table12.json` | fixed-budget ranking |
| `table13.json` | admitted-library composition |
| `table14.json` | score groups |
| `table15.json` | new-view hit/miss |
| `table16.json` | image-level detection and pixel localisation |
| `table17.json` | timing and peak memory |
| `table18.json` | batch size / defect ratio |
| `table19.json` | cross-view A/B control |

Render the figures:

```bash
python scripts/reproduce_figures.py --tables results/tables --out results/figures
python scripts/figure/fig8_cases.py --run results/runs/main_realiad \
    --category usb --shot 4 --seed 20261041 --out results/figures
```

Figure 8 needs the raw images, DINOv2 weights and a completed main run; it is
kept separate because it is a qualitative panel, not a table-derived plot.

---

## 14. Tests

```bash
pytest tests -q
```

The suite is CPU-only and covers:

* the admission rule: batch quantile, floor padding, support-union bank, empty
  neighbourhood, masked slots, fixed Top-m;
* candidate retrieval and same-workpiece exclusion;
* AUROC/AUPRC/recall@FPR, category-cluster bootstrap and sign tests;
* dataset split helpers, physical sample IDs and token-cache rebasing;
* experiment protocol contracts: 12 MANTA leaf classes, sample-level MANTA
  scores, N=300 ratio sweep, A/B construction, PatchCore local averaging;
* config validation and the frozen-constant registry.

The tests do not need a dataset or a GPU. Smoke runs on a real class are shown in
`docs/PAPER_CODE_MAP.md`.

---

## 15. Seeds and determinism

* Real-IAD-QS support seeds: `20261041`–`20261050` (10).
* MANTA-Tiny, VisA, MVTec AD and MVTec LOCO: `20261031`–`20261040` (10).
* Real-IAD-QS test batch: one fixed 300 + 300 draw per class, independent of the
  support seed.
* The Real-IAD support pool is filtered so no support image shares an `S####`
  physical sample with any test panel.
* `protocol.seed_all` fixes Python, NumPy and torch RNGs and disables TF32 and
  cuDNN benchmarking.

Different GPUs or PyTorch/CUDA builds may change the last decimal through
float16 matmul ordering. The method and table code use the same protocol, but the
release does not claim bit-identical results across hardware.

---

## 16. Limitations

These are properties of the method, not defects of the code:

* The method needs a batch. At N=50 it is worse than pure support; at N=150 the
  95% CI crosses zero.
* On single-view, support-saturated data (MVTec AD) it does not improve.
* Classes whose support branch is weak (e.g. `toy`, `toy_brick` on Real-IAD) can
  lose AUROC.
* Increasing the bank can also lower defect responses; see the `toy` example.
* The method is not a single-image online detector.

---

## 17. Third-party code and licences

* **DINOv2** (<https://github.com/facebookresearch/dinov2>) is Apache-2.0. Its
  source and weights are not redistributed; install them as in section 5.
* **PatchCore** (<https://github.com/amazon-science/patchcore-inspection>) is
  Apache-2.0. The official row in Table 3 is an external run; no PatchCore source
  is vendored here.
* **MuSc** (<https://github.com/xrli-U/MuSc>), **SubspaceAD** and the other
  comparison methods remain under their own licences. They are not redistributed.
* Adapted baseline implementations in `vcirsaf/engine/baselines.py` are this
  project's code, not the authors' official implementations.

See `baselines/README.md` and `THIRD_PARTY_NOTICES.md` for details.

---

## 18. Licence

The code in this repository is released under the MIT License; see `LICENSE`.
Datasets and model weights remain under their original licences and are not
covered by this repository's licence.

This manuscript has not been published. No journal name, DOI or acceptance claim
is made here.
