# Baselines

There are two different kinds of comparison in the manuscript. Do not mix them.

## 1. Adapted baselines (code shipped here)

`vcirsaf/engine/baselines.py` contains mechanism-level reimplementations of

| key | mechanism | status |
|---|---|---|
| `patchcore` | 3×3 local averaging, 1% greedy coreset, top-1% pooled distance | adapted |
| `anomalydino` | raw DINOv2 tokens, top-1% pooled distance | adapted (this is also the pure-support branch) |
| `subspacead` | PCA on support tokens, reconstruction residual, top-1% pooling | adapted |
| `fastref` | batch-refined normal prototype with anomaly suppression; `--fastref-mode per-query` adds a single-query reference path | adapted (batch-level) |
| `visionad` | support bank + horizontal-flip support augmentation only | inspired (no multi-layer fusion) |
| `dt20` | patch-level seed cleaning from [15]: drop the most suspicious 20%, coreset to an 8-image budget | adapted |
| `mrh` | image-level adaptation of [15]: drop the most suspicious 20% of panels, farthest-point sample a fixed budget, global bank | adapted |

All of them use the same episodes, support indices, DINOv2 ViT-S/14 features and
top-1% scorer as VCIR-SAF. They are **not** the authors' official code. The paper
labels them `(adapted)` and reports them in the same block as the pure-support
AnomalyDINO row. Two limitations are important for a formal SOTA comparison:

* the default FastRef path refines one prototype for the whole batch, matching
  the archived adapted row (0.7278 at 4-shot), not the original per-query
  refinement; `--fastref-mode per-query` runs the single-query variant
  (audiojack 4-shot: 0.6538 vs 0.6661 batch-refined);
* the VisionAD path retains only horizontal-flip support augmentation; it does
  not reproduce VisionAD's multi-layer feature fusion and should be called
  VisionAD-inspired, not an official reproduction.

DT20 uses the archived protocol: a uniform 10% candidate subsample with a
per-episode RNG, drop the most suspicious 20%, then a greedy coreset capped at
eight panels (8192 patches). MRH drops the top 20% of panels by support score,
takes a farthest-point sample of 12 (4-shot) or 8 (8-shot) panels, keeps one
global shared bank, and removes a selected query from its own bank.

```bash
python scripts/run_baselines.py \
    --seeds 20261041 20261042 20261043 20261044 20261045 \
            20261046 20261047 20261048 20261049 20261050 \
    --out results/runs/baselines
```

## 2. Official configurations (not redistributed)

The following rows of Table 3 came from the authors' repositories under their own
configurations. They are **cross-configuration references**, not paired runs on
this repository's features.

| Method | Backbone / input | Seeds | 4-shot | 8-shot | Official repository |
|---|---|---:|---:|---:|---|
| PatchCore | WRN-50 / 224 | 3 | 0.6061 | 0.6619 | <https://github.com/amazon-science/patchcore-inspection> |
| MuSc (zero-shot) | DINOv2-S / 518 | — | 0.7143 | 0.7143 | <https://github.com/xrli-U/MuSc> |
| SubspaceAD | DINOv2-L / 256 | 3 | 0.7146 | 0.7641 | <https://github.com/go-restream/SubspaceAD> |

Why the code is not vendored:

* PatchCore is Apache-2.0; redistribution would require carrying its notice and
  unmodified source. The official row is a reference number, not a component of
  VCIR-SAF, so the repository links to it instead.
* MuSc, SubspaceAD and the other comparison methods have their own licences and
  large training/evaluation harnesses. None of them is redistributed here.

Reproduction outline:

1. Install the official repository in its own environment and follow its README.
2. Build the Real-IAD-QS episode list with
   `scripts/export_protocol.py` (writes `support`, `test_normal` and `test_defect`
   paths plus the support indices for every class/shot/seed).
3. Adapt the official loader to that file list. Keep the official backbone,
   input size, coreset and scoring rule unchanged.
4. Average per-class AUROC over the same 18 classes. The paper uses three seeds
   for the official PatchCore and SubspaceAD rows and the zero-shot setting for
   MuSc.
5. Do not combine an official row with an adapted row in a paired confidence
   interval: the configurations differ.

The official MuSc result can also be imported into the cross-view control:

```bash
python scripts/run_crossview.py --musc-json /path/to/musc_per_class.json \
    --out results/runs/crossview
```

The expected JSON is `{class_name: {"A": auroc, "B": auroc}}`; it is stored as a
reference block and never merged into the VCIR-SAF records.
