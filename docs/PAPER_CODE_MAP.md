# Paper-to-code map

This file maps every manuscript item to the code and output that produces it.
Line-level claims are intentionally avoided; use the function names.

## 1. Method

| Manuscript item | Code |
|---|---|
| frozen DINOv2 ViT-S/14, 448 input, 1024 tokens | `vcirsaf/data/features.py:load_dino`, `vcirsaf/cfg/protocol.py:transforms` |
| Eq. (1) support bank | `vcirsaf/models/saf.py:reference_bank`, `vcirsaf/engine/episode.py:load_support` |
| Eq. (2) global descriptor | `vcirsaf/models/saf.py:descriptors` |
| VCIR top-n retrieval and same-workpiece exclusion | `vcirsaf/models/saf.py:descriptor_neighbours` |
| Eq. (3)–(4) token distance / top-1% pooling | `vcirsaf/models/saf.py:token_distance`, `top_fraction_mean` |
| Eq. (5) support matching score | `vcirsaf/models/saf.py:support_scores`, `vcirsaf/engine/gate.py:top_mean` |
| Eq. (6) batch quantile + floor | `vcirsaf/models/saf.py:keep_neighbours`, `admission_mask` |
| Eq. (7) query-specific bank and score | `vcirsaf/models/saf.py:score_episode` |
| Eq. (8) rank mixing (mechanism control only) | `vcirsaf/models/fusion.py` |
| frozen constants and provenance | `vcirsaf/cfg/constants.py`, `configs/method/saf.yaml` |

The main driver implements the same rule with a cached per-neighbour distance
tensor: `vcirsaf/engine/gate.py:neighbour_tensor`, `min_over_slots`. This is an
optimisation, not a different scorer: the smoke run on `audiojack`, 4-shot, seed
20261041 reproduces the archived `score_support` and `score_saf` exactly (maximum
absolute difference 1.1e-16 in the archived episode JSON).

## 2. Data and split protocol

| Manuscript item | Code |
|---|---|
| 18 Real-IAD-QS classes | `vcirsaf/data/datasets.py:REAL_IAD_CATEGORIES`, `configs/datasets/realiad.yaml` |
| OK/QS labels from official JSON | `datasets._real_iad_pools` |
| CRC32 test seed, 300 + 300 draw | `datasets._real_iad_pools` |
| physical-sample-disjoint support pool | `datasets._real_iad_pools` (`v2-physical-disjoint`) |
| support seed + CRC32 modulo 1,000,000 | `datasets.support_indices`, `_category_offset` |
| 10 support seeds | `configs/datasets/realiad.yaml` |
| Real-IAD S#### exclusion | `models/saf.py:descriptor_neighbours` |
| MANTA 12 leaf classes, 5 views, sample-level AUROC | `vcirsaf/engine/manta.py` |
| VisA / MVTec / LOCO adapters | `datasets.pools` |
| mask path for pixel metrics | `vcirsaf/engine/pixel.py:_mask_index` |

Real-IAD-QS support selection is deterministic:
`default_rng(seed + crc32("realiad:<class>") % 1_000_000)` over the sorted,
test-disjoint train-normal pool. The test batch is independent of the support
seed.

## 3. Experiment entry points

| Paper item | Entry point | Output |
|---|---|---|
| Tables 3, 6, 7, 13, 14, 15; Figures 5, 7 | `scripts/run_realiad.py` | `results/runs/main_realiad/` |
| Table 4 cross-dataset | `scripts/run_generic.py`, `scripts/run_manta.py` | `main_visa`, `main_mvtec`, `main_loco`, `main_manta` |
| Table 5, Figure 3 cross-defect | `scripts/run_defecttype.py` | `cross_defect/summary.json`, `records.json` |
| Table 9a q/min-keep grid | `scripts/run_ablation.py grid` | `ablation_grid/grid.json` |
| Table 10 fixed Top-m | `scripts/run_ablation.py topm` | `ablation_topm/topm.json` |
| section 5.3.3 floor ablation | `scripts/run_ablation.py floor` | `ablation_floor/floor.json` |
| section 5.5.2 granularity | `scripts/run_ablation.py granularity` | `ablation_granularity/granularity.json` |
| Table 12, Figure 4 ranking | `scripts/run_anchor.py` | `anchor_control/summary.json` |
| Table 8, Figure 6 2×2 + † | `scripts/run_ablation.py factorial` | `ablation_factorial/factorial.json` |
| Table 11 plug-in hosts | `scripts/run_plugin.py` | `plugin/summary.json` |
| Table 17 timing | `scripts/run_timing.py` | `timing/summary.json` |
| Table 18 robustness | `scripts/run_robustness.py` | `robustness/summary.json` |
| Table 19, MuSc reference | `scripts/run_crossview.py` | `crossview/summary.json` |
| Table 16, Figure 9b pixel | `scripts/run_pixel.py` | `pixel/pixel_summary.json` |
| candidate-level AUROC, Tables 14/15/16 diagnostics, Figure 9a | `scripts/run_analysis.py` | `main_realiad/analysis/` |
| section 5.5.3 6+2 quota control | `scripts/run_intervention.py` | `intervention/summary.json` |
| data/cache audit | `scripts/audit_data.py` | `audit_data/data_audit.json` |
| official baseline episode lists | `scripts/export_protocol.py` | manifest JSON/CSV |

Every run directory is created exclusively (`FileExistsError` if it exists), so a
partial rerun cannot silently mix two configurations.

## 4. Table payloads

`scripts/summarize_results.py` reads completed run directories and writes
`results/tables/table1.json` … `table19.json`. It does not copy
manuscript numbers. Missing run directories produce `MISSING INPUT` for that
table.

Mapping:

| Table | Payload source |
|---|---|
| 1 | `protocol_tables()` (dataset scale) |
| 2 | `protocol_tables()` (Real-IAD-QS split rules) |
| 3 | main summary + adapted baseline summary; official rows external |
| 4 | `main_visa`, `main_mvtec`, `main_loco`, `main_manta` summaries |
| 5 | `cross_defect/summary.json` |
| 6 | main summary `variants` |
| 7 | `per_episode/*.json` — SAF minus each control, paired by category/seed |
| 8 | `ablation_factorial/factorial.json` `summary` + `effects` |
| 9 | `ablation_grid/grid.json` (q × m) |
| 10 | `ablation_grid/grid.json` + `ablation_topm/topm.json` |
| 11 | `plugin/summary.json` |
| 12 | `anchor_control/summary.json` |
| 13 | main `per_episode/*.json` diagnostics |
| 14 | `analysis/score_groups.json` |
| 15 | `analysis/newview.json` |
| 16 | main summary + `analysis/operating_points.json` + `pixel/pixel_summary.json` |
| 17 | `timing/summary.json` |
| 18 | `robustness/summary.json` |
| 19 | `crossview/summary.json` |

## 5. Figures

| Figure | Script | Data |
|---|---|---|
| 1 framework | `scripts/figure/fig1_framework.py` | schematic |
| 2 SAF admission | `scripts/figure/fig2_admission.py` | schematic |
| 3 defect types | `scripts/figure/fig3_defect_type.py` | table5 |
| 4 ranking factors | `scripts/figure/fig4_mechanism.py` | table12 + table13 |
| 5 main comparison | `scripts/figure/fig5_comparison.py` | table3 |
| 6 2×2 interaction | `scripts/figure/fig6_interaction.py` | table8 |
| 7 ECDF | `scripts/figure/fig7_ecdf.py` | `analysis/ecdf_*.npz` |
| 8 case panels | `scripts/figure/fig8_cases.py` | raw images + main run |
| 9 operating points + pixel | `scripts/figure/fig9_metrics.py` | table16 |

`scripts/reproduce_figures.py` renders 1–7 and 9; Figure 8 is separate because it
needs raw images and regenerates heat maps.

## 6. Statistics

| Manuscript item | Code |
|---|---|
| AUROC | `vcirsaf/evaluation/metrics.py:binary_auroc`, `logical_auroc` |
| AUPRC | `average_precision` |
| recall at fixed FPR | `recall_at_fpr` |
| category-cluster bootstrap, 4000 draws, seed 20261117 | `category_cluster_ci` |
| one-sided/two-sided sign tests | `vcirsaf/evaluation/statistics.py` |
| class-level wins | `paired` in `summarize_results.py`; `class_wins` in drivers |

## 7. What was verified in this release

Executed with the local Real-IAD-QS data, DINOv2 ViT-S/14 and the archived token
cache:

* `scripts/run_realiad.py --categories audiojack --seeds 20261041 --shots 4`:
  the per-episode support, SAF, kNN, union, similarity, density and random-same
  AUROCs match the archived episode JSON to floating-point precision.
* `scripts/run_manta.py --categories coffee_beans --seeds 20261031 --shots 4`:
  support 0.87255 and SAF 0.907175 match the archived MANTA row exactly; the
  support indices and views are `[75,147,388,404]` / `[0,3,4,0]`.
* `scripts/run_plugin.py --categories audiojack --seeds 20261041 --shots 4`
  PatchCore-style host: the support-coreset AUROC is within 1e-4 of the archived
  `plugin_patchcore_host_10seed_fast.json` row; the SAF branch is within 5e-4.
* `scripts/run_ablation.py factorial --categories audiojack --seeds 20261041
  --shots 4`: `cond_topm`, `support`, `full_saf`, `cond_random` match the
  archived factorial CSV row; `global_topm` differs by 1.3e-4.
* `scripts/run_defecttype.py --categories audiojack --subtypes ZW`: after the
  density-branch and subtype-sampling fixes, support/SAF are within 3e-4 of the
  archived row; the filtered density branch is now reported (raw `knn` is kept
  separately).
* `scripts/run_baselines.py`: SubspaceAD and MRH match the archived audiojack
  rows exactly; batch-refined FastRef matches its archived row; DT20 with the
  fixed 8-panel budget and seeded 10% subsample is within 4e-4.
* `scripts/run_intervention.py --categories audiojack --seeds 20261041
  --shots 4`: the 6+2 control runs and reports same/other-view anchored vs random
  gains; its random draw is not yet bit-identical to the archived E14 payload.
* Pixel rerun with the official 256×256 masks from the public Kaggle mirror
  `kienhan/real-iad-1024-private-shard-01..10` (only the 5,400 QS test masks downloaded): Pixel-AUROC support/SAF 0.9050/0.9607 (exact archived),
  corrected AUPRO support/SAF 0.8123/0.8870 (old 0.7862/0.8508), SAF−support
  +0.0747 [0.0408,0.1091], 16/18 classes.
* Unit tests: 48 tests pass on CPU; config validation: 5 datasets, 1 method,
  19 experiment recipes.

The following were not independently rerun in this environment because they need
long GPU runs, missing pixel masks, or external repositories:

* the full 18-class × 10-seed main run (only one class/seed was rerun);
* official PatchCore / SubspaceAD / MuSc rows;
* pixel-level metrics were rerun after obtaining masks; see the new Table 16;
* the full timing table (one class/seed is the intended invocation; the default
  encoder batch is now 1 to match the paper protocol);
* all 12 MANTA classes and all cross-dataset classes (one leaf class was rerun);
* all 360 episodes were not rerun; Tables 14/15 and the AUPRC/recall rows of
  Table 16 were recomputed from the archived per-query arrays and match the
  paper.

The code for those experiments is present and syntax/import checked; the internal
release report records the same distinction.
