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
| Table 3 adapted rows, Tables 6/7/10/13; Figure 5 | `scripts/run_realiad.py` | `results/runs/main_realiad/` |
| Table 4 cross-dataset | `scripts/run_generic.py`, `scripts/run_manta.py` | `main_visa`, `main_mvtec`, `main_loco`, `main_manta` |
| Table 5, Figure 3 cross-defect | `scripts/run_defecttype.py` | `cross_defect/summary.json`, `records.json` |
| Table 8a q/floor grid | `scripts/run_ablation.py grid` | `ablation_grid/grid.json` |
| Table 8b fixed Top-m | `scripts/run_ablation.py topm` | `ablation_topm/topm.json` |
| section 5.5 floor ablation | `scripts/run_ablation.py floor` | `ablation_floor/floor.json` |
| section 5.5 granularity | `scripts/run_ablation.py granularity` | `ablation_granularity/granularity.json` |
| Table 9, Figure 4 ranking | `scripts/run_anchor.py` | `anchor_control/summary.json` |
| Table 11, Figure 6 2×2 + † | `scripts/run_ablation.py factorial` | `ablation_factorial/factorial.json` |
| Table 12 plug-in hosts | `scripts/run_plugin.py` | `plugin/summary.json` |
| Table 14 timing | `scripts/run_timing.py` | `timing/summary.json` |
| Table 15 robustness | `scripts/run_robustness.py` | `robustness/summary.json` |
| Table 16, MuSc reference | `scripts/run_crossview.py` | `crossview/summary.json` |
| Figure 9b pixel | `scripts/run_pixel.py` | `pixel/pixel_summary.json` |
| candidate-level AUROC, Tables 13/15 diagnostics, Figure 7, Figure 9a | `scripts/run_analysis.py` | `main_realiad/analysis/` |
| official baseline episode lists | `scripts/export_protocol.py` | manifest JSON/CSV |

Every run directory is created exclusively (`FileExistsError` if it exists), so a
partial rerun cannot silently mix two configurations.

## 4. Table payloads

`scripts/summarize_results.py` reads completed run directories and writes
`results/tables/table3.json` … `table16.json` plus `pixel.json`. It does not copy
manuscript numbers. Missing run directories produce `MISSING INPUT` for that
table.

Mapping:

| Table | Payload source |
|---|---|
| 3 | main summary + adapted baseline summary; official rows external |
| 4 | `main_visa`, `main_mvtec`, `main_loco`, `main_manta` summaries |
| 5 | `cross_defect/summary.json` |
| 6 | main summary `variants` |
| 7 | main summary `paired_vs_support` |
| 8 | `ablation_grid/grid.json`, `ablation_topm/topm.json` |
| 9 | `anchor_control/summary.json` |
| 10 | main summary `diagnostics` |
| 11 | `ablation_factorial/factorial.json` `effects` |
| 12 | `plugin/summary.json` |
| 13 | `analysis/newview.json`, `score_groups.json`, `candidates.json`, `failures.json`, `ecdf.json`, `operating_points.json` |
| 14 | `timing/summary.json` |
| 15 | `robustness/summary.json` |
| 16 | `crossview/summary.json` |
| pixel | `pixel/pixel_summary.json` |

## 5. Figures

| Figure | Script | Data |
|---|---|---|
| 1 framework | `scripts/figure/fig1_framework.py` | schematic |
| 2 SAF admission | `scripts/figure/fig2_admission.py` | schematic |
| 3 defect types | `scripts/figure/fig3_defect_type.py` | table5 |
| 4 ranking factors | `scripts/figure/fig4_mechanism.py` | table9 |
| 5 main comparison | `scripts/figure/fig5_comparison.py` | table3 |
| 6 2×2 interaction | `scripts/figure/fig6_interaction.py` | table11 |
| 7 ECDF | `scripts/figure/fig7_ecdf.py` | `analysis/ecdf_*.npz` |
| 8 case panels | `scripts/figure/fig8_cases.py` | raw images + main run |
| 9 operating points + pixel | `scripts/figure/fig9_metrics.py` | table13 + pixel |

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
  --shots 4`: `cond_topm`, `support`, `full_saf` and `global_topm` match the
  archived factorial CSV row; the random controls differ by the RNG sequence
  documented in the driver.
* Unit tests: 42 tests pass on CPU.

The following were not independently rerun in this environment because they need
long GPU runs, missing pixel masks, or external repositories:

* the full 18-class × 10-seed main run (only one class/seed was rerun);
* official PatchCore / SubspaceAD / MuSc rows;
* pixel-level metrics (the local Real-IAD copy has no masks);
* the full timing table (one class/seed is the intended invocation);
* all 12 MANTA classes and all cross-dataset classes (one leaf class was rerun).

The code for those experiments is present and syntax/import checked; the internal
release report records the same distinction.
