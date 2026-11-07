# Results carried over from the archive

> [!NOTE]
> **Archival Provenance Ledger (Governed by AGENTS.md §6)**
> This ledger records all empirical results carried over from the exploratory archive (`~/Projects/active_learning_pipeline`).
> Every carried-over result was independently recomputed or hash-verified before use.
> None of these results serves as primary confirmatory evidence; all serve strictly as development, diagnostic, or design evidence under their original settings.

The archive is `~/Projects/active_learning_pipeline`. Each entry gives the source
files, the code or record that produced them, the check run here and the role
the result may play. None of these results is main evidence for the thesis
comparison. All are development or design evidence under their original settings.

| ID | Result | Source files | Check run here | Role and limits |
|---|---|---|---|---|
| C-01 | TR-0083: Mac FP32 CIFAR CNN comparison of Equal, IW, MIS and MIS split. Seven classes, 1,120 source images, 3,500-image pool, 1,400-image test, Random draw 0, budgets 35 / 175 / 700. | `reports/image/cnn_benchmark_0073/plain_iw_mac/<condition>/<trial>/random_0_<budget>_{B,plain_iw,platform,platform_share_matched}.csv`; record `notes/evidence/cifar_cnn_iw_mac_1104.md` | 5 November 2026: recomputed all 12 rows of the [matched-share table](importance_weighting/archive_matched_share_check.md). Means, 95% t intervals, acquired share and ESS match to the printed precision. Per-cell checks passed (finite, MPS, no mixed precision, equal steps / passes / LR / mechanism across arms, MIS and split shares within 1e-6): 720 of 720. | Development evidence only. Different task, a domain-classifier ratio and an update length chosen with test accuracy. Its images overlap the current official test inventory ([overlap check](importance_weighting/archive_matched_share_check.md#historical-test-inventory-overlap)). |
| C-02 | 0073 ladder split constructions (110 constructions). | `reports/image/cnn_benchmark_0073/ladder/*/*/construction.npz` | 4 November 2026: unique, pairwise-disjoint IDs and counts ([data audit](data_audit.md#checks-on-the-archived-splits)). | Historical. The five-class design replaces it. |
| C-03 | Archived 112 px source curves, ten trials at LR 0.003, and the resolution / rate pilot. | `reports/image/cnn_benchmark_0073/ladder/source_models_112/curves_*_base_112_0.003.json`; `reports/image/cnn_benchmark_0073/pilot/curves_*_{112,224}_{0.003,0.01}.json` | Read 4 November 2026 ([data audit](data_audit.md#cnn-source-and-test-sizes), [validation before freeze](cifar_data_design/validation_before_freeze.md)). | Motivated the candidate rate grid. The rate itself was chosen on new five-class runs (D-07). |
| C-04 | Single-trial test precision from the Mac 175-label prediction files. | `plain_iw_mac/{subpop_0.6,subpop_1.0}/696*/random_0_175_*.npz` | Recomputed 4 November 2026: median half-width 1.03–1.36 pp ([validation before freeze](cifar_data_design/validation_before_freeze.md)). | Design calculation for test size. Not a power analysis. |
| C-05 | Task-design pilot comparing three taxonomies. | `reports/image/task_design_0071/report.md` | Read 4 November 2026. | Background for the class choice. The five-class choice rests on D-03. |
| C-06 | Pinned DINOv2 CIFAR feature cache used for the class screen. | Path recorded in [screen_classes.py](../scripts/cifar_data_design/screen_classes.py) input | SHA-256 checked against its metadata by the script. | Frozen-feature diagnostic for class and fine-type geometry only. |
| C-07 | PACS 0079 manifest. | `image/pacs_protocol.py`, signature `a4ad70fff95fddae` | Rebuilt 4 November 2026; signature matches ([data audit](data_audit.md#checks-on-the-archived-splits)). | PACS audit only. Duplicate thresholds, cross-domain matches and image–feature alignment are unverified. |
| C-08 | Archived RQ1 mode interaction, seven-class ResNet-18 task. | `reports/image/cnn_benchmark_0073/ladder/*/*/*_{A,B}.csv`; `reports/image/analysis_0073/cnn/rq1_mode_interaction_accuracy.csv`; producer `image/analysis/analysis_0073.py`. | 5 November 2026: 13,200 unique finite scalar rows reconstruct all 66 interaction means and intervals to 7.11e-15 pp. Input hashes and checks in `results/summary/cifar_source_validation/archive_modes/`; [review](cifar_source_validation/archive_mode_interaction.md). No test predictions/images/labels loaded. | Development motivation only. A is FP32 and B BF16; steps/exposure differ and historical length selection used test accuracy. It is not a clean causal source-replay contrast and cannot set the new recipe. |

Add a row before using any further archive result.
