# Label-shift pairs and no-update reference: official-test scoring record

12 November 2026. Owner instruction (same day): score the ten label-shift conditions outside the core if their runs are complete, and score the source-trained model f0 on the official test as the no-update reference, if it strengthens the thesis.

## 1. Ten label-shift conditions outside the core

- **Completion.** All 50 packages (5 seeds × {rare, common} × {2, 5} plus rare 10, each with its size-matched control) are done on the Mac mirror: 250 `complete.json` each, 12,500 trajectories, no `failure.json` anywhere in the mirror.
- **Assembly.** `scripts/confirmation/assemble_label_shift_scoring.py` is `assemble_core_scoring.py` with only the package list changed. Before any label was read it checked, for every package: 250 completions, test-logits SHA-256 equal to `complete.json`, parquet and source-manifest hashes, code tree `a7bdd2d1…`. One copy per package (no duplicates). Devices: GB10 2, rental 1 10, rental 2 10, rental 3 18, rental 4 8, Snake 2; each condition pair ran on one device.
- **Scoring.** The frozen `score_official_test.py` (`068dd9f6…`), `analyze_confirmation.py` (`0710ce22…`) and `budget_averaged_summary.py` (`23abd87b…`), unchanged. 5 valid pairs in every contrast, 0 failures.
- **Outputs.** `results/summary/confirmation_repaired/label_shift_official_test/` (tracked): contrasts, budget-averaged summaries, status, scoring plan, hashes.

## 2. No-update reference f0 on the official test

- **Script.** `scripts/confirmation/score_source_model_official_test.py`, 15 models (5 seeds × k = 0, 10, 20), Mac CPU, torch 2.11.
- **Checks before any label was read.** Checkpoint SHA-256 equal to the hash recorded by the update packages of that seed and level; f0's logits on the 200 seen diagnostic images reproduce the saved step-0 logits of the update run (max absolute difference 3.6e-5 to 5.7e-5, tolerance 1e-3).
- **Scoring.** Logits pass through the frozen function `score_test_logits_for_condition`; every condition at k = 0, ρ = 1 at k = 10 and 20 (105 rows).
- **Outputs.** `results/summary/confirmation_repaired/source_model_official_test/` (tracked) with logit hashes.

## 3. First observations (for the results chapter; not yet interpreted)

Accuracies are seed means in percent; gains are update minus f0, Equal weights, averaged over the budgets below the full pool.

| Condition | f0 | AO gain (range over functions) | SPA gain (range) |
|---|---|---|---|
| ρ = 0 | 93.4 | −1.2 to 0.0 | 0.7 to 1.1 |
| ρ = 0.6 | 79.6 | 5.0 to 5.8 | 5.1 to 6.6 |
| ρ = 1 | 70.4 | 15.5 to 16.5 | 14.3 to 15.7 |
| class-dependent | 79.5 | 6.4 to 8.5 | 7.1 to 8.7 |
| label swap | 76.4 (swapped types 4.7) | 4.5 to 10.0 | 3.2 to 4.4 |
| label shift, all 12 | 92.9–95.2 | −7.8 to +0.8 | 0.1 to 1.5 |

- At the smallest budget AO falls below f0 in every condition except ρ = 1 (−4 to −23 pp), whereas SPA stays above it.
- Under label shift the acquisition gains over Random are small (|gain| < 0.5 pp under SPA), and the AO−SPA gap grows with the class-size ratio, most strongly in the common conditions.
- The weighting contrasts are close to zero under label shift, except MIS − MIS split at common ratio 10 (+0.35 pp below the full pool).
- Source exposure raises f0 at ρ = 1 from 70.4 to 76.4 (k = 10) and 79.2 (k = 20).
