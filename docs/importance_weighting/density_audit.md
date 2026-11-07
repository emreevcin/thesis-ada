# Independent label-free density-ratio audit

> [!NOTE]
> **Audit Status & Empirical Findings (Governing Decisions [D-15](../decisions.md#d-15-reassess-the-density-choice-without-delaying-the-equal-screen) and [D-17](../decisions.md#d-17-frozen-selection-criteria-full-drift-coverage-confirmation-repeats-and-colab-compute-protocol))**
> - **Execution:** Completed across all **5 development repeats (`6960–6964`)** with 3,060 diagnostic records and zero failed fits.
> - **Direct Logistic Density-Ratio Performance:** Standardized logistic regression with inner CV regularization selection achieves **99.4% ESS under the null** (vs 95.6% for PCA-8 and 60.8% for Raw-512) while detecting strong drift ($\rho=1.0$) with aggressive focus ($\alpha/\beta = 4.96$ at $B=25$).
> - **Integration into Thesis Plan:** Direct logistic estimation (`mis_direct`, `mis_split_direct`) was integrated into the runner under D-17 and forms part of the Stage 5 targeted density remedies in [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).

5 November 2026. Owner requested PCA 8, raw 512 and direct density-ratio
estimation to be reassessed without assuming PCA 8 wins. No CNN was updated
in this audit and no class/evaluation/test label was read. It ran on CPU while
the separate CUDA implementation check and rehearsal proceeded.

## Matched design

Use the cached Mac MPS FP32 source-CNN features for development repeats 6960–6964 on
the 2,500-image main-design pools. Check two exact distributional nulls
(source halves and rho 0 pool halves), training source versus fresh rho 0,
and rho 0.6/1. Both null groups come from the same provenance; source versus
fresh rho 0 is separately reported because source training can change features.

Every estimator uses the **same stratified five outer folds**, with fold seeds
0 and 1. Every row is scored out of fold. PCA is fitted on that fold's source
training rows only. Scaling and hyperparameter selection for the direct
estimator are inside the outer training fold. No target class label enters
fitting or tuning.

- PCA 8: one diagonal Gaussian per domain, variance ridge .01.
- Raw 512: one Ledoit–Wolf Gaussian per domain.
- Direct ratio: a standardised linear logistic domain classifier. Its identity
  is `log(p_T/p_S) = domain_logit + log(n_S/n_T)`, using actual fold training
  counts. Inner stratified three-fold CV selects C by domain log loss.
  This is the discriminative density-ratio approach, not two fitted densities;
  see [Bickel et al. (2009)](https://jmlr.csail.mit.edu/papers/v10/bickel09a.html).

Both density estimators and the direct estimator yield log ratios. For each
Random acquired set, the same MIS formula is evaluated as
`r / ((1−beta)+beta*r)` on source and acquired rows, with actual counts and
global mean-one normalisation. No clipping. All eight main budgets are used
where the pool permits; null halves cannot supply 1,500–2,500 labels and are
not silently enlarged. Three acquisition draws remain nested within a repeat.
These diagnostic MIS weights do not add a CNN weighting arm.

## Grid boundary and the preserved initial result

The initial C grid [.01, .1, 1, 10] chose .01 in every outer fold. On the
null, this still gave only about 61% MIS ESS. This was an unresolved
regularisation boundary, not evidence against direct ratio estimation.
The second pass adds .0001 and .001; both passes and their code snapshots
are retained. The expanded grid keeps the Gaussian comparisons unchanged.
The expanded pass computes domain log loss directly from logits without
probability clipping, so raw-512's extreme scores remain visible.

Each pass has **1,836 diagnostic records and zero failed fits**. Runtime was
75.84 s initially and 69.90 s for the expanded pass, with one numerical-library
thread. Domain AUC/log loss is computed once per fit, even though the table
repeats it beside multiple budgets and draws. They are not independent records.

## Five-repeat expanded-grid results (6960–6964, D-17)

The five-repeat pass (`6960–6964`) has **3,060 diagnostic records and zero failed fits**
(runtime 136.40 s on Mac CPU after caching main-pool features for `6963` and `6964`).
Across all 8 budgets $B \in \{25, 125, 250, 500, 1000, 1500, 2000, 2500\}$, the density
ratio models $p_S$ and $p_T$ are pool-referenced and fitted once per outer fold. As budget
$B$ grows, count share $\beta = n_A / (n_S + n_A)$ increases from $0.012$ ($B=25$) to $0.556$
($B=2500$). In the MIS formula $w_i = \frac{p_T(x_i)}{(1-\beta)p_S(x_i) + \beta p_T(x_i)}$,
as $\beta$ increases, the denominator places greater weight on $p_T$, algebraically contracting
weights toward $1.0$ (when $\beta \to 1$, $w_i \to 1.0$). The observed rise in ESS is an empirical
property of this data setup across the studied budgets, not a general theoretical guarantee
of monotonicity under arbitrary shift.

### Full 8-budget learning curves: ESS Share (%) (Median [Min – Max])

| Condition | Estimator | B=25 | B=125 | B=250 | B=500 | B=1000 | B=1500 | B=2000 | B=2500 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **null_pool_halves** | PCA 8 | 94.9% [84.6–96.2] | 95.7% [89.3–96.7] | 96.4% [93.0–97.1] | 97.2% [95.5–97.8] | 98.1% [97.3–98.5] | — | — | — |
| | Raw 512 | 45.0% [43.1–46.3] | 47.6% [46.3–49.0] | 49.0% [47.3–49.9] | 49.9% [48.5–51.2] | 51.0% [50.3–52.9] | — | — | — |
| | Direct Logistic | **99.5%** [97.5–99.6] | **99.5%** [98.0–99.7] | **99.6%** [98.3–99.7] | **99.7%** [98.8–99.8] | **99.8%** [99.3–99.9] | — | — | — |
| **rho 0 (no shift)** | PCA 8 | 95.6% [93.1–98.5] | 95.9% [93.4–98.6] | 96.2% [93.9–98.8] | 96.7% [94.6–99.0] | 97.5% [95.8–99.3] | 98.0% [96.5–99.5] | 98.4% [97.0–99.6] | 98.6% [97.5–99.7] |
| | Raw 512 | 60.8% [58.7–62.5] | 64.5% [61.8–65.7] | 66.0% [62.8–67.2] | 67.2% [63.8–68.2] | 68.4% [65.6–69.5] | 68.9% [66.4–70.0] | 69.6% [66.9–70.7] | 69.6% [67.5–70.7] |
| | Direct Logistic | **99.4%** [99.2–99.5] | **99.4%** [99.3–99.6] | **99.5%** [99.4–99.6] | **99.6%** [99.5–99.7] | **99.7%** [99.7–99.8] | **99.8%** [99.7–99.8] | **99.8%** [99.8–99.9] | **99.9%** [99.8–99.9] |
| **rho 0.6 (mild)** | PCA 8 | 70.5% [63.0–73.2] | 72.6% [65.6–75.4] | 74.9% [68.2–77.5] | 78.4% [72.9–81.0] | 83.3% [78.7–85.5] | 86.5% [82.4–88.4] | 88.6% [85.2–90.3] | 90.0% [87.2–91.6] |
| | Raw 512 | 46.4% [43.7–47.5] | 49.4% [47.3–50.9] | 51.6% [49.8–53.0] | 54.7% [52.9–56.3] | 59.0% [57.2–61.1] | 62.0% [60.2–63.5] | 64.2% [62.2–65.4] | 65.7% [63.8–66.7] |
| | Direct Logistic | **74.1%** [69.4–79.0] | **75.5%** [71.7–80.6] | **77.8%** [74.8–82.5] | **81.9%** [78.9–85.2] | **87.2%** [84.8–89.3] | **90.3%** [88.5–91.7] | **92.3%** [91.0–93.4] | **93.8%** [92.7–94.6] |
| **rho 1 (strong)** | PCA 8 | 45.6% [38.5–53.4] | 49.4% [43.9–57.3] | 53.8% [49.1–61.2] | 60.8% [56.6–67.2] | 69.6% [66.1–75.0] | 75.4% [72.3–79.9] | 79.4% [76.6–83.2] | 82.2% [79.6–85.6] |
| | Raw 512 | 29.6% [28.8–33.0] | 33.5% [32.6–36.7] | 37.0% [35.7–40.0] | 42.8% [41.3–45.4] | 51.3% [48.9–53.3] | 57.3% [54.3–59.1] | 61.7% [58.1–63.2] | 65.3% [61.4–66.3] |
| | Direct Logistic | 18.7% [10.3–25.2] | 28.3% [22.4–33.1] | 36.6% [30.5–39.7] | 47.8% [41.7–49.9] | 60.9% [55.4–62.1] | 68.9% [64.3–69.8] | 74.3% [70.3–75.1] | 78.4% [74.7–79.0] |

*(Note: null_pool_halves has 1,250 rows total; budgets above 1,000 are structurally empty and not interpolated.)*

### Target Acquired Multiplier: $\alpha / \beta$ (Median [Min – Max])

| Condition | Estimator | B=25 | B=125 | B=250 | B=500 | B=1000 | B=1500 | B=2000 | B=2500 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **rho 0** | PCA 8 | 1.00 [0.93–1.14] | 1.00 [0.96–1.05] | 1.00 [0.98–1.04] | 1.00 [0.99–1.03] | 1.00 [0.99–1.01] | 1.00 [1.00–1.01] | 1.00 [1.00–1.01] | 1.00 [1.00–1.01] |
| | Raw 512 | 1.02 [0.62–1.30] | 1.01 [0.91–1.19] | 0.99 [0.91–1.05] | 1.00 [0.93–1.03] | 0.99 [0.96–1.01] | 0.99 [0.97–1.01] | 1.00 [0.98–1.01] | 1.00 [0.98–1.01] |
| | Direct Logistic | 1.00 [0.98–1.02] | 1.00 [0.98–1.01] | 1.00 [0.99–1.01] | 1.00 [0.99–1.01] | 1.00 [1.00–1.01] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] | 1.00 [1.00–1.00] |
| **rho 0.6** | PCA 8 | 1.37 [0.98–1.60] | 1.34 [1.21–1.43] | 1.30 [1.20–1.36] | 1.24 [1.16–1.28] | 1.16 [1.11–1.20] | 1.12 [1.09–1.15] | 1.09 [1.07–1.12] | 1.07 [1.06–1.09] |
| | Raw 512 | 1.60 [1.34–1.92] | 1.52 [1.40–1.62] | 1.45 [1.40–1.60] | 1.38 [1.33–1.47] | 1.29 [1.26–1.33] | 1.24 [1.22–1.27] | 1.20 [1.18–1.22] | 1.17 [1.16–1.19] |
| | Direct Logistic | 1.61 [1.36–2.15] | 1.50 [1.25–1.66] | 1.41 [1.22–1.49] | 1.28 [1.20–1.36] | 1.17 [1.13–1.21] | 1.12 [1.10–1.16] | 1.09 [1.08–1.11] | 1.07 [1.06–1.09] |
| **rho 1** | PCA 8 | 2.35 [1.35–3.27] | 1.85 [1.49–2.36] | 1.74 [1.44–2.04] | 1.58 [1.36–1.72] | 1.40 [1.25–1.45] | 1.30 [1.20–1.33] | 1.23 [1.15–1.26] | 1.19 [1.13–1.21] |
| | Raw 512 | 3.01 [2.52–3.23] | 2.69 [2.40–2.91] | 2.40 [2.22–2.54] | 2.10 [1.97–2.20] | 1.77 [1.68–1.81] | 1.59 [1.54–1.62] | 1.48 [1.44–1.50] | 1.40 [1.37–1.42] |
| | Direct Logistic | 4.96 [3.52–9.04] | 3.22 [2.84–4.44] | 2.59 [2.33–3.38] | 2.06 [1.96–2.42] | 1.62 [1.57–1.80] | 1.44 [1.40–1.55] | 1.33 [1.31–1.42] | 1.27 [1.25–1.33] |

### Top 1% Weight Share (%) (Median [Min – Max])

| Condition | Estimator | B=25 | B=125 | B=250 | B=500 | B=1000 | B=1500 | B=2000 | B=2500 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **rho 0** | PCA 8 | 1.4% [1.3–1.5] | 1.4% [1.3–1.5] | 1.4% [1.3–1.4] | 1.3% [1.3–1.4] | 1.3% [1.2–1.3] | 1.2% [1.2–1.2] | 1.2% [1.2–1.2] | 1.2% [1.1–1.2] |
| | Raw 512 | 1.7% [1.6–1.7] | 1.6% [1.6–1.6] | 1.5% [1.5–1.6] | 1.5% [1.5–1.6] | 1.5% [1.5–1.6] | 1.5% [1.5–1.6] | 1.5% [1.5–1.5] | 1.5% [1.5–1.5] |
| | Direct Logistic | 1.2% [1.2–1.3] | 1.2% [1.2–1.2] | 1.2% [1.1–1.2] | 1.2% [1.2–1.2] | 1.1% [1.1–1.2] | 1.1% [1.1–1.1] | 1.1% [1.1–1.1] | 1.1% [1.1–1.1] |
| **rho 0.6** | PCA 8 | 2.6% [2.4–3.1] | 2.5% [2.3–2.8] | 2.3% [2.1–2.5] | 2.1% [1.9–2.2] | 1.8% [1.7–1.9] | 1.6% [1.5–1.7] | 1.5% [1.5–1.6] | 1.4% [1.4–1.5] |
| | Raw 512 | 2.2% [2.1–2.3] | 2.0% [2.0–2.2] | 1.9% [1.9–2.0] | 1.9% [1.8–1.9] | 1.7% [1.7–1.8] | 1.6% [1.6–1.7] | 1.6% [1.6–1.6] | 1.5% [1.5–1.6] |
| | Direct Logistic | 3.8% [2.9–4.5] | 3.6% [2.7–4.1] | 3.2% [2.5–3.5] | 2.8% [2.2–3.0] | 2.2% [1.9–2.3] | 1.9% [1.7–2.0] | 1.7% [1.6–1.7] | 1.6% [1.5–1.6] |
| **rho 1** | PCA 8 | 5.2% [3.8–6.1] | 4.4% [3.3–4.8] | 3.6% [2.9–3.9] | 2.9% [2.5–3.1] | 2.2% [2.0–2.3] | 1.9% [1.8–1.9] | 1.7% [1.6–1.7] | 1.6% [1.5–1.6] |
| | Raw 512 | 3.4% [3.1–3.5] | 3.0% [2.7–3.1] | 2.7% [2.5–2.8] | 2.4% [2.2–2.5] | 2.0% [1.9–2.1] | 1.8% [1.7–1.9] | 1.6% [1.6–1.7] | 1.5% [1.5–1.7] |
| | Direct Logistic | 16.5% [11.9–23.0]| 9.8% [8.5–12.7] | 6.8% [6.2–7.8]  | 4.4% [4.2–4.8]  | 2.9% [2.8–3.0]  | 2.3% [2.2–2.3]  | 2.0% [1.9–2.0]  | 1.8% [1.8–1.8]  |

### Key findings across the full budget trajectory:
1. **Observed ESS rise across budgets:** In `rho_1`, Direct Logistic ESS share starts low at $B=25$ (18.7%) because high discrimination (AUC 0.827) under $\beta \approx 0.012$ heavily down-weights non-target source rows. As $B$ increases to 500 and 2500 ($\beta \approx 0.556$), the algebraic effect of $\beta$ in the MIS denominator contracts the weights, and ESS empirically increases to 47.8% ($B=500$) and 78.4% ($B=2500$), with top 1% weight share dropping from 16.5% to 1.8%.
2. **Direct Logistic null fidelity is near-perfect across all budgets:** In `null_pool_halves` and `rho_0`, Direct Logistic maintains 99.4%–99.9% ESS and $\alpha/\beta = 1.00$ uniformly across all budgets. PCA 8 achieves 94.9%–98.6%. Raw 512 suffers high sample variance (45.0%–69.6% ESS) even with zero drift.
3. **Preservation of Label-Free Finding:** These diagnostic curves do not declare a winner. CNN accuracy on held-out target data under paired update runs will determine whether Direct Logistic or PCA 8 provides better downstream adaptation.

### Preserved three-repeat expanded-grid results (6960–6962)

25 acquired labels. Medians over seeds/draws within each repeat, then median
of the three repeats. ESS is the share of the full source-plus-acquired set.

| Estimator | Pool-halves null AUC | Null ESS | rho 0 ESS | rho 0.6 AUC / ESS | rho 1 AUC / ESS |
|---|---:|---:|---:|---:|---:|
| PCA 8 diagonal | .492 | 93.1% | 98.2% | .636 / 73.1% | .715 / 46.5% |
| Raw 512 Ledoit–Wolf | .501 | 44.9% | 61.3% | .682 / 46.9% | .867 / 29.4% |
| Direct logistic ratio | .493 | 99.5% | 99.4% | .677 / 74.6% | .817 / 22.7% |

- **PCA 8 is not the only null-calibrated candidate once direct estimation is
  allowed.** The expanded direct estimator keeps weights nearer one under the
  null and detects more rho 1 separation. This warrants reassessment of the
  earlier density-only comparison, not an automatic primary-method change.
- The direct classifier selects C=.0001 under both nulls and rho 0, .001 at
  rho 0.6, and .01 at rho 1, consistently across outer folds. The null cells
  still sit at the expanded lower C boundary; stronger shrinkage could move
  their already near-unit weights even closer to one. The shifted cells are
  now inside the grid. Do not claim globally optimal regularisation.
- **At rho 1, better separation is not gentler weighting.** The direct
  estimator's 25-label ESS is 12.3–23.4% over repeats (median 22.7%), versus
  PCA 8's 45.6–53.2%. Its acquired share is about 5.07 times the count share,
  versus 1.69 for PCA 8 and 2.92 for raw 512. This remains an optimisation
  question, not an accuracy prediction.
- **Raw-512 ranking and calibration disagree.** Its rho 1 AUC is highest,
  but its held-out domain log loss is about 5.44 versus .512 for direct
  estimation and .637 for PCA 8. Its source raw-ratio means can be enormous
  even under the exact null (median about 4e94 for pool halves), revealing
  noisy tails. MIS remains finite because its denominator bounds raw weights.

## Limits and decision boundary

This is a linear direct estimator on frozen CNN features, not an exhaustive
search over direct ratio methods. Same folds do not imply identical model
capacity. Outer-fold PCA differs from the frozen reference's all-source PCA;
the comparison answers a common held-out diagnostic question, not an exact
replay of the in-sample R3 estimator. It also does not evaluate active-selection
bias or CNN accuracy. The three repeats share one image inventory.

**No reference is replaced here.** The Equal CNN screen is independent of
density choice and proceeds separately. PCA 8 remains the existing MIS
compatibility reference until the owner decides whether these diagnostics
justify a primary-estimator choice. D-16 now explicitly permits direct ratio
estimation as a candidate in the revised common comparison; its runner
integration still needs testing before launch. No automatic winner follows.

Known-answer tests verify the domain-prior correction direction and the exact
unit ratio for identical distributions with unequal domain counts.

[Five-repeat summary](../../results/summary/importance_weighting/density_audit/five_repeats/summary.csv) ·
[Five-repeat per-repeat table](../../results/summary/importance_weighting/density_audit/five_repeats/per_repeat.csv) ·
[Five-repeat metadata](../../results/summary/importance_weighting/density_audit/five_repeats/metadata.json) ·
[Three-repeat expanded per-repeat table](../../results/summary/importance_weighting/density_audit/expanded_regularisation/per_repeat.csv) ·
[Three-repeat expanded metadata](../../results/summary/importance_weighting/density_audit/expanded_regularisation/metadata.json) ·
[Initial-grid records](../../results/summary/importance_weighting/density_audit/records.csv).
Per-row log scores are under `results/importance_weighting/density_audit/` (ignored).
