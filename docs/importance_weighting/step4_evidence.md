# Step 4 implementation evidence

4 November 2026. Checks of the weight formulas, the loss path, access isolation
and ESS reporting, run in a Claude Cloud session on CPU. **Step 4 stays open.**
The CIFAR GMM check needs the frozen source checkpoints and the CIFAR parquet.
Neither is available in the cloud session: checkpoints and data are not
tracked, and the network policy refused `huggingface.co`,
`download.pytorch.org` and `www.cs.toronto.edu`. That check is ready to run on
the Mac (see [Run on the Mac](#run-on-the-mac)).

## How the checks were run

```bash
python -m unittest tests.test_weights tests.test_weighted_loss tests.test_access tests.test_gmm_stability -v
```

Result: 21 tests, all passed (54 s on 4 CPU cores, Python 3.13, NumPy 2.5.4,
PyTorch 2.15.0 CPU, scikit-learn 1.9.1). `tests/` has no `__init__.py`, so
`unittest discover` does not find the tests; name the modules as above.

Tolerances were fixed before running: float64 against exact values `rtol=0,
atol=1e-12`; FP32 against the float64 reference `rtol=1e-5, atol=1e-6`.

Each documented value was also recomputed with exact rational arithmetic
(`fractions.Fraction`) without importing `src/`, as an independent check of
the hand calculations (see the [appendix](#appendix-exact-recalculation)).

Negative controls: seven deliberate errors were inserted in a copy of the
code. Each makes at least one test fail.

| Mutation | Tests failing |
|---|---:|
| M1 loss divides by the batch weight sum instead of the batch row count | 4 |
| M2 MIS mixture coefficients swapped | 4 |
| M3 IW acquired raw weight 2 instead of 1 | 4 |
| M4 MIS split keeps the within-group MIS weights | 3 |
| M5 loss ignores the row weights | 5 |
| M6 ESS computed without squaring the weight total | 4 |
| M7 feature loader also reads a label column | 1 (error) |

## Evidence table

Status: PASS = expected and actual agree. FAIL = a check that should exist
fails or is absent where the plan requires it. BLOCKED = cannot run here.

| # | Check | Command or test | Expected | Actual | Status |
|---|---|---|---|---|---|
| 1.1 | Three-row fixture weights | `test_three_row_fixture` | IW final 3/7, 12/7, 6/7. MIS raw 1/3, 1, 2 and final 0.3, 0.9, 1.8. Split 0.6, 0.6, 1.8. α = 0.6. ESS 50/23 and 25/11 | Same values within 1e-12 | PASS |
| 1.2 | Full-update losses Σwℓ/N | `test_three_row_full_update_losses` (new) | Equal 2, IW 15/7, MIS 2.5, split 2.4 | Same | PASS |
| 1.3 | Two-bin population risks | `test_two_bin_population_risks` (new) | Equal 0.30, IW 0.45, MIS 0.10, target 0.80. IW with p_A in place of p_T gives 0.10 | Same | PASS |
| 1.4 | Normal-ratio fixture | `test_iw_gaussian_ratio` | log r = 0.5x − 0.125 at x = −3…3. Acquired raw 1 | Same | PASS |
| 1.5 | Numeric edge cases | `test_mis_log_offset_and_row_order`, `test_mis_zero_density_cases`, `test_iw_zero_pool_density_and_missing_source_support`, `test_fractional_and_boolean_counts_are_invalid` | Invariance to a common log shift down to −1e16 and to row order. p = 0 gives weight 0 or 1/β. Both densities zero, or p_S = 0 for IW, raises. Fractional or Boolean counts raise | Same | PASS |
| 1.6 | MIS bound, split formula, ESS order (200 random draws) | `test_random_mis_bound_split_formula_and_ess` (new) | raw ≤ 1/β. Split weights (1−α)/(1−β) and α/β. Split α = MIS α. Split ESS ≥ MIS ESS. Split ESS/N = [(1−α)²/(1−β)+α²/β]⁻¹ | Holds in all draws | PASS |
| 1.7 | Row order, scale, empty groups | `test_row_order_scaling_and_empty_groups` (new) | IW and split weights follow permuted rows. A joint log shift leaves IW unchanged. ESS is invariant to positive scaling. Empty groups raise | Same | PASS |
| 2.1 | GMM densities and weights on CIFAR development features at 25 and 125 labels: repeat stability, failed fits, α, ESS | `check_gmm_stability.py` on the Mac | Recorded per setting | Not run | **BLOCKED** (no checkpoints or CIFAR data in the cloud session) |
| 2.2 | GMM script bookkeeping on synthetic features | `tests.test_gmm_stability` (new) | MIS α = split α. Split ESS ≥ MIS ESS. MIS raw ≤ 1/β. One-component fits give rank correlation 1 across seeds. Step count ⌈N/128⌉ | Holds for all 216 rows | PASS (mechanics only) |
| 2.3 | GMM script end to end | Run on a fake parquet with random images and a random-initialised ResNet-18 | Writes `fits.csv`, `gmm_summary.csv` and `metadata.json`. Refuses a pool containing a development-evaluation ID | 3,240 rows in 67 s. Overlapping pool refused with `ValueError` | PASS (mechanics only, numbers meaningless) |
| 3.1 | Weight functions receive no labels | `test_weight_functions_take_no_labels` (new) | No label or class parameter | None | PASS |
| 3.2 | Feature extraction ignores label fields | `test_features_ignore_label_fields_and_reject_test_ids` (new) | Identical features with changed or absent label columns. Rows keep their ID order | Bitwise identical. Order matches within 1e-5 | PASS |
| 3.3 | Official-test IDs rejected by the feature loader | same test | The first official-test ID (= training parquet length) raises | Raises | PASS |
| 3.4 | Weighting inputs exclude test and evaluation IDs | `test_weighting_inputs_exclude_test_and_evaluation_ids` (new). Generator on a label table with the CIFAR-100 structure, trials 6960–6962 | Source and every update-development pool contain no official-test, development-evaluation, source-validation or target-development ID | None found | PASS for the generator logic. The real manifests need the parquet: rerun on the Mac |
| 3.5 | Weighting script checks pools against development evaluation | read `check_cifar_density.py` | Plan check 1: the loader rejects development-evaluation IDs | It checks pool–source overlap only and relies on the generator for evaluation overlap. The new script checks both | **FAIL** (gap in the existing probe script, results unaffected while manifests come from the verified generator) |
| 3.6 | Image ID to weight join | weight ledger (plan check 6) | One row per update image per arm, keyed by image ID | No ledger exists. Weights are positional arrays. Tests 1.7 and 4.3 confirm positional alignment only | **FAIL** (missing) |
| 4.1 | Worked optimiser step through the real loss | `test_validation_plan_worked_step` (new) | Step loss 2.85. Weight-sum rule 19/7 (negative control). Gradient 5.7. SGD at 0.1 moves θ from 1 to 0.43 | Same within 1e-12 | PASS |
| 4.2 | Loss and logit gradient against an independent calculation | `test_matches_independent_calculation_in_float64_and_fp32` (new) | Σwℓ/n and w(softmax − onehot)/n. Same-class rows with different weights. One zero weight | Within float64 and FP32 tolerances | PASS |
| 4.3 | Weights stay with their images after shuffling | `test_shuffled_batch_keeps_weights_with_their_images` (new) | Same loss after a joint permutation. A weights-only permutation changes the loss | Same; misalignment detected | PASS |
| 4.4 | Three-step trace with the candidate recipe | `test_three_step_update_trace` (new) | SGD, momentum 0.9, weight decay 0.0005. Batches: no acquired row, a dominant acquired row, a short final batch. Loss, gradient and parameters match a manual update. Step n, n_A, Σw, α_step, ESS_step = (2, 0, 1, 0, 2), (2, 1, 3.5, 5/7, 49/29), (1, 1, 0.5, 1, 1) | Same | PASS |
| 4.5 | Zero-total-weight optimiser batch | read `src/train.py` | Plan check 2: explicit tested policy | The loss returns 0 with zero gradient. Momentum and weight decay would still move the parameters. No policy exists | **FAIL** (missing) |
| 4.6 | Gradient accumulation and repeated exposures | — | Reconstruct coefficients if used | No update loop exists yet | N/A |
| 5.1 | Full, source, acquired and step ESS reported separately | [table below](#ess-reported-separately) | Exact values | Match | PASS (worked example) |
| 5.2 | Same report on CIFAR development weights | `check_gmm_stability.py` columns `*_ess_share`, `*_source_ess_share`, `*_acquired_ess_share`, `*_step_ess_share_min`, `*_step_ess_share_median`, `*_step_alpha_max` | Recorded per arm and setting | Not run | **BLOCKED** |
| 5.3 | Step ESS logged inside the CNN update loop | — | Per step: n, n_S, n_A, Σw, α_step, ESS_step | No CNN update loop exists yet | **FAIL** (missing, see plan suggestion 1) |

## ESS reported separately

Worked example (three rows, β = 1/3). Step 1 holds Source 1 and Acquired 1,
step 2 holds Source 2. Values from `weight_diagnostics`, checked against
exact fractions.

| Arm | Final weights | α | Full ESS (share) | Source ESS | Acquired ESS | Step 1 ESS / α_step | Step 2 ESS / α_step |
|---|---|---:|---:|---:|---:|---:|---:|
| Equal | 1, 1, 1 | 1/3 | 3 (1) | 2 | 1 | 2 / 0.5 | 1 / 0 |
| IW | 3/7, 12/7, 6/7 | 2/7 | 7/3 (7/9) | 225/153 | 1 | 1.8 / 2/3 | 1 / 0 |
| MIS | 0.3, 0.9, 1.8 | 0.6 | 50/23 (0.725) | 1.6 | 1 | 49/37 / 6/7 | 1 / 0 |
| MIS split | 0.6, 0.6, 1.8 | 0.6 | 25/11 (0.758) | 2 | 1 | 1.6 / 0.75 | 1 / 0 |

Batch composition at the development counts. The figures assume 2,000 source
rows, one shuffled pass and batch 128 (the source-recipe batch; the update
batch is a Step 5 choice). The values are exact hypergeometric results that
hold for every arm and do not depend on the densities:

| Acquired | β | Steps (last batch) | P(no acquired row in a batch of 128) | Expected steps without an acquired row | Mean acquired rows per full batch |
|---:|---:|---|---:|---:|---:|
| 25 | 1.23% | 16 (105) | 19.4% | 3.16 | 1.58 |
| 125 | 5.88% | 17 (77) | 0.03% | 0.01 | 7.53 |
| 250 | 11.1% | 18 (74) | 0.00% | 0.00 | 14.2 |

At 25 labels, a typical step contains one or two acquired images. Under MIS
split, each acquired image has weight α/β. With α = 12%, a full batch with
0, 1, 2 or 4 acquired images has a step share of 0%, 7.9%, 14.8% or 26.0%.
The full-update α describes the average, not the individual steps. Report
the step distribution in Step 5.

## Review of the existing code and documents

- `src/weights.py` and `src/train.py` implement the documented formulas: IW
  p_T/p_S with acquired raw weight 1, MIS p_A/[(1−β)p_S+βp_A] in log space,
  split with group means of the MIS weights (equal to (1−α)/(1−β) and α/β),
  Kish ESS, mean-one normalisation and the loss Σwℓ/n. All numerical
  statements in the validation plan, literature review and scope that I
  recomputed hold: three-row values, two-bin risks, 1/β = 81 at 25 labels,
  230 parameters for one full 20-dimensional component, the χ² form of the
  population share and the split ESS formula.
- The previous two-bin test checked only the MIS identity and asserted the
  constant `pool[1] == 0.8`. The new test checks all three risks.
- No multi-component GMM existed in the code. The synthetic and CIFAR density
  diagnostics fit one diagonal Gaussian per group. The new script covers
  K ∈ {1, 2, 4} with diagonal and full covariance.
- The CIFAR probe used 800 source rows to make disjoint cohorts, so its β
  differs from the update design. The new script fits p_S on all 2,000 source
  training rows and scores the actual update rows.
- **IW share confound.** After the global mean-one normalisation,
  α_IW = n_A / (Σ_S r̂ + n_A). It equals β only if the fitted source ratios
  average one. In-sample fits push p̂_S up on its own rows, which can pull
  the mean ratio below one and raise α_IW. The IW–Equal contrast can then mix
  a source reweighting effect with a share change. The script records
  `iw_alpha` and `iw_source_raw_mean`. Whether IW should keep the acquired
  share at β is a definition question for the owner. No change was made.
- `check_cifar_density.py` does not check pools against development-evaluation
  IDs (row 3.5). Adding the same one-line check would close the gap. It was
  not changed, to keep the documented probe as it ran.
- Generator, source-validation and plotting scripts belong to closed Steps 2
  and 3. I read them for the access paths only. The official-test boundary
  check, the pool–evaluation overlap check and the label-free feature path
  are as documented.

## Run on the Mac

The GMM check is the only Step 4 item that needs the checkpoints. Feature
extraction uses MPS, like the earlier probe. Fitting runs on the CPU. Expect
a few minutes per trial. Adjust the checkpoint path if the run folders are
named differently.

```bash
python -m unittest tests.test_weights tests.test_weighted_loss tests.test_access tests.test_gmm_stability
```

```bash
for pair in 01_6960 02_6961 03_6962; do
  trial=${pair#*_}
  python -m scripts.importance_weighting.check_gmm_stability \
    "$CIFAR_PARQUET_DIR/train-00000-of-00001.parquet" \
    "results/cifar_data_design/thesis/trial_$trial/split_ids.npz" \
    "results/cifar_data_design/thesis/trial_$trial/update_development_ids.npz" \
    "results/cifar_source_validation/learning_rate/source_split_$pair/lr_0.003/source_2000/best.pt" \
    --device mps
done
```

The script refuses inputs whose parquet hash, source IDs or pool–evaluation
separation disagree with the checkpoint run. It writes, per trial:

- `results/summary/importance_weighting/density_stability/trial_<id>/gmm_summary.csv`
  (tracked): failures, medians and ranges per pool, budget, dimension and mixture.
- `results/summary/importance_weighting/density_stability/trial_<id>/metadata.json`
  (tracked): feature, checkpoint and manifest hashes and the grid settings.
- `results/importance_weighting/density_stability/trial_<id>/fits.csv`
  (ignored): one row per draw and seed.

What to read first. In each summary row, compare the acquired in-sample and
held-out log likelihood (`acquired_fit_ll`, `acquired_held_out_ll`). Compare α
at ρ = 0 with β, the α range over draws and seeds, the rank correlation
across seeds, `acquired_min_occupancy`, `iw_alpha` against β and the minimum
step ESS. Convergence alone is not a quality check. Degenerate full-covariance
fits on 25 rows can converge because `reg_covar` keeps them positive definite.

## Suggested plan edits (for owner decision)

1. **Move the loop-dependent outputs to the first Step 5 run.** The weight
   ledger (3.6), per-step logging (5.3), the zero-weight policy (4.5) and
   repeated-exposure counting need the CNN update loop, and Step 5 builds
   it. Step 4 could close on the formula and loss tests, the access tests,
   the Mac GMM run and a recorded density-setting decision. The Step 5 loop
   would then be required to log the fields in row 4.4 and to export the
   ledger. This saves a separate integration pass.
2. **Zero-total-weight batch.** Proposed policy: raise an error, because no
   reference arm should produce an all-zero batch with finite GMM densities.
   The alternative is to skip and count the step. Either needs one test in the
   update loop.
3. **Declare the density-setting rule before reading the Mac output.**
   Proposal: among settings with no failed fit in any draw, prefer the
   smallest gap between in-sample and held-out acquired log likelihood at the
   smallest budget. Then require an α range across seeds narrower than the α
   difference between ρ = 0 and ρ = 1. If no setting passes at 25 labels,
   record the budget as unresolved for GMM MIS (validation plan, "What blocks
   approval").
4. **Small-budget step share.** Keep batch orders paired across arms. They
   are paired in the script. In Step 5, report the step-α distribution and
   the number of exposures of each acquired image alongside the update length.

## Hypotheses relevant to the thesis contribution (not added methods)

The [literature review](literature_review.md#decision-for-step-4) places the
defensible contribution in showing when a component fails and whether a
targeted change fixes it. The evidence so far points to one specific
candidate:

- **The small-budget MIS share is partly an estimation artefact.** In the
  synthetic null with identical distributions, the fitted-row share rose
  from 1.23% to 8.97% at 25 labels and 32 dimensions
  ([density null check](density_null_check.md)). In CIFAR features, the
  same-source control gave 12.3% on fitted rows and 2.4% on probes
  ([CIFAR probe](cifar_density_probe.md)). In the archive, the MIS − MIS split
  intervals include zero in 11 of 12 cells. Under full subpopulation shift
  both arms have positive mean differences from Equal at all three budgets,
  with intervals excluding zero at 175 labels
  ([matched-share check](archive_matched_share_check.md)). Together these
  suggest MIS helps mainly by raising α, and that at 25 labels part of that
  α comes from scoring the acquired density on its own fit rows. A shift
  signal would explain less of it.
  *Prediction for the Mac run:* the in-sample minus held-out acquired
  log-likelihood gap grows with dimension and components, shrinks at 125
  labels, and tracks α at ρ = 0.
  *What would rule it out:* α near β at ρ = 0 with a small gap in the
  selected setting.
  *Possible targeted change (needs approval, Step 6B):* score each acquired
  image with a density fitted without it (cross-fitting). The other option
  is the fixed-share control already listed in the literature review. Either
  would be compared with MIS split at the same budgets.
- **Step-level share noise at 25 labels** (table above). This is a candidate
  explanation for instability of concentrated arms. Check it in the Step 5
  logs before proposing any sampler change.

## Appendix: exact recalculation

```python
from fractions import Fraction as F
pS, pT, pA = [F(4, 10), F(2, 10), F(1, 10)], [F(2, 10), F(4, 10), F(3, 10)], [F(1, 10), F(2, 10), F(4, 10)]
loss, beta, N = [F(1), F(2), F(3)], F(1, 3), 3
norm = lambda w: [x * N / sum(w) for x in w]
iw = norm([pT[0] / pS[0], pT[1] / pS[1], F(1)])
mis = norm([a / ((1 - beta) * s + beta * a) for s, a in zip(pS, pA)])
alpha = mis[2] / sum(mis)
split = [(1 - alpha) / (1 - beta)] * 2 + [alpha / beta]
ess = lambda w: sum(w) ** 2 / sum(x * x for x in w)
L = lambda w: sum(x * l for x, l in zip(w, loss)) / N
print(*map(str, (iw, mis, split, alpha, ess(mis), ess(split), L([1] * 3), L(iw), L(mis), L(split))))
# IW 3/7, 12/7, 6/7 · MIS 3/10, 9/10, 9/5 · split 3/5, 3/5, 9/5 · α 3/5 · ESS 50/23, 25/11
# losses: Equal 2, IW 15/7, MIS 5/2, split 12/5
```
