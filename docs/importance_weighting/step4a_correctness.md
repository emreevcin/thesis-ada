# Step 4A — Formula and code correctness

> [!NOTE]
> **Step 4A Closure & Implementation Verification**
> - **Test Suite:** Verified with 31/31 unit and integration tests passing (`tests/test_weights.py`, `tests/test_weighted_loss.py`).
> - **Mathematical Identities Verified:**
>   - Exactly equal densities $p_T = p_S \implies w = 1.0$, $\alpha = \beta$, $\text{ESS} = N$, $\text{MIS split} = 1.0$.
>   - $\alpha_{\text{MIS}} = \alpha_{\text{split}}$ held to 12 decimal places.
>   - Weighted loss $\sum w_i \ell_i / n_{\text{batch}}$ and its gradient matched independent float64 calculations (tolerance $10^{-12}$).
>   - ResNet-18 SGD update steps matched hand-written reference SGD with momentum 0.9 and weight decay 0.0005.

5 November 2026. Ready for owner review. A failure here is an implementation error to fix, not a research finding.

Run with `python -m pytest tests`. Result: 31 passed, 0 failed (after the D-10 revision below). Each comparison uses an independent calculation that does not call the code under test, unless the table says otherwise.

| What was tested | Evidence | Test |
|---|---|---|
| Equal, IW, MIS and MIS split raw and final weights on the three-row worked example from the [validation plan](validation_plan.md#a-calculation-the-owner-can-reproduce) | IW [1, 4, 4]/3; MIS [0.3, 0.9, 1.8]; split [0.6, 0.6, 1.8]; α = 0.6; ESS 50/23 and 25/11 | `test_weights.py::test_three_row_fixture` |
| Which risk each formula targets, on an exact two-bin example | Random acquisition: Equal 0.65, IW 0.80, MIS 0.80 = target risk. Selective acquisition p_A = (0.9, 0.1): Equal 0.30, IW 0.45, MIS 0.369; the superseded acquired-density variant 0.10 | `test_two_bin_population_risks_random_acquisition`, `test_two_bin_population_risks_selective_acquisition` |
| MIS denominator (1−β)p_S + βp_T in log space | Correct under a 1e16 common offset and row reordering; zero-density cases defined or rejected | `test_mis_log_offset_and_row_order`, `test_mis_zero_density_cases` |
| **p_T = p_S ⇒ w_MIS = 1** | Raw log weight 0 and final weight 1 on every row (tolerance 1e-12) at B/N = 25/2025, 250/2250, 1/6 and 7/10, including log densities shifted by −10⁶ or +700. Consequently α = β, ESS/N = 1 and MIS split = 1. | `test_equal_densities_give_unit_mis_weights` |
| **α_MIS = α_split** | Equal to 12 decimals at 2000+25, 2000+250 and 40+3 rows. The split is constant within each group and has mean one. 200 further random cases also check w′_S = (1−α)/(1−β), w′_A = α/β, the raw bound w ≤ 1/β and split ESS ≥ MIS ESS. | `test_split_keeps_the_mis_acquired_share`, `test_random_mis_bound_split_formula_and_ess` |
| ESS = (Σw)²/Σw² and ESS share | Hand values 49/37 and 50/23; invariant to positive scaling; a single nonzero weight gives 1 | `test_step_diagnostics`, `test_row_order_scaling_and_empty_groups` |
| Weighted loss Σwᵢℓᵢ / n_batch and its gradient | Matches an independent float64 calculation (tolerance 1e-12) and FP32 (1e-5). Dividing by the batch weight sum instead is a negative control and differs. Shuffling keeps each weight with its image; misalignment is detected. | `test_weighted_loss.py` |
| Small SGD updates | Plain SGD worked step 1 → 0.43. Three steps with momentum 0.9 and weight decay 0.0005, including a step without acquired rows and a short final batch, match a hand-written optimiser. | `test_validation_plan_worked_step`, `test_three_step_update_trace` |
| **Runner weight path** (`make_weights`) | Each density is fitted on its intended rows after source-only PCA to 8 dimensions: p_S on source, p_T on the whole pool. No density is fitted on the acquired IDs. Each arm's ledger values equal the documented formula applied to those log densities. All arms have mean one; α_split = α_MIS. The density values do not change when a different pool subset is acquired. | `test_make_weights_matches_the_documented_formulas`, `test_mis_does_not_depend_on_which_pool_rows_were_acquired` |
| **Actual CNN training loop** (`trajectory`) | ResNet-18 on CPU, 130 rows giving a 128-row step and a 2-row step, with the real shuffling, crop/flip augmentation and frozen BatchNorm statistics. For each step, the logged rows, weight sum, ESS and loss match an independent recomputation (loss within 1e-5 relative). The saved model outputs after two steps equal those of a hand-written SGD with momentum and weight decay. BatchNorm buffers stay unchanged. | `test_logged_steps_and_parameters_match_independent_sgd` |
| The loop uses the supplied weights | Uniform weights give a different first update | `test_changing_weights_changes_the_update` |
| Zero-total-weight batch | The loop raises before the optimiser step. Only the earlier step is logged, and no later evaluation is written. | `test_zero_weight_batch_stops_before_the_optimiser_step` |

## Revision after D-10 (5 November 2026)

The owner identified that the MIS reference density had been fitted on the acquired batch. That misreads the platform formula, which uses all post-drift data ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)). The code now fits p_T on the whole pool:
- `src/weights.py`: `acquired_mis_weights` is renamed to `mis_weights(source, target, acquired_count)`. The formula and its tests are unchanged apart from the arguments.
- The runner's arms are renamed to equal / iw / mis / mis_split.
- The fixtures and estimand tests were updated.

The identities above (p_T = p_S ⇒ w = 1, and α_MIS = α_split) hold for the revised reference. The [pool-reference check](pool_reference_check.md) records the numerical comparison.

## Correction made during 4A

The first version of the uniform-weight control compared step losses and failed: 0.0003 against a 0.001 threshold. At initialisation every per-image loss is close to log 3, so mean-one weights barely change the step loss, although they change the gradient. The test now compares model outputs after the update, which is the intended property. The code under test was not changed.

## Limits

- The loop test runs on CPU. The GB10 runs use CUDA FP32 with TF32 disabled. That path is not compared numerically here.
- These tests establish that the code computes what the documents state. Whether the fitted densities are reliable (4B), which distribution each reference targets (4C), the data access and ID flow on real manifests (4D) and the observed weight concentration (4E) are separate checks.

## Decision required

No formula, loss, gradient or update mismatch was found. Proposed: close 4A and open 4B.
