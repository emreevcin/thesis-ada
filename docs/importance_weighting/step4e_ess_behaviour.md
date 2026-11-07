# Step 4E — ESS and weight behaviour

> [!NOTE]
> **Key Empirical Findings on Weight Dynamics & Effective Sample Size**
> - **Source-Group Concentration:** Under covariate shift ($\rho=1.0$), MIS weight concentration resides overwhelmingly within the source group (downweighting source samples far from the target), while the acquired group's ESS remains high (66–91%).
> - **Exposure at Small Budgets:** In batches of 128 rows with $B=25$ acquired labels, approximately 20% of minibatches contain zero acquired images ($[1 - 25/2025]^{128} \approx 0.20$), proving that acquired signal arrives intermittently in ~4 out of 5 steps.
> - **Numerical Safety:** In 1,674 simulated trajectories $\times$ 512 optimizer steps (over 850,000 steps), zero batches had total weight 0.

5 November 2026. Ready for owner review. Weight diagnostics only: no CNN was updated.

> **Terms.** The budget is the number of labelled pool images added to the update. The densities are always p_S (2,000 source rows) and p_T (whole pool), as in D-10 and D-11.

## Design

[check_ess_behaviour.py](../../scripts/importance_weighting/check_ess_behaviour.py) computes ESS = (Σw)²/Σw² (Kish 1965) separately from the density ratio, at three levels:
- **Full update:** the final mean-one weights of all update rows.
- **Group:** the source rows alone and the acquired rows alone.
- **Optimiser step:** the FP32 weights entering each of 512 steps, in the runner's own batch order (seed trial + 95000, batch 128). The acquired weight share α is recorded per step.

Coverage:
- six arms: Equal, IW, MIS, MIS split (PCA 8) and MIS, MIS split (raw 512, cross-fitted);
- repeats 1–3; rho 0, 0.6 and 1; budgets 25, 250, 1,000 and 2,000;
- all ten Stage A acquisition methods.

This gives 1,674 records. The runner records the same quantities: per-step ESS and α in `steps.jsonl`, and full and group ESS in `complete.json`. The group ESS was added in 4E and is tested end to end.

## Evidence

**1. Numerical safety.**
- None of the 1,674 × 512 simulated steps has zero total weight.
- FP32 and float64 ESS differ by at most 2.6 × 10⁻⁸.

**2. Full-update and group ESS** (Random acquisition; median of repeats).

| Condition | Labels | IW | MIS (PCA 8) | MIS source group | MIS acquired group | MIS split | MIS (raw 512) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source vs rho 0 pool | 25 | 97.9% | 97.9% | 97.9% | 98.3% | 100% | 43.9% |
| rho 1 | 25 | 44.7% | 45.4% | 45.4% | 66.5% | 98.6% | 24.4% |
| rho 1 | 250 | 47.1% | 53.9% | 51.9% | 77.3% | 95.0% | 32.2% |
| rho 1 | 1,000 | 53.8% | 69.1% | 62.8% | 87.5% | 94.7% | 47.3% |
| rho 1 | 2,000 | 60.4% | 78.8% | 69.4% | 91.2% | 96.0% | 57.3% |

- **Under drift, MIS's concentration sits in the source group.**
  - IW's source-group ESS stays at 44% at every budget: its source weights p_T/p_S do not depend on β.
  - MIS's source-group ESS rises from 45% to 69%: the mixture denominator (1−β)p_S + βp_T tempers the source weights as β grows.
- **MIS split** has uniform weights within each group by construction. Its global ESS stays at 93–100% with PCA 8.
- **Raw 512 MIS** concentrates weights even without constructed shift (44–53%), repeating the 4B null finding.

![Full and group ESS](../../figures/importance_weighting/ess_behaviour/full_and_group_ess.png)

*Rows: full-update, source-group and acquired-group ESS share. Columns: condition. Colour: arm. Solid: PCA-8 density. Dashed: raw-512 cross-fitted density. Random acquisition. Line: median over repeats; band: range.*

**3. Optimiser steps** (Random acquisition).
- **Step ESS tracks the full-update ESS.** The median step ESS is within about 1 pp of the full-update value. The 5th percentile is a few points lower, e.g. MIS at rho 1 and 25 labels: 41% against 45%. Shuffled batches do not create concentration beyond the full update.
- **At 25 labels, 20% of steps contain no acquired image, in every arm.** This follows from 25 acquired rows among 2,025 in batches of 128: (1 − 25/2,025)^128 ≈ 0.20. The acquired signal reaches the model in about four of five steps.
- The step α averages to the full-update α. At 25 labels its standard deviation is 1.0–3.5 pp and its maximum 5–20%.
- From 250 labels every step contains acquired rows.
- **Exposure, relevant to Step 5.** 512 steps of 128 rows over 2,025 rows are about 32 passes. Each of the 25 acquired images is seen about 32 times.

![Step behaviour](../../figures/importance_weighting/ess_behaviour/step_behaviour.png)

*Rows: 5th-percentile step ESS, mean and maximum step α, and the share of steps with no acquired row. Same encoding as above.*

**4. Dependence on the acquisition function** (MIS, PCA 8).
- **The global ESS barely depends on the selector.** At rho 1 and 25 labels it is 44.5–45.5% for all ten methods, because it is dominated by the source weights.
- **The acquired group depends strongly on the selector.** At rho 1 and 25 labels:

  | Selector | α/β | Acquired-group ESS |
  |---|---:|---:|
  | Least confidence, entropy | 3.6–3.7 | 86–91% |
  | Random | 2.0 | 67% |
  | k-center | 0.7–0.9 | 40–57% |

- k-center collects low-p_T outliers. MIS gives them weight below their count share, and unevenly. This is the selection-dependent behaviour anticipated in 4C.

![Acquisition dependence](../../figures/importance_weighting/ess_behaviour/acquisition_dependence.png)

*Rows: α/β, acquired-group ESS and full-update ESS of MIS (PCA 8). Columns: 25 and 250 labels. Methods grouped by family; colour: condition.*

## Interpretation and limits

- ESS measures how concentrated the weights are, not whether they help the CNN. Low ESS under drift is partly the intended correction (4B: it also appears with exact densities under a real shift).
- The step-level picture is set by the batch size and the budget, not by the arm. Every arm shares the 20% of no-acquired steps at 25 labels.
- Thresholds are not set here. `validation_plan.md` asks for practical thresholds to be defined on development data before confirmation. Proposal: set them after the Step 5 / 6A runs, where ESS can be related to update failure or harm. Until then, report the monitoring fields below.

## Decision required

1. Adopt these **monitoring fields** for every update run, all already recorded by the runner:
   - full-update ESS and α;
   - source- and acquired-group ESS;
   - top-1% weight share;
   - per-step ESS (report the 5th percentile);
   - per-step α (report the maximum);
   - the share of steps without acquired rows.
2. Defer ESS thresholds until CNN development evidence exists; ESS alone does not approve or reject a run.
3. Carry to Step 5: at 25 labels and 512 steps, each acquired image is seen about 32 times and 20% of steps carry no acquired row. The update-length choice should be judged with this exposure in mind.

Close 4E and prepare 4F (decision report).
