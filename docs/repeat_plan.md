# Repeat plan for development selection and confirmation

7 November 2026. **Latest owner decisions ([D-21](decisions.md#d-21-final-experiment-scope-full-weighting-matrix-and-source-exposure-ablation-k0-10-20)).**
Establishes **5 independent confirmation repeats (`76960–76964`, $N=5, df=4, t_{0.975,4}=2.776$)** as the primary statistical standard, with a pre-specified expansion block of **3 additional repeats (`76965–76967`, $N=8, df=7, t_{0.975,7}=2.365$)** if time and compute permit before the 19 November 2026 deadline. Reserve seeds `76968–76969` remain strictly unused.

## Fixed counts and separation

| Stage | Repeats | Role |
|---|---:|---|
| Step 5 Equal recipe screen | 5 (6960–6964) | Select a separate update recipe per regime on development data (R13 target CE primary, accuracy secondary). Complete (774 trajectories audited; D-18). |
| Stage B acquisition screen | 5 paired development repeats (6960–6964) | Evaluate 10 acquisition methods across 7 budgets and 3 rhos (1,050 trajectories). Complete (D-19). Preserved as development evidence. |
| Main Confirmation Experiments (Stages 1–3) | **5 core confirmation repeats (76960–76964)**<br>*(Expansion: 76965–76967)* | Frozen methods, settings and contrasts (R13 target accuracy primary, CE alongside, paired 95% Student-$t$ intervals, $df=4, t_{0.975,4}=2.776$; pooled $N=8, df=7$ in expansion). Seeds 76968–76969 held in reserve; no official test leakage during training. |
| Density Sensitivity (Stage 5) | 5 confirmation repeats (76960–76964) | Compare PCA-8, Raw-512, and Direct Logistic density ratios under common controlled inputs; once-per-package feature cache. |

The ten development checkpoints `6960–6969` are **development** checkpoints.
The eight confirmation checkpoints `76960–76967` are trained on Mac MPS FP32 under the frozen Step 3 recipe (`source_recipe_audit.md`) with verified hashes and split manifests (`results/cifar_data_design/thesis/trial_7696*/split_ids.npz`).
Official-test evaluation is strictly two-stage: forward-only blind inference during training writes `test_inventory_logits_step_0512.npz`, and labels are revealed only during locked scoring by `scripts/confirmation/score_official_test.py`.

Separate repeats mean separate random split/training seeds, not ten independent
image datasets. The finite CIFAR inventory and official test can share image
IDs across repeats. Measure and report overlap; retain the historical test
exposure caveat already recorded in `carried_over.md` and the archive review.

## Paired reporting

Within a repeat and condition, compare methods using the same source checkpoint,
acquisition IDs, purchased-label budget, update recipe, batch/augmentation draws
and evaluation IDs. Use the R13 estimand for that condition.

For each contrast, report all repeat-level accuracy and target cross-entropy
(CE) differences, the mean and a two-sided **95% t interval across paired
repeats**. Accuracy differences are in percentage points. For an aggregate,
average the predeclared condition × budget cells within each repeat first;
compute its interval over repeats. Budgets, draws and milestones are not extra
independent repeats. Report condition/budget results beside aggregate results.

Fixed counts do not establish independence or guarantee exact interval coverage.
Development intervals describe selected, exploratory comparisons; selection can
make the chosen candidate look better than it generalises. Freeze methods and
settings before the ten-repeat confirmation. Do not extend n after seeing a
sign, an interval or a desired result. No adaptive add-until-precision rule remains.

## No universal practical margin

**1 pp is not a selection, safety, success or equivalence boundary.** Neither a
wide interval nor an interval including zero establishes equivalence. If a
practical-equivalence claim is needed, justify its bound scientifically for
that specific question and predeclare its test before the relevant outcomes;
no such bound is currently approved.

rho 0 still rests on 200 seen evaluation images per development repeat. Report
this precision limit without converting it into a noninferiority threshold.
Across the ten existing development splits the seen sets have a median overlap
of three images (maximum eight); this says nothing yet about overlap in the
unreserved confirmation repeats.

## Frozen model-selection rules (D-17)

Use the common development metrics in
[the density comparison](importance_weighting/density_variant_comparison.md)
and [the acquisition protocol](acquisition/rq1_rq2_protocol.md). Under owner
decision D-17, the primary criteria are frozen before any downstream CNN outcomes
are viewed:
- **Step 5 (update recipe selection per regime):** equal-cell mean R13 target
  cross-entropy (CE) is **primary**, with target accuracy secondary.
- **Stage B (within-family acquisition selection), P1 (RQ1 × RQ2) and P2 (512D):**
  equal-cell mean R13 target **accuracy** is **primary**, with target CE reported
  alongside (and breaking exact ties).
- **Density-candidate CNN comparison:** R13 target **CNN accuracy** is the
  **primary** performance metric, with target CE and label-free density
  reliability reported alongside. No candidate wins from AUC or ESS alone.
- **Numerical validity:** mandatory in every cell for a candidate `(LR, milestone)`.
  Late-step divergence of an LR does not automatically disqualify earlier valid
  milestone checkpoints of that LR.
- **No arbitrary 1 pp selection or equivalence margin** applies anywhere.

<details>
<summary>Superseded repeat-plan drafts — historical only; their margins and adaptive rules are withdrawn</summary>

# Repeat plan for the CNN experiments

5 November 2026. **Draft**, written before any Step 5 result is seen. Owner decisions are marked; the open questions at the end must be settled before the plan is final.

**Latest owner revision (5 November 2026): Step 5 uses five repeats (6960–6964),
both update regimes and the complete budget/drift grid. Stage B remains 630
trajectories and therefore three repeats for now.** This supersedes only the
earlier three-repeat Step 5 choice below. Critical-comparison repeat rules are
still drafts; five Step 5 repeats do not resolve them.

## Owner decisions

- The ten development source checkpoints (6960–6969) are trained. CNN experiments do **not** all move to ten repeats.
- The Step 5 recipe screen runs on **five repeats** (6960–6964); Stage B stays at **three repeats** (6960–6962), under the latest owner revision.
- Critical comparisons get **one planned precision assessment**, based on the variance of paired accuracy differences. Information may be shared between similar conditions, never pooled blindly across drifts and budgets.
- The number of extra repeats must not depend on the sign of an effect or on a desired result. The plan is fixed now, with **at most ten repeats**. Once the final number is set it is not increased after seeing results.
- **1 pp remains the practical decision margin.** There is no rule of adding repeats until the half-width reaches 1 pp. Unclear results are reported as unclear.
- The extra uncertainty at rho 0, from reusing the same 200 seen evaluation images, is stated separately.
- Standard 95% intervals are not claimed to keep nominal coverage after a data-dependent sample size.

## What counts as a critical comparison

1. **RQ1 × RQ2 (P1).** Paired arm contrasts MIS − Equal, IW − Equal, MIS split − Equal and MIS − MIS split, for each acquisition representative, drift condition and budget.
2. **The frozen density-variant comparison.** MIS (raw 512) − MIS (PCA 8), including its rho 0 safety check at every budget.

The Step 5 recipe screen and Stage B are selection steps. They stay at three repeats and do not enter this assessment.

## The single precision assessment

- **When.** Once, after the three-repeat pass of each critical comparison family is complete and before any interpretation of its results.
- **Quantity.** For every contrast c, the per-repeat paired difference d_rc of the R13 target score. Only deviations from each contrast's own mean are used: s² = Σ_c Σ_r (d_rc − mean_r(d_rc))² / Σ_c (n_c − 1). The means and their signs are not used.
- **Sharing strata.** Contrasts are pooled only within one drift condition **and** one budget band:
  - low: 25, 125, 250;
  - mid: 500, 1,000;
  - high: 1,500, 2,000, 2,500.

  Different drifts and bands are never pooled. rho 0 is always its own stratum (see below).
- **Projection.** For n ∈ {3, 5, 10}, the projected half-width is h(n) = t₀.₉₇₅,ₙ₋₁ · s / √n.
- **Choice, made once.**
  - Each stratum takes the smallest n in {3, 5, 10} with h(n) ≤ 1 pp. If even h(10) > 1 pp, it takes 10, and the stratum is labelled "not resolvable at the 1 pp margin".
  - To keep learning curves balanced, a drift condition uses the largest n among its bands, for every arm and acquisition method.
  - This one decision is written to `docs/decisions.md` and is final.
- **Why this is not "add until 1 pp".** The candidate sizes and the cap are fixed in advance, the decision is taken once, and the effect estimates play no part in it.

## Reporting

- Report the mean paired difference with a 95% t interval over repeats, the per-repeat values, and the chosen n with how it was set.
- State that n was chosen from the first three repeats' variance (an internal pilot). The intervals are therefore approximate; nominal coverage is not claimed.
- Results whose interval includes both 0 and ±1 pp are reported as unclear, not as a tie.

## rho 0: the 200 seen evaluation images

The rho 0 score uses only the 200 seen-type evaluation images of each repeat (40 per class).
- **Within a repeat** every arm, budget and acquisition method is scored on the same 200 images. Comparisons in one repeat therefore share their evaluation noise and are not independent.
- **Across repeats** the evaluation sets are nearly disjoint. Measured over the ten development splits: a median of 3 shared images between two repeats (max 8), and 1,861 distinct images across all ten. The between-repeat variance, and hence the t interval over repeats, does include evaluation sampling.
- The approximate single-repeat half-width at rho 0 is 2.7 pp, against 1.2–1.7 pp elsewhere (D-13). rho 0 results are reported with this caveat, and a rho 0 safety conclusion needs the larger n that the assessment will usually assign.
- A seen evaluation image of one split can sit in another split's pool (418 such cases summed over nine other splits for split 6960). The splits train separate models, so this is not leakage.

## Open questions raised before finalising (Claude, 5 November 2026)

1. **A fixed n would keep the intervals nominal.**
   - The rho 0 design calculation already implies about ten repeats. The single-repeat half-width is about 2.7 pp, i.e. σ ≈ 1.4 pp from evaluation sampling alone, so h(10) ≈ 2.26 × 1.4 / √10 ≈ 1.0 pp before model-to-model variance is added.
   - A data-dependent choice would most likely select 10 for rho 0 anyway, while costing nominal coverage.
   - Option: fix n = 10 for rho 0 strata now, and either fix n for the other strata now (e.g. 5) or keep the single assessment for them.
2. **Where the rho 0 reuse bites.** Across repeats the evaluation sets are nearly disjoint, so the t interval over repeats for a single contrast is valid. The dependence lies within a repeat: comparisons across budgets, arms or selectors share the same 200 images. A pattern that looks consistent across budgets can therefore be overstated. Reports should separate the two.
3. **Stage B with three repeats will likely select on noise.** Stage A shows family members select nearly the same images from 1,000 labels on, so any difference sits at low budgets, where noise is largest. Options:
   - make target cross-entropy the primary Stage B criterion, as in Step 5, with accuracy secondary;
   - or pre-name a default per family that wins any within-1 pp tie.
4. **Pooling different contrasts within a stratum.** MIS − Equal and IW − Equal can differ in variance; IW weights are more concentrated (4E). Use a per-contrast variance, or the largest contrast variance in the stratum, rather than one pooled value.
5. **"Narrow" versus R11.** With all eight budgets required, the Step 5 screen can only be narrowed in conditions and arms. Draft: rho 0 and rho 1, Equal and MIS (PCA 8), learning rates 0.0003 / 0.001 / 0.003, eight budgets, three repeats. That is about 288 trajectories, about 4 h on GB10.

## Proposed defensible framework (owner found the adaptive version hard to defend; for decision)

The problem is not reporting unclear results as unclear: that is a legitimate, pre-defined outcome. The problem is keeping a 1 pp decision margin without justifying a design that can resolve it, and without defining in advance when a result counts as unclear.

1. **Fix n a priori and drop the adaptive step.**
   - Critical comparisons (P1 and the density variant) use **10 repeats**. Justification: resource constraint plus accuracy (Lakens 2022, *Sample Size Justification*, Collabra: Psychology, doi:10.1525/collabra.33267). At rho 0, evaluation noise alone gives h(10) ≈ 1 pp.
   - Because n does not depend on the data, the 95% t intervals keep their nominal meaning.
   - Step 5 and Stage B are selection steps without inferential claims, and stay at 3 repeats.
2. **Three pre-defined outcomes per primary contrast** (Lakens, Scheel and Isager 2018, AMPPS, doi:10.1177/2515245918770963):
   - *difference*: the 95% interval excludes 0;
   - *practically equivalent*: the 90% interval (TOST, α = 0.05) lies within ±1 pp;
   - *inconclusive*: otherwise.
3. **Sensitivity.** Report the smallest effect detectable with 80% power at n = 10, from the design calculation now and from the observed variance afterwards.
4. **Justify the SESOI.** The archived MIS − Equal effects were 0.4–0.9 pp (TR-0083, subpopulation shift rho 1). With a 1 pp margin, effects of that size would be classed as not practically meaningful or inconclusive. Either defend 1 pp as the smallest difference that would change a practitioner's choice, or reconsider it. This is an owner and supervisor decision.
5. **Multiplicity.** Pre-name a few primary contrasts (e.g. MIS − Equal and MIS − MIS split per drift) and treat the rest as descriptive, or apply Holm within the primary family.

Approximate GB10 cost for P1 (Random + 2 representatives, 4 arms × 24 cells × 10 repeats ≈ 2,880 trajectories): about 12 h at 128 update steps or 40 h at 512.

</details>
