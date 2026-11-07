# Step 4 weight validation

> [!NOTE]
> **Step 4 Execution & Closure Record (Governing Decisions [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool) and [D-11](../decisions.md#d-11-reference-density-setting-conditional))**
> - **Execution:** All proposed checks in this plan were implemented, tested, and unconditionally validated across [4A](step4a_correctness.md), [4B](step4b_density_reliability.md), [4C](step4c_reference_targets.md), [4D](step4d_implementation_check.md), [4E](step4e_ess_behaviour.md), and closed in the [4F Decision Report](step4f_decision_report.md).
> - **Core Reference Standard ([Decision D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)):** Formally proved that MIS reference density $p_T$ must be fitted on the whole unlabelled target pool ($N_P=2,500$), eliminating the catastrophic in-sample collapse of the superseded acquired-batch density.
> - **Operational Reference ([Decision D-11](../decisions.md#d-11-reference-density-setting-conditional)):** Adopted PCA-8 diagonal Gaussian ($p_S$ on source training, $p_T$ on target pool) as the primary operational reference density.

Here $p_T$ denotes the density of the full unlabelled pool and $p_A$ the sampling density of the acquired rows. The MIS reference fits only $p_S$ and $p_T$ ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)),
as in the [scope's MIS reference](../scope.md#mis-reference).

## Weighting estimand and assumptions

Record two objectives for each comparison. The **training estimand**
describes the risk the weighted loss approximates under stated assumptions.
The **evaluation estimand** describes performance on the held-out target
population for that drift condition. Use the same evaluation IDs and metric
for every arm within a condition. Record whether the metric uses target
class proportions or gives each class equal weight.

Let $R_D$ be expected loss under distribution $D$ for a fixed model.
The expressions below describe population objectives with exact densities
and no additional weight transformation.

| Arm | Training objective and conditions for interpretation |
|---|---|
| Equal | $(1-\beta)R_S+\beta R_A$. This is the risk of the source and acquired mixture. The actual count share $\beta$ determines the contribution of each group. |
| Source IW | $(1-\beta)R_T+\beta R_A$ if source covers the target in the weighting feature space and the expected loss conditional on those features agrees between source and target. Only the source term is corrected. The acquired term retains the selection distribution. |
| MIS reference | $R_T$ if source covers the pool, the acquired rows are drawn from $p_T$ (Random acquisition), and the expected loss conditional on the features agrees between source and pool. Use $p_T$ in the numerator and $(1-\beta)p_S+\beta p_T$ in the denominator. For selective acquisition $p_A\ne p_T$, and the training risk is only an approximation to $R_T$. |
| MIS split | $(1-\alpha)\bar L_S+\alpha\bar L_A$ on the observed data, with $\alpha$ taken from the final MIS weights. This is the group-uniform control for the MIS share. Its population interpretation is a mixture of the two group risks for a given share. |

The CNN sees images while the densities use fixed features. A shared label
rule on images alone does not establish equality of expected loss conditional
on the features. Inspect held-out overlap, pool versus acquisition coverage
and fitted-ratio stability on development data. Record support gaps and
label-rule changes by drift. A GMM can give positive scores in regions with
few or no observed source examples. A label-blind score or high ESS cannot
establish a risk identity. Scope conclusions to the empirical comparison
when the assumptions are doubtful. Record any clipping or other transform
that changes the weighting objective. See the [literature review](literature_review.md#four-reference-arms).

For deterministic top-k, items outside the selected subset have zero
inclusion probability under the fixed design. The acquired rows then do
not follow $p_T$, and the MIS denominator mis-states their sampling
density. Neither the pool density nor a density fitted on the selected
images establishes that the selected labels represent the full pool, or
enables inverse-probability correction on its own. An earlier version fitted
the reference on the acquired batch; see the [pool-reference check](pool_reference_check.md)
for why that variant fails at 25 images.

Add a two-bin test with source and target-pool probabilities $(0.5,0.5)$
and $(0.2,0.8)$. Set $\beta=0.5$ and use a fixed loss of zero in the first
bin and one in the second. The target risk is 0.80.
- **Random acquisition** ($p_A=p_T$): exact weighting gives 0.65 for Equal, 0.80 for Source IW and 0.80 for MIS.
- **Selective acquisition** ($p_A=(0.9,0.1)$): Equal 0.30, Source IW 0.45, MIS $0.3\times16/13=0.369$. The superseded acquired-density variant gives 0.10, which is $R_A$.

The test checks which risk each formula produces even when the densities
and arithmetic are exact.

## Checks and evidence

| Check | How to run it | Evidence the owner can verify |
|---|---|---|
| 1. Data access | Give the weighting stage only ID-keyed features from the frozen source CNN. Use one common extraction procedure with the model in evaluation mode. Fit the source density on source training features and the target density on unlabelled pool features. Do not fit a density on the selected IDs alone. Test that the loader rejects official-test and development-evaluation IDs. Run it with target label fields absent and with changed dummy label fields at the input boundary. Freeze acquisition IDs before labels are available. | For each fit, show the role, image count, manifest and checkpoint hashes. Show that the weighting inputs and outputs stay identical when dummy labels change. The selection and weighting path cannot read target labels. |
| 2. Known answers and numeric edge cases | Run the three-row example below against the actual weighting functions. Add equal densities, zero acquired density, large negative log densities and a constant shift to all log densities. Check invariance to row reordering and joint scaling of densities. An empty group, a row with an undefined ratio, or a zero-total-weight optimiser batch must have an explicit, tested policy. | Expected and actual values side by side. Use float64 for the independent calculation. Fix the test tolerance before running, including a separate tolerance for FP32 integration. |
| 3. GMM fit and ratio quality | On frozen development features, compare a small set of feature dimensions, component counts and covariance structures. If using PCA or scaling, fit one shared transform on permitted features and record its fit IDs. Refit across seeds and data subsets at the intended smallest label counts. Where sample sizes support it, score held-out rows from the distribution the model claims to fit. Use the same feature dimension for likelihood comparisons. Use stability of the final weights and held-out coverage to compare dimensions. | For each fit show sample size, dimension, components, covariance type and regularisation, convergence, component occupancy and fit failures. Compare held-out log likelihood where available, ratio tails, rank stability, acquired share and ESS across refits. If a split leaves too few acquired images, show the limitation and use repeated development draws to assess stability. A fallback needs its own explicit method label. |
| 4. IW and MIS distribution mapping | Label the three densities separately. Use $p_T/p_S$ on source rows and raw unit weights on acquired rows for IW. Use $p_T/[(1-\beta)p_S+\beta p_T]$ on both groups for MIS, with $\beta=n_A/(n_S+n_A)$ from unique update IDs. Compute the mixture in log space. Check that the runner fits $p_T$ on the pool, not on the acquired rows, and that MIS does not change when a different subset of the pool is acquired. Check the raw MIS bound $1/\beta$. | Show which fit supplied each density, the two group counts, both formula outputs and a contrast with the intentional density swap. For IW, show low source support and extreme ratios separately. |
| 5. MIS split and ESS | Calculate $\alpha$ from the final MIS weights and reproduce it with constant weights within each group. Calculate $ESS=(\sum w)^2/\sum w^2$ directly from final weights, independently of the density code. Check equal weights, one nonzero weight and invariance to positive rescaling. At the same group totals, split ESS must be at least MIS ESS up to numerical tolerance. | Show count share $\beta$, final weight share $\alpha$, ESS and ESS divided by sample count. A high ESS measures low weight concentration. Check target coverage separately. |
| 6. Weight ledger | Export one row per update image per arm, joined by image ID. Record source or acquired membership, relevant log densities, raw and final weights, and any clipping or normalisation. Record split, selected IDs, checkpoint, fit and code versions once per run. Independently recompute the aggregate values from the exported rows. | Trace one source and one acquired image from ID to final weight. Counts, totals, $\alpha$ and ESS must reproduce the summary. Mark an unused density as such. |
| 7. Loss and optimiser-step trace | Use a small CPU integration check through the same loss path intended for the CNN. Recompute the loss, gradient and one parameter change independently. Include batches with no acquired image, with a dominant acquired image and with a short final batch. Verify the weights align with the actual batch IDs after shuffling. Count repeated exposures if the sampler emits them. If a step accumulates several mini-batches, reconstruct the coefficients from their actual loss reductions. | Show the example IDs and effective coefficients, loss denominator, gradient and parameter change. For each optimiser step, save the number of examples, source and acquired counts, sum of coefficients, $\alpha_{\rm step}$, $ESS_{\rm step}$ and $ESS_{\rm step}/n_{\rm step}$. Keep the full-update and step summaries separate. |
| 8. Coverage and review by condition | On development data, compare Random and one active selection at the same absolute budget. Hold checkpoint and acquired IDs fixed across weighting arms within each comparison. Use the supported development sizes and start with the smallest intended budget and a larger reference. Use split metadata only in the audit to examine fine-type coverage, and show full and step concentration by condition. | Show target-pool and acquired coverage, raw and final weight distributions, missing acquired groups, step concentration and failed fits. Use a histogram or quantiles to show low-ESS steps and steps with no acquired row. Keep selection, fit stability and CNN performance as separate questions. |

## A calculation the owner can reproduce

Use three synthetic rows. These densities are given values, independent
of the GMM fitting code. Both source rows and the acquired row use
the same feature space. Set $\beta=1/3$. IW and MIS use the same $p_T$.

| Row | $p_S$ | $p_T$ | Per-image loss | IW raw | IW final | MIS raw | MIS final | MIS split final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Source 1 | 0.4 | 0.1 | 1 | 0.25 | $1/3$ | $1/3$ | 0.3 | 0.6 |
| Source 2 | 0.2 | 0.2 | 2 | 1 | $4/3$ | 1 | 0.9 | 0.6 |
| Acquired 1 | 0.1 | 0.4 | 3 | 1 | $4/3$ | 2 | 1.8 | 1.8 |

Normalise final weights to mean one across the full update. For MIS,
the final weights sum to 3. The acquired share is $1.8/3=0.6$.
MIS ESS is $50/23$ and split ESS is $25/11$. The full-data losses are
2 for equal, $7/3$ for IW, 2.5 for MIS and 2.4 for MIS split.

For one step with Source 1 and Acquired 1, the proposed loss rule for
uniform mini-batch sampling is $\sum_i w_i\ell_i/n_{\rm step}$,
using the globally normalised weights. The step loss is 2.85. Dividing
by the sum of the step weights instead gives $19/7$ and changes the
gradient scale. Use this as a negative control. The step ESS is $49/37$
out of 2 and the acquired step share is $6/7$. In a scalar toy model
with the two losses defined as $\theta^2$ and $3\theta^2$, the gradient
at $\theta=1$ is 5.7. Plain SGD with a fixture learning rate of 0.1
updates the parameter to 0.43. These are test values only. Step 5 chooses
the CNN update recipe.

Add a second formula fixture with fixed normal densities $p_S=N(0,1)$
and $p_T=N(0.5,1)$. The exact log ratio is $0.5x-0.125$. Compare
pointwise at several $x$ values. Use separately fitted densities to
measure estimation error. Their agreement depends on the sample size
and fit, so report it as a diagnostic. Report the empirical mean of
raw source IW as a diagnostic as well.

## Independent review

[Claude Cloud's review](https://claude.ai/code/session_018MM6k1JjhbhhpYBN6xmx1y?from=cli&m=0)
used a short protocol description. It supplied the analytic normal-ratio
fixture, feature-cache hash check and extra loss-path counterexamples.
Include these checks in the implementation review.

- Hash the features used by each fit and record the shared feature
  transform. Check a shuffled batch so row position alone cannot match
  losses to weights. Use a fixture with different weights for two
  examples of the same class to detect accidental class weighting.
  Verify that the default uniform sampler does not also use the loss weights.
- Add low quantiles of step ESS, the share held by the top 1% of weights
  and the full raw-versus-final ESS comparison. For an overlap diagnostic,
  compare target scores with the distribution of held-out source scores.
  Call the result a low-source-density fraction. An estimated density
  score alone cannot establish mathematical absence of support.
- A global normalisation preserves equal acquired weights in the IW arm.
  The raw acquired value must be one. The final acquired value may be a
  different constant. Do not adopt the review's fixed numerical rules
  for density fits, overlap or ESS without development evidence.
- The [follow-up Claude Cloud review](https://claude.ai/code/session_018MM6k2G31fd82shpdG1xbh?from=cli&m=0)
  recommended separating the training risk from common held-out scoring
  and confirming the baselines even when no candidate is added.
  The platform formula fits its reference on all post-drift data; here that
  is the pool ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
  Use the support of the distribution named in the numerator when stating
  the balance identity. The project's paired-repeat interval remains the
  primary uncertainty summary.

## What blocks approval

- A mismatch between the documented training estimand and the implemented
  formula blocks approval. If a risk-identity assumption is doubtful,
  record the limitation and restrict what the results can establish.
- A failure of access isolation, formula, sample mapping, normalisation,
  group-share or optimiser-trace checks blocks Step 4 approval.
- An undefined or non-finite fit or loss blocks use of that run as a
  reference result. Preserve the failure, affected budget and attempted
  configuration. Require an explicit decision before using a fallback
  or removing a condition.
- Low overlap, heavy weight tails, low ESS and sensitive refits are
  scientific diagnostics. Define practical thresholds on development
  data before confirmation. If the smallest budget cannot support the
  planned estimator, record the budget as unresolved and bring the
  alternatives to the owner. ESS alone cannot approve a fit.
- The owner reviews a short evidence summary, the worked batch, the
  density diagnostics and the optimiser trace before Step 4 closes.

Keep artefacts under the common topic name `importance_weighting` in
`results/summary/` and `figures/`. Use descriptive subfolders such as
`formula_checks`, `density_stability` and `optimizer_steps`.
