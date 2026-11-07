# Setup validation queue

5 November 2026. The owner requested continued setup work while GPU capacity is available. Step 4 remains open. Source training settings remain the owner-approved Step 3 recipe.

## Available evidence and compute

- Three five-class source checkpoints at LR 0.003 are available for development trials 6960–6962. Reuse these checkpoints.
- The GB10 reported 0% GPU utilisation and 52 °C at the check. Other users retain GPU contexts. The owner's thermal watcher remains in place. No owner CNN/PACS training process was found.
- No Mac Python training process was found. The desktop GPU had activity, so the Mac was not described as fully idle.
- Reviewed the Cloud branch 47ffe157e328a09cebaf6cb2640c64c57200d758. Integrated its GMM diagnostic and formula/access/loss tests without merging the branch wholesale.
- Twenty-four local tests passed after the source-capacity addition. These include the regression test that rejects a development-evaluation ID before feature extraction, a covariance-floor test and the nested source-size role check. The existing CIFAR probe now checks its role boundary.
- These are software checks and diagnostics. The full CNN update path and density choice are still open.

## Current bounded diagnostic

Use frozen source checkpoints on GB10 in FP32, with TF32 disabled. Extract features once per trial. Fit GMMs on CPU in one process with one numerical-library thread. The source fit uses all 2,000 source training rows. The allowed input development pools contain 2,000 rows each. The official test and development evaluation rows are excluded.

| Factor | Values |
|---|---|
| Development source checkpoints | 6960, 6961, 6962 |
| Acquired absolute counts | 25, 125 |
| Input conditions | rho 0, 0.6, 1 |
| PCA dimensions | 8, 16, 32 |
| Components | 1, 2, 4 |
| Covariance | diagonal, full |
| Density fit seeds | 0, 1, 2 |
| Random acquired draws | 10 |
| Held-out acquired-density probe | 200 pool rows, disjoint from the acquired batch |

This produces 3,240 setting/draw/seed records per checkpoint. The 128-row shuffled batches are a diagnostic using the source batch size. They do not freeze the update batch size or replace ESS logging inside the future CNN update.

Record convergence, occupancy, fit/probe log likelihood, acquired loss share, global/group/batch concentration and failures. Record IW raw source-ratio mean because IW's realised acquired share can differ from the count share.

Compare likelihoods within the same dimension. Across dimensions, use stability and downstream weight behaviour. Do not pick the final density setting from final-test accuracy or impose an arbitrary ESS threshold.

The GB10 feature results form their own FP32 diagnostic. Do not pool them with older Mac 800-source probe results as one matched comparison. Record feature, checkpoint and code hashes.

## Next decisions in order

> Superseded on 5 November 2026 by the owner-approved Step 4 plan (4A–4F, see `PLAN.md`) and by
> [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool). The MIS reference now fits its
> density on the whole pool. The "pool-numerator candidate" in item 6 is therefore the reference, not
> a separate proposal. The list below is kept as the record of the earlier queue.

The matched four-ridge density screen is complete (38,880 records). See
[TR-0084](gmm_density_stability.md). The owner then requested the
[source-capacity audit](../cifar_source_validation/source_capacity_protocol.md)
before launching weighted updates. The update runner is prepared; its training
waits for this source-size evidence. Frozen source manifests remain intact.

1. Review actual GMM outputs. Decide which dimensions/covariances have adequate held-out behaviour at the smallest intended budget. Preserve failed fits.
2. Produce an image-ID weight ledger for the selected setting and independently reconstruct group sums, alpha and ESS.
3. Define the zero-total-weight batch policy and trace actual CNN loss, gradient and optimiser steps. Keep repeated exposures and BatchNorm policy explicit.
4. Prepare the Step 5 update comparison using development data. Compare a small learning-rate/length set on Equal and a concentrated-weight arm, then check the chosen recipe on all four reference arms. Reuse saved evidence where the inputs and settings match.
5. Validate small, 250-label and high-budget updates. The development input pool contains 2,000 rows. It cannot directly validate the 2,500-label main endpoint. Keep that limit visible.
6. After owner review closes the required stages, run development acquisition and weighting baselines. A pool-numerator or cross-fit candidate remains a separate proposal.

The known formula fixtures, current GMM diagnostic and density estimator decision belong to Step 4. A source recipe does not by itself establish a stable weighted-update recipe.
