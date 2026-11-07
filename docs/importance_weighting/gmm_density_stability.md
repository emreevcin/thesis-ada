# TR-0084 — GMM diagnostic at the delivery source size

> **Superseded MIS variant.** This note measures MIS with the reference density fitted on the acquired
> rows only. That variant misread the platform formula, which fits its reference on all post-drift data;
> the thesis reference now fits it on the whole pool ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The results remain valid as evidence of the variant's in-sample failure at small acquired counts.
> They do not select the reference density. See the [pool-reference check](pool_reference_check.md).

5 November 2026. Measured development evidence, provisional for thesis use. This is a density and weight diagnostic. No CNN update was trained and no accuracy gain was measured.

## Protocol and access

Reused three frozen five-class ResNet-18 source checkpoints, trials 6960–6962 at source LR 0.003. Each source model was trained with 2,000 source labels and selected using 300 separate source-validation labels. The diagnostic fits the source density on all 2,000 source training feature rows.

Each allowed input-development pool has 2,000 images. Acquired cardinalities are 25 and 125, or 1.25% and 6.25% of that development pool. The corresponding main-pool fractions would be 1% and 5% of 2,500. No target label column was read and no target annotation was purchased for this feature diagnostic.

For each condition rho 0, 0.6 and 1, use ten Random feature subsets, PCA dimensions 8/16/32, components 1/2/4, diagonal/full covariance and three fit seeds. Fit one shared source-only PCA per checkpoint. Score acquired GMM likelihood on its fitted subset and on 200 disjoint rows from the same allowed pool. Use reg_covar 1e-6 and max_iter 500. These are screening settings, not an approved final density recipe.

Extract features on GB10, FP32 with TF32 disabled. Fit GMMs on CPU using one numerical-library thread. The diagnostic completed from 09:05:53 to 09:06:49 UTC, 56 seconds including process startup, feature extraction, fitting and output writing. This excludes code/checkpoint transfer and prior source training. Do not pool these values with the earlier Mac 800-source probe as a matched comparison.

## Verification

- 3,240 rows per checkpoint, 9,720 rows total. All recorded source, acquired and pool fits reported convergence. No recorded weight errors.
- Independently recomputed beta from 2,000 source rows and the acquired counts.
- Verified matched MIS/split alpha, split ESS at least MIS ESS, and the raw MIS bound in every row.
- Verified the runner and weighting-code hashes against each run's metadata.
- These checks validate bookkeeping and recorded numerical identities. They do not establish predictive usefulness of a fitted density.

## No constructed input shift, 25 acquired rows

Each value below is the median across ten acquired draws and three fit seeds within a checkpoint. One-component results across seeds repeat the same fit, so the seeds do not supply additional independent observations.

| Checkpoint trial | Dimension | Components | Covariance | Acquired weight share | Full ESS/N |
|---|---:|---:|---|---:|---:|
| 6960 | 8 | 1 | diagonal | 1.9652% | 29.3614% |
| 6961 | 8 | 1 | diagonal | 1.8970% | 56.9033% |
| 6962 | 8 | 1 | diagonal | 2.3602% | 31.8841% |
| 6960 | 32 | 1 | diagonal | 6.2721% | 13.1708% |
| 6961 | 32 | 1 | diagonal | 6.7590% | 13.9083% |
| 6962 | 32 | 1 | diagonal | 9.2578% | 7.9431% |
| 6960 | 32 | 1 | full | approximately 100% | 1.2346% |
| 6961 | 32 | 1 | full | approximately 100% | 1.2346% |
| 6962 | 32 | 1 | full | approximately 100% | 1.2346% |

Count share is 25/2025 = 1.2346%. For the 32-dimensional full-covariance setting, median held-out acquired log likelihood is approximately −24.1, −25.5 and −27.2 million nats per image across the three checkpoints. Median fitted-row log likelihood is approximately −4.36, −5.24 and −6.19.

Inspect the fit/probe gap together with the weight share. With only 25 rows, an unregularised 32-dimensional covariance has rank at most 24. The fixed diagonal ridge makes the fit numerically possible. Recorded convergence therefore does not imply a reliable density estimate.

The rho-zero construction holds the underlying fine-type mixture fixed. This does not establish that source-trained and new-pool feature samples are exactly exchangeable conditional on a model trained on the source rows. Interpret this as the actual pipeline's no-constructed-shift control.

Across the whole grid, 1,233 of 9,720 rows have at least one zero-total-weight batch in the diagnostic shuffled pass. These are simulated batch diagnostics, not recorded training failures. The CNN update needs an explicit zero-weight policy before these weights can be used.

## Decision and limits

### Matched covariance-regularisation sensitivity

Completed a second GB10 pass from 09:16:36 to 09:18:28 UTC. Tested ridges
0.0001, 0.01 and 1 in addition to the original 0.000001. This gives 38,880
records across all four ridges. Features, acquired draws and shuffled diagnostic
batches are matched within each checkpoint. All recorded fits converged and no
weight error was recorded. Feature extraction occurred once per checkpoint in
the second pass; feature hashes match the original pass.

At rho zero and 25 acquired rows, the median across the three checkpoint medians
for the one-component PCA32/full setting keeps approximately 100% acquired
weight share through ridge 0.01. At ridge 1 it is still 24.98%, compared with
the 1.2346% count share. PCA8/diagonal changes little: about 1.97% acquired
share at the smallest ridge and 1.93% at ridge 1. These are weight diagnostics,
not evidence that the low-dimensional candidate has optimal target accuracy.

See [regularisation table](../../results/summary/importance_weighting/density_stability/regularization_checkpoint_summary.csv),
[acquired-share figure](../../figures/importance_weighting/density_stability/acquired_share.png)
and [fit/probe figure](../../figures/importance_weighting/density_stability/fit_probe_gap.png).
Figure lines are medians across checkpoint medians. Bands show checkpoint
minima and maxima, not confidence intervals. Compare the share with the count
share and inspect the fit/probe gap before treating convergence as sufficient.

An independent read-only review reconstructed all 1,296 summary rows from raw
records and found no blocking claim error. It noted two future reporting
improvements: retain log-scale extrema when raw exponentiation could overflow,
and include zero-weight-batch counts in aggregated summaries. Raw records retain
those counts. No overflow was found in these recorded results. Agent agreement
does not validate the density model or CNN performance.

Full covariance in the smallest-count/high-dimension cases is a clear stability concern. A convergence-only selection rule is inadequate. Low-dimensional diagonal settings are candidates for further checks. The diagnostic does not select an accuracy-optimal dimension or approve any final estimator.

Next, compare held-out likelihood within each dimension and weight stability across checkpoints and draws. Preserve all attempted settings and failures. Select a bounded density recipe for owner review, produce its image-ID ledger and validate the actual CNN optimiser trace. The update recipe remains Step 5 work.

## Sources and reproduction

- Runner [check_gmm_stability.py](../../scripts/importance_weighting/check_gmm_stability.py)
- Raw rows, results/importance_weighting/density_stability/trial_6960 through trial_6962/fits.csv
- Per-trial metadata and summaries, results/summary/importance_weighting/density_stability/trial_6960 through trial_6962
- Recomputed [checkpoint table](../../results/summary/importance_weighting/density_stability/checkpoint_summary.csv)
- Saved server log, results/importance_weighting/density_stability/gb10_2026-11-05.log

Filters for the table are condition=0, acquired=25, components=1, dimension in {8,32}, covariance in {diag,full}, grouped by trial. Columns are mis_alpha, mis_ess_share, acquired_fit_ll and acquired_held_out_ll. All results use fixed checkpoint-specific source features. Draws and seeds are nested within three checkpoints, not independent datasets. No uncertainty interval or statistical test is claimed.

Code is uncommitted. Run metadata stores content hashes. The initial runner, extractor and weight files are preserved under results/importance_weighting/density_stability/code_snapshot_initial before adding the regularisation sensitivity option. Results remain exploratory development evidence. Proposed thesis location is Experimental Setup, density-validation subsection, with limitations in Discussion.
