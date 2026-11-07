# How the platform's MIS maps onto the thesis setting

> [!NOTE]
> **Conceptual Mapping & Material Deviations from Fedeli (2021)**
> - **Reference Density ($p_T$):** The platform fits its reference density on all post-drift data (Algorithm 1, §3.1.3); in the thesis active learning setting, the analogue is the whole unlabelled target pool ($N_P=2,500$), not the acquired batch ([Decision D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> - **Input Space vs Joint Space:** The platform modelled joint density $p(x, y)$ on low-dimensional tabular inputs (8–15D). In our one-shot active setting, pool labels are unlabelled, so the thesis models **feature density $p(z)$ only** on frozen ResNet-18 features.
> - **Formal Claim Boundary:** MIS on feature density $p(z)$ targets the covariate-shift risk correction given support and matching $p(y|z)$, but gives no general unbiasedness guarantee under selective acquisition, label shift, or posterior drift.

5 November 2026. Read from the platform source files shared by the owner: `multiple_importance_sampling.py`, the density-estimation strategies (`all_continuous_strategy.py`, `all_continuous_with_model_strategy.py`, `single_discrete_target_prior_strategy.py`, `multiple_discrete_target_conditional_strategy.py`, `base.py`, `factory.py`) and `utils.py`. The files are not stored in this repository.

## What the platform does

| Element | Platform code | Consequence |
|---|---|---|
| Concepts | `concept_list`: one data batch per identified concept (the stream segment between drifts). Every batch is fully labelled. | No acquisition step; every post-drift sample is used. |
| Target density | `target_pdfs = multiple_pdfs[-1, :]`: the density of the **last concept**, fitted on that concept's whole batch. `target_density_estimator` and `target_data` are passed but unused. | Supports D-10: the reference density comes from all post-drift data. |
| Denominator | `Σ_j (n_j / N) p_j(x)`, with n_j = the size of each concept batch in `concept_list` (the training rows). The last concept is included. | Balance heuristic over the groups that make up the training set. |
| Rows weighted | Every sample of every concept, including the last concept. | MIS weights both groups, as in the thesis. |
| Scale | Optional self-normalisation `w / Σw` (weights sum to 1). | The thesis uses mean-one weights. This is a constant factor; the loss reduction must match it (4A). |
| Arithmetic | Densities in linear space (`pdf`), then a ratio. | Underflows in high dimension. The thesis computes in log space (same formula). |
| Density model | GMM (`AllContinuousStrategy`). Components 1…K and covariance types are chosen by a "modified BIC" on a **separate validation split**. Each candidate is refitted with several random seeds and the interquartile mean is taken. | Model complexity is chosen on held-out data, consistent with the 4B held-out emphasis. The `hyperpar_bic` values are platform hyperparameters not included in the shared files. |
| What is modelled | **The joint density of inputs and target.** Classification: `SingleDiscreteTargetPriorStrategy` = p(y) · p(x \| y), one GMM per class. Regression: `AllContinuousWithModelStrategy` = p(x) · p(y \| x) with a Gaussian predictive regressor. Mixed data: `MultipleDiscreteTargetConditionalStrategy`. | The platform weight corrects covariate shift, label shift and concept change together. This matches Fedeli et al. (2023): "estimates the joint density of inputs and labels". |

## Mapping and deviations

| Platform | Thesis | Status |
|---|---|---|
| Old concepts | Labelled source training rows (p_S on 2,000 rows) | Same role |
| Last concept, all of its data | Whole unlabelled target pool (p_T) | D-10. The pool is the analogue of the post-drift batch. |
| n_j = rows of each concept used in training | n_S = 2,000 source rows, n_A = acquired rows | Same formula. The acquired rows are a subset of the pool: their sampling density is p_T under Random acquisition, an approximation otherwise. |
| Joint density p(x, y) per concept | **Feature density p(z) only**, with z the frozen CNN feature or its PCA-8 projection. Pool labels are unknown, so p_T(z, y) cannot be fitted. | **Material deviation.** MIS on the feature density p(z) can approximately target the covariate-shift risk correction, given adequate support and a matching p(y | z) between source and pool. It gives no general unbiasedness guarantee under active-acquisition selection bias, label shift or posterior drift. z is the frozen CNN feature (or its PCA-8 projection), not the image x, and it may not carry all class-relevant information. A label-aware variant would need acquired labels or a predicted label distribution, and would be a new method. |
| Density model chosen by penalised held-out likelihood | Fixed PCA-8 diagonal Gaussian (D-11), chosen by null calibration and drift detection on development data | Different selection rule, same principle (held-out evidence). A platform-faithful BIC selection could be added as a check; the exact penalty is unknown. |
| Raw tabular inputs (8–15 dimensions in Fedeli's experiments) | Frozen CNN features (512, or a PCA projection) | The thesis input space is much higher-dimensional. This is why 4B was needed. |

## Implications

- Describe thesis MIS as the platform's balance heuristic applied to **feature densities p(z)**, with the pool as the post-drift concept. It must not be described as the platform's joint-density correction. Wording to use: MIS on the feature density p(z) can approximately target the covariate-shift risk correction, given adequate support and a matching p(y | z) between source and pool. It gives no general unbiasedness guarantee under active-acquisition selection bias, label shift or posterior drift. z is the frozen CNN feature (or its PCA-8 projection), not the image x, and it may not carry all class-relevant information.
- Under label shift and posterior drift, a null or harmful MIS effect is expected and is not a failure of the implementation. Report it as a limitation of input-only weighting.
- The 4C invariance test follows from the code: p_S and p_T are fitted on the concept data (source, pool) and do not depend on which rows are acquired.
