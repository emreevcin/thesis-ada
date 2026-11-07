# Acquisition × Weighting Protocol (RQ1 × RQ2)

Last updated: 7 November 2026. **Governing protocol under Owner Decisions ([D-19, D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)).**

This document establishes the experimental protocol uniting the thesis's two core research questions:
1. **RQ1 (Active Target Acquisition):** Under domain drift, which unlabelled target instances should be queried when acquiring labels in a single one-shot budget $B$? How do uncertainty, geometric coverage, kernel herding, and hybrid ADA selectors interact with drift severity and budget cardinality?
2. **RQ2 (Domain-Informed Reweighting):** When updating a CNN on source data plus purchased target data, what loss-weighting regime (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`, `AO Equal`) best balances target adaptation against source retention?

The two questions are fundamentally coupled: target selectors change the sampling distribution of the acquired cohort, directly altering the behaviour of importance weighting estimators. Without a joint experimental matrix across both axes, the thesis cannot resolve the interplay between selection bias and density estimation.

---

## 1. Confirmatory Experimental Framework (Decision D-20)

The confirmatory protocol evaluates **7 theoretically grounded acquisition candidates** across **5 update regimes/arms**, **8 fractional budgets**, and **17 drift conditions** using **independent confirmation splits (`76960–76967`)**:

| Stage | Focus | Conditions & Update Arms | Hardware & Repeats | Workload |
|---|---|---|---|---|
| **Stage 1** | Uniform Input Drift Main Experiments | $\rho \in \{0, 0.6, 1.0\}$; 7 acquisitions; 5 update arms (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`, `AO Equal`); 8 budgets (`%1..%100`) | Core 5 repeats (`76960–76964`); expansion to 8 (`76960–76967`); GB10, Snake, Mac M3 Pro, Colab A100 | 3,750 traj (core) / 6,000 (8-rep) |
| **Stage 2A** | Non-Uniform Drift: Acquisition & Replay Curves | 14 conditions (class-dependent, posterior swap, label rare/common 2/5/10 + controls); 7 acquisitions; 2 arms (`SPA Equal`, `AO Equal`); 8 budgets | Core 5 repeats; expansion to 8; zero-GPU scoring of structural equivalents (`input_matched_uniform`, `posterior_control`) | 7,000 traj (core) / 11,200 (8-rep) |
| **Stage 2B** | Non-Uniform Drift: Full Weighting Matrix | All 14 non-uniform conditions; 7 acquisitions; 3 weighting arms (`SPA IW`, `SPA MIS`, `SPA MIS Split`); 8 budgets (supersedes representative options) | Core 5 repeats; expansion to 8; reuses `SPA Equal` and `AO Equal` from Stage 2A | 10,500 traj (core) / 16,800 (8-rep) |
| **Stage 3** | Source Exposure Ablation ($k \in \{0, 10, 20\}$) | $N_S=2,000$ with $k=0$ (zero exposure, Stage 1 $\rho=1.0$), $k=10$ (150 unseen, `limited_k10`), $k=20$ (300 unseen, `limited_k20`); 7 acquisitions; 5 arms; 8 budgets | Core 5 repeats ($k=10$ mandatory; $k=20$ pre-specified additional tier); 8 budgets | $k=10$: 1,250 traj (core); $k=20$: +1,250 traj |
| **Stage 4** | Error & Mechanism Diagnosis | Diagnostic breakdown of acquisition and replay failures; class-level error attribution and cross-entropy decomposition | 0 GPU hours; analytic evaluation on completed trajectories | — |
| **Stage 5** | Targeted Adaptation Remedies | Density sensitivity (`Raw-512`, `Direct Logistic` vs `PCA-8`, 1,056 traj), `MLLS` + guard (0 GPU hrs), `Contradiction Gate` (0 GPU hrs) | Core 5 repeats; diagnostic execution | 1,056 traj |
| **Stage 6** | Final Synthesis & Thesis Writing | Final paired contrasts, effect sizes, and thesis integration | Parallel execution through 19 November 2026 | — |

---

## 2. Acquisition Methods & Theoretical Taxonomy

Acquisition candidates are grounded in literature and span distinct mathematical mechanisms across four fundamental active learning families:

| Family | Method | Core Principle | Source |
|---|---|---|---|
| **Baseline** | `random` | Uniform random sampling without replacement | Standard active learning baseline |
| **Uncertainty** | `entropy` | Query samples with highest posterior predictive Shannon entropy $H(p) = -\sum_c p_c \log p_c$ | [Shannon (1948)](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x); [Settles (2009), §3.1](https://research.cs.wisc.edu/techreports/2009/TR1648.pdf) |
| **Coverage** | `maxherding_conditioned` | Source-aware kernel herding: greedily minimises MMD between acquired cohort and pool, starting centres conditioned on source features | [Bae et al. (ECCV 2024)](https://arxiv.org/abs/2407.15174) |
| **Coverage** | `maxherding_unconditioned` | Target-density kernel herding: greedily minimises MMD to pool using target features only (unconditioned on source) | [Bae et al. (ECCV 2024)](https://arxiv.org/abs/2407.15174) |
| **Hybrid** | `badge` | $k$-means++ on gradient embeddings from the final linear classification layer, capturing both predictive uncertainty and feature diversity | [Ash et al. (ICLR 2020)](https://arxiv.org/abs/1906.03671) |
| **Hybrid** | `clue` | $k$-means clustering on deep features weighted by predictive entropy, tailored for active domain adaptation | [Prabhu et al. (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/html/Prabhu_Active_Domain_Adaptation_via_Clustering_Uncertainty-Weighted_Embeddings_ICCV_2021_paper.html) |
| **Adapted Herding** | `uherding_pool_bw` | Adapted Uncertainty Herding: combines predictive margin uncertainty with pool-bandwidth kernel coverage | [Bae et al. (ICLR 2025)](https://openaccess.thecvf.com/content/WACV2025/html/Bae_Active_Domain_Adaptation_via_Uncertainty_Herding_WACV_2025_paper.html); adapted under D-20 |

> [!NOTE]
> **Audit Finding on Original `uherding` Degeneration ([`verify_uherding_cpu.py`](../../scripts/acquisition/verify_uherding_cpu.py)):**
> Faithful evaluation of original Uncertainty Herding (Bae et al., ICLR 2025; using minimum positive distance $h$ among $L_2$-normalised $N_S=2,000$ source features) revealed a structural degeneracy: mean $h=0.2087$ produces off-diagonal pool kernel values $K(z_i, z_j) = 4.31 \times 10^{-6}$ ($q_{99} = 4.58 \times 10^{-5}$, effectively $K \approx I$). Consequently, the kernel penalty collapses, reducing the criterion to pure `1 / margin(x)` with mean Jaccard overlap against `margin` of **0.9679 at $B=25$**, **0.9968 at $B=125$**, **0.9974 at $B=250$**, and **0.9989 at $B=500$**.
> To evaluate genuine uncertainty herding, the adapted variant **`uherding_pool_bw`** uses MaxHerding's 15-NN median pool bandwidth ($\sigma = 24.68$, off-diagonal kernel mean 0.3894), restoring non-trivial coverage dynamics (Jaccard vs margin: 0.1798 at $B=25$, 0.5166 at $B=125$). It is explicitly named and reported as `uherding_pool_bw`.

### Constraints and Operational Guarantees
1. **Frozen representations:** All selections use frozen features from the source ResNet-18 model; no continuous retraining occurs during selection.
2. **One-shot acquisition:** For a given budget $B$, all instances are acquired simultaneously in a single round.
3. **No target labels during acquisition:** Selection uses only source images/labels, unlabelled target pool images, and source model predictions.

---

## 3. Stage A — Label-Free Development Screen (CPU)

Before committing GPU compute, candidate selectors were evaluated on the development pools (3 repeats × rhos 0, 0.6, 1 × budgets 25, 250, 1,000 labels; extended to 125 and 500) via [`screen_families.py`](../../scripts/acquisition/screen_families.py).

![Selection properties](../../figures/acquisition/family_screen/selection_properties.png)

*Figure 1: Rows: MMD² to the unlabelled pool (raw 512), class total variation from the pool, unseen fine-type share (rho 0.6 pool; dotted line = 60% pool rate), and mean predictive entropy of selected images. Columns: budget. Dots: median over repeats; bars: range.*

![Overlap](../../figures/acquisition/family_screen/overlap.png)

*Figure 2: Median Jaccard overlap between methods' selections at each budget.*

### Key Stage A Findings
- **Uncertainty family (`entropy`, `margin`, `least_confidence`):** Differences are concentrated at small budgets ($B \le 250$). Overlap is 0.11–0.47 at $B=25$, increasing to 0.54–0.84 at $B=250$ and 0.96–0.98 at $B=1,000$. At $B=25$, entropy can miss a class under skewed pools, whereas margin selects a less extreme set with lower MMD to the pool.
- **Coverage family (`k-center`, `kmeans`, `typiclust`):** $k$-center started from source rows collects extreme outliers (MMD to pool 5–7× higher than Random at $B=25$). $k$-means and TypiClust track the pool distribution closely, with unseen fine-type share near 60% and zero missing classes.
- **Hybrid family (`badge`, `clue`):** BADGE and CLUE choose distinct sets at small budgets (Jaccard 0.02 at $B=25$), balancing uncertainty with spatial dispersion.
- **Across families:** Uncertainty and hybrid methods over-sample unseen fine types (72–88% vs 60% pool rate); pool-coverage methods do not.

#### Family Transition Across Budgets (Median Jaccard Overlap)

| Budget ($B$) | LC–Margin | LC–Entropy | Margin–Entropy | $k$-Center Source–Pool | $k$-Means–TypiClust | BADGE–CLUE |
|---:|---:|---:|---:|---:|---:|---:|
| **25** | 0.22 | 0.47 | 0.11 | 0.22 | 0.32 | 0.02 |
| **125** | 0.67 | 0.54 | 0.34 | 0.39 | 0.87 | 0.14 |
| **250** | 0.84 | 0.63 | 0.54 | 0.45 | 0.95 | 0.37 |
| **500** | 0.94 | 0.91 | 0.86 | 0.57 | 0.98 | 0.66 |
| **1,000** | 0.98 | 0.98 | 0.96 | 0.73 | 1.00 | 0.86 |

---

## 4. Stage B — CNN Development Screen (Step 6A, GPU)

Stage B executed **1,050 Equal-weighted update trajectories** across 10 methods, 7 budgets ($B \in [25, 2000]$), 3 rhos, and 5 paired development repeats (`6960–6964`) using the frozen Step 5 recipe (SPA Equal, $\text{LR}=0.0003$, 512 steps, batch 128, FP32).

![Target Accuracy vs Budget](../../figures/acquisition/stage_b_target_accuracy_vs_budget.png)

*Figure 3: R13 target accuracy across budgets for all 10 Stage B methods under uniform input drift $\rho \in \{0, 0.6, 1.0\}$. Bands indicate 95% $t$-intervals over 5 development repeats.*

![Gain over Random](../../figures/acquisition/stage_b_gain_over_random.png)

*Figure 4: Paired accuracy gain over Random. Significant active gains emerge under severe drift ($\rho=1.0$) at small-to-medium budgets.*

### Stage B Findings & Motivation for D-20
1. **Statistically Significant Active Learning Gains:** Under maximum drift ($\rho=1.0$) at small-to-medium budgets ($B \in [125, 500]$), all active methods achieve statistically significant paired accuracy gains over `random` across all 5 repeats (e.g. at $B=125$: Least Confidence $+3.20\text{ pp}$ [95% CI: $+1.77\%, +4.63\%$]; BADGE $+2.56\text{ pp}$ [95% CI: $+0.94\%, +4.18\%$]; CLUE $+3.24\text{ pp}$ [95% CI: $+1.36\%, +5.12\%$]).
2. **Label Efficiency:** At $\rho=1.0$, active selectors with $B=125$ labels achieve **78.88%** target accuracy, matching `random` with $B=250$ labels (**79.06%**), demonstrating a **$2\times$ label saving**.
3. **Uniform Drift Saturation Insight:** Under uniform input drift, differences between within-family methods were very narrow (grand mean R13 target accuracy across all 21 cells: Least Confidence 87.33%, Entropy 87.29%, Margin 87.23%; BADGE 87.24%, CLUE 87.19%).
4. **Transition to D-20 Confirmatory Set:** Rather than eliminating methods based on tiny 0.03–0.05 pp margins on uniform drift, the thesis evaluates the **7-method confirmatory set** across all four drift families (class-dependent input drift, label shift, posterior shift) where geometric and uncertainty mechanisms part ways.

---

## 5. Confirmatory Protocol Specifications (D-20)

### 5.1 Common 8-Budget Fractional Grid & `%100` Canonicalization
All drift families use the common fractional budget grid:
$$\text{Budgets: } [\%1, \%5, \%10, \%20, \%40, \%60, \%80, \%100]$$
Mapped to integer counts via $B = \lfloor N_P \cdot f + 0.5 \rfloor$ (for $N_P=2,500$: $B \in \{25, 125, 250, 500, 1000, 1500, 2000, 2500\}$).

> [!IMPORTANT]
> **`%100` Canonicalization Rule ([`run_unified_update.py`](../../scripts/confirmation/run_unified_update.py)):**
> At `%100` ($B = N_P$), every acquisition method selects the identical full pool. To prevent redundant compute and preserve reproducibility, the runner canonicalizes `%100` runs under `shared_full_pool/` (executing 1 trajectory per `(trial, condition, regime, arm)` instead of 7 duplicate runs) and writes symlinked/referenced `shared_reference.json` metadata for every selector.

### 5.2 Statistical Rigour and Repeats
- **Core Mandatory Repeats:** **5 independent confirmation repeats (`76960–76964`)** with paired differences and two-sided 95% Student-$t$ intervals ($df=4, t_{0.975,4}=2.7764$).
- **Expansion Repeats:** **8 confirmation repeats (`76960–76967`)** ($df=7, t_{0.975,7}=2.3646$, half-width $0.8360\,s_\Delta$) executed as compute allows.
- **Reserve Repeats:** The remaining two confirmation seeds (`76968`, `76969`) are strictly held in reserve.
- **Metric Hierarchy:** R13 target accuracy (primary), R13 target cross-entropy (secondary), ESS share, and realised weight shares ($\alpha, \beta$). Official test splits remain strictly quarantined.

### 5.3 Multi-Device Execution Matrix
Execution is partitioned strictly by complete repeat blocks to ensure seed–device consistency:
- **GB10 (RTX A6000, ~65 traj/hr):** Core repeats `76960`, `76961`.
- **Snake (RTX A6000 GPU 0, ~65 traj/hr):** Core repeat `76964` (watchdog-governed time-slots).
- **Mac M3 Pro (MPS FP32, ~36 traj/hr):** Core repeat `76962` (uninterrupted background execution).
- **Colab A100 (CUDA FP32, ~68.5 traj/hr):** Core repeat `76963` (and reserve expansion as CCU permits).
