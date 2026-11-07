# Archival Record: Step 4 Setup & Validation Queue

Date: 5 November 2026. **Historical Archive.**

> [!NOTE]
> **Execution Status:**
> This queue was drafted on 5 November 2026 during the transition into Step 4 (GMM density estimation and stability checks). All items listed below were executed and resolved across Step 4 and Step 5:
> - **[Decision D-08](../decisions.md#d-08-gmm-density-stability-under-covariance-regularisation):** Covariance regularisation analysis.
> - **[Decision D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool):** Adoption of the entire unlabelled target pool as the reference density ($p_{\text{ref}} = p_T$).
> - **[Decision D-11](../decisions.md#d-11-primary-density-estimator-pca-8-one-component-diagonal):** Selection of PCA-8 diagonal Gaussian as the primary density model.
> - **[Decisions D-18 & D-19](../decisions.md#d-18-step-5-update-recipe-screen-and-acquired-only-regime-validation):** Step 5 update recipe selection (SPA Equal $\text{LR}=0.0003 \times 512$ steps; AO Equal $\text{LR}=0.0003 \times 512$ steps).

---

## 1. Context and Available Compute at Check

At the opening of Step 4:
- Three five-class source checkpoints at learning rate 0.003 were validated for development trials `6960–6962`.
- GB10 was verified idle (0% GPU utilization, 52 °C thermal state, background watcher running).
- Software integration: Unit and regression test suite expanded to 24 local tests, verifying data access isolation, covariance floors, and split integrity.
- Methodological boundary: GMM fits and software diagnostics were executed on frozen source features; full CNN update dynamics and weighting were addressed sequentially.

---

## 2. Completed GMM Diagnostic Specification

The bounded diagnostic battery evaluated density behavior across frozen ResNet-18 features on GB10 (FP32, TF32 disabled, CPU-based scikit-learn GMM fits with single-thread libraries):

| Factor | Parameter Grid |
|---|---|
| **Development checkpoints** | `6960`, `6961`, `6962` |
| **Source sample size** | All 2,000 source training rows |
| **Acquired sample size** | $B \in \{25, 125\}$ |
| **Drift conditions** | $\rho \in \{0, 0.6, 1.0\}$ |
| **PCA dimensions** | 8, 16, 32 |
| **Components** | 1, 2, 4 |
| **Covariance structures** | Diagonal, Full |
| **Fit seeds & draws** | 3 fit seeds $\times$ 10 random draws = 30 fits per setting |
| **Held-out probe** | 200 pool rows disjoint from the acquired batch |

*Total volume: 3,240 records per checkpoint (9,720 records per screen, 38,880 across four regularisation levels; reported in [TR-0084](../importance_weighting/gmm_density_stability.md)).*

### Core Metrics Recorded
- EM convergence status and smallest component occupancy.
- In-sample vs. held-out log likelihood gap (evaluating small-sample overfitting).
- Realised acquired loss share ($\alpha$) and effective sample size share ($\text{ESS} / N$) for full update and per optimizer step.

---

## 3. Historical Action Queue & Eventual Resolutions

The queue items below guided the sequential execution of Steps 4 and 5:

1. **Review GMM outputs across dimensions and covariances:**  
   *Resolution:* Full covariance suffered severe held-out degradation at small budgets ($B=25$). Single-component diagonal Gaussian was selected ([Decision D-11](../decisions.md#d-11-primary-density-estimator-pca-8-one-component-diagonal)).
2. **Weight ledger and diagnostic reconstruction:**  
   *Resolution:* Implemented in [`src/weights.py`](../../src/weights.py) with exact Kish ESS, group-level ESS, and step-level tracking ([`check_ess_behaviour.py`](../../scripts/importance_weighting/check_ess_behaviour.py)).
3. **Zero-weight batch policy and BatchNorm protocol:**  
   *Resolution:* Verified in Step 4D; frozen BatchNorm policy adopted for domain update stability.
4. **Step 5 update recipe comparison:**  
   *Resolution:* Executed on 774 trajectories (720-trajectory Equal screen + 54-trajectory pilot); frozen under [Decision D-18](../decisions.md#d-18-step-5-update-recipe-screen-and-acquired-only-regime-validation).
5. **Budget scaling and validation:**  
   *Resolution:* Extended from initial development pool (2,000) to common fractional 8-budget grid on main pool (2,500) under [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).
6. **Pool reference vs. acquired reference:**  
   *Resolution:* Pool reference was adopted as the reference density ([Decision D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
