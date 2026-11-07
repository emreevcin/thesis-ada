# Archival Record: Step 5 Update Recipe Screen Plan

Date: 5 November 2026. **Historical Archive.**

> [!NOTE]
> **Execution Status:**
> Step 5 execution and recipe selection are fully completed and closed:
> - **[Decision D-18](../decisions.md#d-18-step-5-update-recipe-screen-and-acquired-only-regime-validation):** Freezing of update recipes ($\text{LR}=0.0003 \times 512$ steps for both `source_plus_acquired` and `acquired_only`).
> - **[Decision D-19](../decisions.md#d-19-selection-of-stage-b-family-representatives-and-completion-of-step-6a):** Completion of Stage B screening (1,050 trajectories).
> - **[Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture):** Final confirmatory experimental plan.
> The full screen configuration and results are detailed in [`recipe_selection.md`](../cifar_source_validation/recipe_selection.md) and [`weighted_update_protocol.md`](../cifar_source_validation/weighted_update_protocol.md).

---

## 1. Execution Checklist & Status

- [x] **Acquired-only integration checks:** Verified on GB10 CUDA FP32 with a 25-label batch across all implemented arms and same-seed replay ([`tests/test_acquired_only.py`](../../tests/test_acquired_only.py)).
- [x] **Archive mode-interaction reconstruction:** Audited historical candidate learning rates to establish empirical bounds without test-set tuning.
- [x] **Five-repeat design and compute estimation:** Defined the 720-trajectory screen (5 repeats $\times$ 3 rhos $\times$ 8 budgets $\times$ 3 candidate learning rates $\times$ 2 regimes) detailed in [`weighted_update_protocol.md`](../cifar_source_validation/weighted_update_protocol.md).
- [x] **Label-free density audit preparation:** Conducted common-fold comparison of PCA-8, raw-512, and direct logistic density estimators ([`check_density_audit.py`](../../scripts/importance_weighting/check_density_audit.py)).
- [x] **Launch Equal screen on GB10:** Executed under tmux with STOP watchdog, deterministic FP32, and verified input hashes.
- [x] **Screen collection and recipe selection:** Completed on 6 November 2026. Audited 774 total trajectories (720 Equal screen + 54 pilot). Owner froze $\text{LR}=0.0003 \times 512$ optimizer steps for both SPA and AO regimes under Decisions D-18 and D-19.

---

## 2. Verification Protocol and Guardrails

- **Execution harness:** [`validate_weighted_update.py`](../../scripts/cifar_source_validation/validate_weighted_update.py).
- **Integration testing:** [`tests/test_acquired_only.py`](../../tests/test_acquired_only.py) (CPU default, opt-in CUDA). Verified bitwise replay consistency and gradient stability across arms.
- **Compute constraints:** Dedicated GB10 allocation with thermal monitoring, respecting existing users and `STOP` signals.
- **Stage B alignment (Decision D-16 & D-19):** Stage B utilized the frozen $\text{LR}=0.0003 \times 512$ recipe across 5 paired development repeats (`6960–6964`), completing all **1,050 Equal-weighted trajectories** on 6 November 2026.
- **Confirmation specification (Decision D-20):** Confirmation experiments utilize independent confirmation repeats (**5 core repeats `76960–76964`**, expandable to 8 `76960–76967`), superseding earlier tentative repeat estimates.
