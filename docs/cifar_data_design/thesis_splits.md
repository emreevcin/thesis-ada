# CIFAR Thesis Splits & Experimental Dataset Design

Date: 4 November 2026; updated 7 November 2026 under **[Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)**.

This document specifies the frozen dataset design for the CIFAR-100 benchmark study across all development (`6960–6969`) and confirmation (`76960–76969`) trials. The design implements the five approved coarse classes: **Fish, Flowers, Furniture, Insects, and Reptiles** ([Decision D-03](../decisions.md#d-03-cifar-class-scope)).

---

## 1. Inventory Partitioning per Trial

Across the five coarse classes, CIFAR-100 contains 25 fine types (5 fine types per class) and 15,000 total images (500 train + 100 test per fine type). In each trial, every eligible image is deterministically assigned to exactly one mutually exclusive role:

| Role | Total Images ($N$) | Images per Coarse Class | Fine-Type Composition |
|---|---:|---:|---|
| **Source Training** | 2,000 | 400 | 200 images for each of the 2 seen fine types |
| **Source Validation** | 300 | 60 | 30 images for each of the 2 seen fine types |
| **Target Dev (Seen)** | 200 | 40 | 20 images per seen fine type (quarantined development transfer) |
| **Target Dev (Unseen)** | 1,000 | 200 | ~66–67 images per unseen fine type (quarantined development transfer) |
| **Main Target Inventory** | 9,000 | 1,800 | 250 per seen type (500/class) + 433–434 per unseen type (1,300/class) |
| **Official Test Inventory** | 2,500 | 500 | 100 images per fine type across all 25 fine types |

### Allocation Constraints
- **Seen vs. unseen partition:** In each coarse class, 2 fine types are designated *seen* (available to source training) and 3 are designated *unseen* (present only in drift conditions).
- **Target pool availability at $\rho=0$:** Reserving $200 + 30 + 20 = 250$ images per seen type leaves exactly 250 images per seen type in the target inventory, enabling a perfectly balanced 500-image-per-class pool ($N_P=2,500$) consisting exclusively of seen fine types at $\rho=0$.

---

## 2. Experimental Drift Conditions

Specific target pools ($N_P=2,500$) and test sets are constructed by sampling subsets from the common inventories:

| Drift Family | Condition Name | Pool Size ($N_P$) | Test Size ($N_{\text{test}}$) | Structural Composition |
|---|---|---:|---:|---|
| **Uniform Input Drift** | $\rho = 0.0$ | 2,500 | 1,000 | 100% seen fine types (250/type; 100 test/type) |
| **Uniform Input Drift** | $\rho = 0.6$ | 2,500 | 2,500 | Uniform 5-type mixture (100 pool / 100 test per fine type) |
| **Uniform Input Drift** | $\rho = 1.0$ | 2,500 | 1,500 | 100% unseen fine types (166–167 pool / 100 test per unseen type) |
| **Class-Dependent Input** | `input_matched_uniform` | 2,500 | 1,000 | Control: 60% unseen in all 5 classes (200 test/class) |
| **Class-Dependent Input** | `input_class_dependent` | 2,500 | 1,000 | Heterogeneous: unseen shares $[0\%, 40\%, 70\%, 90\%, 100\%]$ across classes |
| **Label Shift (Rare)** | `label_rare_2, 5, 10` | 2,250 / 2,100 / 2,050 | 900 / 840 / 820 | Selected class rarity 1:2, 1:5, 1:10 vs. other 4 classes |
| **Label Shift (Common)** | `label_common_2, 5, 10` | 1,500 / 900 / 700 | 600 / 360 / 280 | Selected class majority 2:1, 5:1, 10:1 vs. other 4 classes |
| **Label Shift (Controls)** | `label_rare/common_*_control` | Matched size | Matched size | Nearly balanced seen-type control matching shifted pool/test sizes |
| **Posterior Drift** | `posterior_swap` | 2,500 | 1,000 | Synthetic label swap between lowest seen Fish and Reptile fine types |
| **Posterior Drift** | `posterior_control` | 2,500 | 1,000 | Identical images with original unswapped ground-truth labels |

*(Note: Under Decision D-20, all 14 non-uniform drift conditions are fully evaluated across confirmation repeats in Stages 2A and 2B).*

---

## 3. Drift Construction Mechanics

### 3.1 Class-Dependent Input Drift
- **Mechanism:** Tests whether acquisition functions allocate queries towards classes with weaker source representation, and whether reweighting aids affected classes without penalizing others.
- **Rotation:** Severity slots $[0\%, 40\%, 70\%, 90\%, 100\%]$ rotate cyclically across the five coarse classes using trial modulo 5 ($t \pmod 5$). Over five trials, every class experiences every severity level exactly once.
- **Matched Control:** Both `input_matched_uniform` and `input_class_dependent` contain identical total unseen counts (1,500 / 2,500 = 60%) and identical coarse class counts (500 per class), isolating dispersion from mean shift.

### 3.2 Label Shift Rotations
- **Mechanism:** Shifts class priors $P(Y)$ while preserving conditional feature distributions $P(X \mid Y)$ by drawing from the common seen types.
- **Rotation:** The designated rare/common class rotates across trials ($t \pmod 5$), ensuring equal representation of all five classes across repeats.
- **Control Pairing:** Each shifted condition is paired with an exact matched-size nearly balanced control, preventing sample-size confounding.

### 3.3 Posterior Drift (Label Swap)
- **Mechanism:** Tests adaptation under concept drift where $P(Y \mid X)$ changes while $P(X)$ remains invariant.
- **Implementation:** Exchanges labels between the lowest-index seen Fish fine type and the lowest-index seen Reptile fine type, affecting 500 pool images and 200 test images.
- **Reporting:** Evaluated by reporting affected-type and unaffected-type accuracies separately.

---

## 4. Development vs. Confirmation Manifests

- **Development Repeats (`6960–6969`):** Used strictly for pipeline development, Step 5 recipe screens, and Stage B screening. Includes a separate 2,000-image update development pool with dedicated seen/unseen evaluation sets.
- **Confirmation Repeats (`76960–76969`):** Reserved strictly for confirmatory benchmarking under Decision D-20. Generated with audited zero-collision seeds and isolated from all setting selection.

*(Generator: [`generate.py`](../../scripts/cifar_data_design/generate.py); class and subtype manifests: [`class_and_subtype_counts.csv`](../../results/summary/cifar_data_design/thesis/trial_6960/class_and_subtype_counts.csv); drift counts: [`drift_class_counts.csv`](../../results/summary/cifar_data_design/thesis/trial_6960/drift_class_counts.csv)).*
