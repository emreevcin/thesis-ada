# Archival Record: CIFAR Full Inventory Architecture

Date: 4 November 2026. **Historical Design Note.**

> [!NOTE]
> **Architectural Contribution:**
> This document records the conceptual design that separated fixed data allocation from condition-specific drift sampling. The principle established here—assigning every eligible training image to a single mutually exclusive role (`source_train`, `source_validation`, or `target_inventory`) and official test images to `test_inventory`—became the foundational architecture for the final **[five-class thesis splits](thesis_splits.md)**.
> 
> *Status:* The illustrative seven-class allocation in Section 2 was superseded on 4 November 2026 when the five-class design was formally adopted ([Decision D-03](../decisions.md#d-03-cifar-class-scope)).

---

## 1. Decoupling Global Data Allocation from Condition Sampling

In finite benchmark datasets, domain adaptation studies frequently confound drift definitions by redrawing source data or varying validation sets across drift conditions. To guarantee strict experimental isolation, the thesis implements a two-tier inventory architecture:

1. **Trial-Level Global Partitioning:**
   - In each trial $t$, every eligible image is deterministically assigned to exactly one primary role: `source_train`, `source_validation`, or `target_inventory`.
   - All eligible official test images form `test_inventory`.
   - Source training and validation IDs remain strictly invariant across all drift conditions within a trial.
2. **Condition-Specific Matched Sampling:**
   - Specific drift conditions ($\rho=0$, $\rho=0.6$, $\rho=1$, class-dependent input drift, label shift, posterior shift) are constructed by sampling subsets from the common `target_inventory` and `test_inventory`.
   - Target images not drawn for a particular condition remain quarantined in the inventory; they are never leaked into source training or used for setting selection.
   - Target development evaluation sets are reserved within the inventory before drawing any adaptation pools.

---

## 2. Historical Seven-Class Allocation (Retired)

The original exploratory example evaluated a seven-class allocation across 21,000 eligible images (400 source training, 60 validation, and 500 test images per class):

| Role | Total Images | Images per Coarse Class | Allocation Purpose |
|---|---:|---:|---|
| **Source Training** | 2,800 | 400 | Frozen source model training |
| **Source Validation** | 420 | 60 | Early stopping and checkpoint selection |
| **Seen Target Development** | 280 | 40 | Source transfer validation (seen types) |
| **Unseen Target Development** | 1,400 | 200 | Source transfer validation (unseen types) |
| **Main Target Inventory** | 12,600 | 1,800 | Pool from which drift conditions are drawn |
| **Official Test Inventory** | 3,500 | 500 | Quarantined test evaluation |

*Note: This seven-class allocation was retired due to class-balance anomalies in reptiles and compute constraints, leading to the five-class design.*

---

## 3. Transition to the Five-Class Thesis Design

The inventory architecture formulated above was directly implemented for the five chosen coarse classes in [`thesis_splits.md`](thesis_splits.md) ($N_{\text{total}}=15,000$ images per trial):
- $N_S = 2,000$ source training images (400 per class; 200 per seen fine type).
- $N_{\text{val}} = 300$ source validation images (60 per class; 30 per seen fine type).
- $N_{\text{dev}} = 1,200$ target development images (200 seen + 1,000 unseen).
- $N_{\text{target\_inv}} = 9,000$ main target inventory images.
- $N_{\text{test\_inv}} = 2,500$ official test inventory images.
