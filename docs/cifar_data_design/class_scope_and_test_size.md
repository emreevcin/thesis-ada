# CIFAR Class Scope and Test-Size Decision

Date: 4 November 2026. **Governing Reference for Decision [D-03](../decisions.md#d-03-cifar-class-scope).**

> [!NOTE]
> **Executive Summary & Decision Progression:**
> This document records the empirical progression and feature-space geometry analyses that determined the CIFAR-100 class scope and test set capacities:
> 1. **Initial Screen:** Evaluated all 20 CIFAR coarse classes against an archived 7-class subset using frozen DINOv2 nearest centroids.
> 2. **Compute Analysis:** Demonstrated that 20 classes requires $N_S=8,000$ images (63 steps/epoch), exceeding the thesis compute envelope and diluting small annotation budgets ($B=25..250$).
> 3. **Compact Screen:** Evaluated 3-class and 5-class candidates by calculating fine-type cosine margins across all subtype pairs.
> 4. **Final Choice ([Decision D-03](../decisions.md#d-03-cifar-class-scope)):** Formally adopted **five balanced coarse classes: Fish, Flowers, Furniture, Insects, and Reptiles** (2 seen and 3 unseen fine types per class; $N_S=2,000$, $N_P=2,500$).

---

## 1. Initial 20-Class vs. 7-Class Feature Screen (DINOv2 Centroids)

To evaluate class separability without premature CNN training bias, a label-free nearest-centroid screen was conducted using pinned DINOv2 embeddings on the 50,000 official CIFAR training images across ten development repeats.

For each repeat, two seen fine types were drawn per coarse class. Centroids were computed from 80 images per seen type and evaluated on 30 held-out seen images and 40 unseen images:

| Output Class Space | Evaluated Class Space | Seen Type Accuracy | Unseen Type Accuracy |
|---|---|---:|---:|
| **All 20 Coarse Classes** | All 20 Coarse Classes | 90.54% | 54.36% |
| **All 20 Coarse Classes** | Archived 7 Classes | 92.17% | 66.44% |
| **Archived 7 Classes** | Archived 7 Classes | 96.40% | 80.49% |

*(Source: [`screen_classes.py`](../../scripts/cifar_data_design/screen_classes.py); full trial records: [`development_accuracy.csv`](../../results/summary/cifar_data_design/class_screen/development_accuracy.csv)).*

### Findings & Compute Constraints
- Across all 20 classes, unseen-type accuracy varied widely, from 31.4% (*Vehicles 2*) to 94.3% (*People*). *Reptiles* achieved 36.0%, confirming that difficult unseen-type transfer is not unique to reptiles.
- **Compute and Budget Dilution:** At 400 source training images per class, the 20-class task requires $N_S=8,000$ training images (63 optimizer steps per epoch at batch size 128, compared to 16 steps for 5 classes). Crucially, at small annotation budgets ($B=25$), 20 classes yields only 1.25 labels per class on average, making early adaptation statistically unidentifiable.
- Consequently, the full 20-class setup was set aside to preserve statistical resolution at small label budgets ($B \in [25, 250]$).

---

## 2. Test Size, Drift Capacities, and Comparability

CIFAR test images contain 100 images per fine type (500 per coarse class). Capacities differ across drift conditions because seen and unseen fine-type availability varies:

| Class Scope | $\rho = 0.0$ (All Seen) | $\rho = 0.6$ (Uniform 5-Type) | $\rho = 1.0$ (All Unseen) | Total Eligible Test Inventory |
|---|---:|---:|---:|---:|
| **7 Classes** | 1,400 | 3,500 | 2,100 | 3,500 |
| **20 Classes** | 4,000 | 10,000 | 6,000 | 10,000 |
| **5 Classes (Adopted)** | **1,000** | **2,500** | **1,500** | **2,500** |

### Statistical Comparison Rules
1. **Within-drift paired comparisons:** Primary hypotheses (RQ1 acquisition differences, RQ2 weighting comparisons) are evaluated strictly within a given drift condition. For a given drift level, all compared methods share identical test image IDs, eliminating sample variance.
2. **Across-drift sensitivity:** Because test sizes differ across $\rho$ levels to maximize statistical precision, macro summaries across drift conditions weight conditions equally rather than pooling raw image counts.

---

## 3. Fine-Type Geometric Screen & Candidate Subsets

To select a cohesive compact task, fine-type geometry was evaluated for all coarse classes. For every coarse class, all 10 possible pairs of seen types were enumerated. For each of the 3 held-out unseen types, the cosine margin was calculated:
$$\text{Margin} = \cos(\mu_{\text{unseen}}, \mu_{\text{nearest\_seen\_in\_class}}) - \cos(\mu_{\text{unseen}}, \mu_{\text{nearest\_seen\_out\_of\_class}})$$
A negative margin indicates an unseen fine type is geometrically closer to an external class than to its own nominal class:

| Candidate Class | Median Cosine to Nearest Seen in Class | Median Cosine Margin | Negative Margin Ratio | Geometric Characterization |
|---|---:|---:|---:|---|
| **Furniture** | 0.541 | +0.098 | 1 / 30 | Well-separated, minimal cross-class overlap |
| **Fish** | 0.691 | +0.065 | 10 / 30 | Intermediate separation, moderate overlap |
| **Reptiles** | 0.606 | -0.087 | 20 / 30 | Severe cross-class competition (relabelling candidate) |

*(Full enumeration: [`subtype_pair_geometry.csv`](../../results/summary/cifar_data_design/class_screen/subtype_pair_geometry.csv)).*

---

## 4. Final Class Selection: Five Balanced Classes (Decision D-03)

Following independent review, the **five-class design** was formally adopted under [Decision D-03](../decisions.md#d-03-cifar-class-scope):
$$\text{Selected Classes: } \{\text{Fish, Flowers, Furniture, Insects, Reptiles}\}$$

### Rationale for the Five-Class Balance
- **Taxonomic Diversity:** Spans biological organisms (Fish, Reptiles, Insects), botanical types (Flowers), and manufactured objects (Furniture).
- **Geometric Spread:** Combines highly separated categories (Furniture: 0/30 negative margins within the compact task) with intermediate competition (Flowers: 3/30, Fish: 7/30, Insects: 8/30) and challenging overlap (Reptiles: 9/30) ([`compact_scope_geometry.csv`](../../results/summary/cifar_data_design/class_screen/compact_scope_geometry.csv)).
- **Posterior Drift Utility:** Retaining both Fish and Reptiles provides a direct vehicle for synthetic label-rule swap without introducing artificial class definitions.

### Adopted Planning Capacities per Trial
- **Source Training ($N_S$):** 2,000 images (400 per class; 200 per seen type).
- **Source Validation ($N_{\text{val}}$):** 300 images (60 per class; 30 per seen type).
- **Target Pool ($N_P$):** 2,500 images (500 per class; 100 per type at $\rho=0.6$).
- **Budget Points ($B$):** Common fractional grid $\%1..\%100$ ($B \in \{25, 125, 250, 500, 1000, 1500, 2000, 2500\}$).
- **Official Test Capacities:** 1,000 ($\rho=0.0$), 2,500 ($\rho=0.6$), 1,500 ($\rho=1.0$).
