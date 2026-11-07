# Archival Record: CIFAR Design Feasibility Check

Date: 4 November 2026. **Historical Archive.**

> [!NOTE]
> **Thesis Evolution Context:**
> This document records the initial 2,800-image feasibility check conducted on a 7-class candidate. The findings of this run—specifically the severe class performance anomaly in *reptiles* (33.5% unseen accuracy) and split trade-off constraints—directly motivated the subsequent owner decisions:
> - **[Decision D-01](../decisions.md#d-01-cifar-100-class-scope-five-balanced-coarse-classes):** Selection of five balanced coarse classes (aquatic mammals, fish, flowers, food containers, fruit and vegetables), excluding reptiles, furniture, and insects.
> - **[Decision D-02](../decisions.md#d-02-source-training-size-and-saturation):** Freezing $N_S=2,000$ source training and $N_{\text{val}}=300$ validation rows, balancing pool size and validation reliability.
> - **[Decision D-06](../decisions.md#d-06-development-pool-manifest-2000-image-pools-for-steps-4-and-5):** Separation of the 2,000-image development pool from the 2,500-image main thesis pool.

---

## 1. Class Scope Investigation

The initial exploratory candidate evaluated seven CIFAR coarse classes from the archive pilot. The key question was whether all seven classes provided stable, taxonomy-balanced learning under domain shift.

In this pilot:
- The weakest recorded class was *reptiles*, exhibiting severe underperformance compared to other categories.
- Leaving *reptiles* in the task posed significant validity risks, as its collapse dominated aggregate metrics.
- Rather than selecting classes where a specific adaptation method happened to win, class scope was evaluated by examining baseline capacity and taxonomy coherence.
- This finding led directly to the audit in [`docs/cifar_data_design/class_scope_and_test_size.md`](../cifar_data_design/class_scope_and_test_size.md) and the formal adoption of five balanced classes under Decision D-01.

---

## 2. Split Allocation Trade-Offs

Each seen fine type contains 500 official training images. Reserving 20 images for seen target development leaves 480 images per fine type to divide between source training, source validation, and the $\rho=0$ pool.

The feasibility analysis evaluated candidate allocations for two seen fine types per class across seven classes:

| Allocation Strategy | Source Train ($N_S$) | Source Validation ($N_{\text{val}}$) | Common Target Pool Max ($N_P$) |
|---|---:|---:|---:|
| More validation and pool | 2,240 | 560 | 3,920 |
| Exploratory candidate | 2,800 | 420 | 3,500 |
| More source training | 3,080 | 420 | 3,220 |

### Key Trade-Off Insights
1. **Source size vs. pool availability:** Increasing source training beyond 2,000 images rapidly constrains the unlabelled pool available for large-budget active learning ($B=2,000..2,500$).
2. **Validation reliability:** Validation sets below 300 images exhibit excessive variance in early stopping and checkpoint selection.
3. **Common test size cap:** The official CIFAR test set contains 100 images per fine type. With two seen types per class, $\rho=0$ has a maximum of 1,400 test images across seven classes (or 1,000 across five classes). This set the upper bound on common test evaluation.

---

## 3. Completed 2,800-Image Feasibility Run

A preliminary single-run feasibility check was executed on Mac FP32 using the initial candidate parameters (112 px resolution, patience 10, 200-epoch ceiling, initial learning rate 0.003 with 30-epoch cosine decay):

- **Optimization trajectory:** Restored best checkpoint at epoch 36 and terminated at epoch 46 (22 optimizer steps per epoch).
- **Aggregate performance:**
  - Source validation accuracy: **91.67%**
  - Seen-type target development accuracy: **95.00%**
  - Unseen-type target development accuracy: **76.79%**

### Class-Wise Unseen Accuracy Breakdown
Re-evaluating the restored checkpoint across 200 unseen development images per class confirmed dramatic cross-class disparity:

| Coarse Class | Unseen Target Accuracy | Note |
|---|---:|---|
| **Furniture** | 98.0% | Strongest transfer |
| **Insects** | 69.0% | Moderate transfer |
| **Fish** | 58.0% | Below-average transfer |
| **Reptiles** | **33.5%** | Severe transfer collapse (flagged anomaly) |

*(Full per-class records: [`accuracy_by_class.csv`](../../results/summary/cifar_source_validation/full_inventory/trial_6960/accuracy_by_class.csv)).*

### Historical Resolution
The extreme collapse in *reptiles* (33.5%) confirmed that class definition had a disproportionate effect on transfer metrics. Consequently, the seven-class setup was discarded in favour of the audited five-class setup (Decision D-01), and source training was subsequently standardized at $N_S=2,000$ (Decision D-02).
