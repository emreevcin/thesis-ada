# Reserved confirmation repeats (76960–76969) and archive seed audit

5 November 2026; updated 6 November 2026 under **[D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)**:
Main confirmation experiments use **8 independent confirmation repeats (`76960–76967`)**.
Seeds `76968` and `76969` remain **strictly unused in reserve** to preserve scientific integrity and prevent post-hoc stopping.

## 1. Archive trial and seed audit

Before reserving ten confirmation repeat IDs, `scripts/cifar_data_design/audit_confirmation_repeats.py` scanned **3,560** code, configuration, summary, note and markdown files plus all directory and file names across the exploratory archive (`~/Projects/active_learning_pipeline`) and this repository (`~/Projects/thesis-ada`).

- **Archive collisions in `6900–6999`:** The archive used `6900–6909`, `6910–6919`, `6920–6929`, `6930–6939`, `6940–6949`, `6950–6959`, `6960–6969`, `6970–6979`, `6980–6989`, and `6990–6999` across earlier protocols. In particular, `6970–6979` were already used in archive runs and cannot be claimed as unused confirmation IDs.
- **Reserved confirmation IDs (`76960–76969`):** Ten new trial IDs **`76960, 76961, 76962, 76963, 76964, 76965, 76966, 76967, 76968, 76969`** were verified to have **zero prior occurrences (`[]`)** in either the archive or `thesis-ada`.
- Because $76960 \equiv 0 \pmod 5$, these ten IDs preserve the exact five-trial rotation cycle (`0, 1, 2, 3, 4` twice each) for both class-dependent input drift (`HETEROGENEOUS_SHARES`) and label shift (`Fish`, `Flowers`, `Furniture`, `Insects`, `Reptiles` each serving as the changed class in exactly two confirmation repeats).

## 2. Structural and overlap checks

All ten confirmation split manifests (`results/cifar_data_design/thesis/trial_76960/split_ids.npz` through `trial_76969/split_ids.npz`) were generated and verified with `scripts/cifar_data_design/audit_confirmation_repeats.py`:

- Every structural, class-count, fine-type balance, and official train/test boundary check passed across all ten confirmation repeats.
- Unlike development trials (`6960–6969`), confirmation repeats are reserved strictly for frozen main confirmation after all development choices (Step 5 recipe, Stage B acquisition representatives, and density-estimator comparisons) are frozen.
- **Finite-inventory source overlap (`2,000` source training images per repeat out of `12,500` eligible training images):**
  - Between the 10 confirmation repeats (`76960–76969`) and the 10 development repeats (`6960–6969`): median **315.5** shared source images (min **200**, max **629**; zero identical splits).
  - Within the 10 confirmation repeats (`76960–76969`): median **313.0** shared source images (min **189**, max **451**).

## 3. Source checkpoint training recipe and verified checkpoints

The ten confirmation source checkpoints (`confirmation_split_01_76960` through `confirmation_split_10_76969`) were trained on **Mac MPS FP32** under the frozen Step 3 source recipe (`scripts/cifar_source_validation/train_confirmation_checkpoints.py`):

- Learner: `ResNet-18` (`IMAGENET1K_V1` initialisation), 5-way linear head, `112 × 112` bilinear input.
- Optimiser: SGD, learning rate `0.003`, momentum `0.9`, weight decay `0.0005`, batch size `128`, cosine annealing (`decay_epochs=30`, `eta_min=0.00003`), patience `10`, epoch cap `200`.
- Selection criterion: minimum `source_validation` cross-entropy loss (`300` source validation images). Official test images were never loaded.

| # | Trial | Changed class (label shift) | Best epoch | Stop epoch | Source val loss | Source val acc | `best.pt` SHA-256 (prefix) |
|---:|---:|---|---:|---:|---:|---:|---|
| 1 | `76960` | Fish | 11 | 21 | 0.1955 | 93.67% | `fefb4ca65f6c...` |
| 2 | `76961` | Flowers | 11 | 21 | 0.1472 | 94.67% | `5aef18cd6525...` |
| 3 | `76962` | Furniture | 21 | 31 | 0.1814 | 95.00% | `09e976819c8f...` |
| 4 | `76963` | Insects | 9 | 19 | 0.1613 | 94.67% | `707dd4012847...` |
| 5 | `76964` | Reptiles | 24 | 34 | 0.2043 | 92.67% | `ac5b7fe80309...` |
| 6 | `76965` | Fish | 15 | 25 | 0.1926 | 92.33% | `20842184c743...` |
| 7 | `76966` | Flowers | 7 | 17 | 0.2239 | 91.67% | `8c9fbae1bd89...` |
| 8 | `76967` | Furniture | 11 | 21 | 0.2174 | 92.33% | `af5a7fd41d5e...` |
| 9 | `76968` | Insects | 9 | 19 | 0.2341 | 93.00% | `07922e88933e...` |
| 10 | `76969` | Reptiles | 12 | 22 | 0.1325 | 95.00% | `8ebb2bab3208...` |

Audit report: [confirmation_audit.json](../../results/summary/cifar_data_design/confirmation_audit/confirmation_audit.json) · Checkpoint summary: [summary.csv](../../results/summary/cifar_source_validation/confirmation_checkpoints/summary.csv).
