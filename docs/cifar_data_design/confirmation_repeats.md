# Reserved Confirmation Repeats (76960–76969) and Seed Audit

Date: 5 November 2026; updated 7 November 2026 under **[Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)**.

> [!IMPORTANT]
> **Confirmatory Repeat Allocation under D-20:**
> - **Core Mandatory Repeats:** **5 independent confirmation repeats (`76960–76964`, splits `confirmation_split_01` through `05`)** forming the primary statistical benchmark with paired contrasts ($df=4, t_{0.975,4}=2.7764$).
> - **Expansion Repeats:** **8 confirmation repeats (`76960–76967`, splits `confirmation_split_01` through `08`)** ($df=7, t_{0.975,7}=2.3646$, half-width $0.8360\,s_\Delta$) executed as compute allows.
> - **Reserve Repeats:** Seeds **`76968` and `76969` remain strictly unused in reserve** to safeguard against post-hoc stopping and preserve confirmatory integrity.

---

## 1. Archive Trial and Seed Collision Audit

Before reserving confirmation repeat IDs, [`scripts/cifar_data_design/audit_confirmation_repeats.py`](../../scripts/cifar_data_design/audit_confirmation_repeats.py) scanned **3,560** code, configuration, summary, note, and markdown files across the historical archive (`~/Projects/active_learning_pipeline`) and this repository:

- **Archive seed collisions in `6900–6999`:** The archive used blocks `6900–6909` through `6990–6999` across legacy exploratory protocols. In particular, `6970–6979` were already utilized in historical runs and could not serve as clean confirmation seeds.
- **Clean confirmation block (`76960–76969`):** Ten new trial IDs **`76960, 76961, 76962, 76963, 76964, 76965, 76966, 76967, 76968, 76969`** were verified to have **zero prior occurrences (`[]`)** across all files and git histories.
- **Modulo-5 rotation alignment:** Because $76960 \equiv 0 \pmod 5$, these ten IDs preserve the exact five-trial rotation cycle (`0, 1, 2, 3, 4` twice each) for both class-dependent input drift (`HETEROGENEOUS_SHARES`) and label shift rotation (where Fish, Flowers, Furniture, Insects, and Reptiles each serve as the altered class in exactly two confirmation repeats).

---

## 2. Structural Integrity and Split Overlap Verification

All ten confirmation split manifests (`results/cifar_data_design/thesis/trial_76960/split_ids.npz` through `trial_76969/split_ids.npz`) were generated and verified:

- Every structural constraint, coarse class count, fine-type balance, and official train/test boundary check passed with zero violations.
- Unlike development trials (`6960–6969`), confirmation manifests remain strictly quarantined until development tuning (Step 5 recipes, Stage B screening) is frozen.
- **Finite-Inventory Source Overlap ($N_S=2,000$ source images out of 12,500 eligible training images):**
  - Between confirmation repeats (`76960–76969`) and development repeats (`6960–6969`): median **315.5** shared source images (min **200**, max **629**; zero identical splits).
  - Within confirmation repeats (`76960–76969`): median **313.0** shared source images (min **189**, max **451**).

---

## 3. Verified Confirmation Source Checkpoints

All ten confirmation source checkpoints (`confirmation_split_01_76960` through `confirmation_split_10_76969`) were trained on **Mac MPS FP32** under the frozen Step 3 source recipe ([`train_confirmation_checkpoints.py`](../../scripts/cifar_source_validation/train_confirmation_checkpoints.py)):

- **Architecture:** ResNet-18 (`IMAGENET1K_V1` initialization), 5-way linear classification head, $112 \times 112$ bilinear input.
- **Optimization:** SGD, learning rate `0.003`, momentum `0.9`, weight decay `0.0005`, batch size `128`, cosine annealing (`decay_epochs=30`, $\eta_{\text{min}}=0.00003$), patience `10`, maximum epochs `200`.
- **Selection Criterion:** Minimum `source_validation` cross-entropy loss on $N_{\text{val}}=300$ validation images. Official test images were never loaded.

| Split # | Trial ID | Changed Class (Label Shift) | Best Epoch | Stop Epoch | Source Val Loss | Source Val Acc | `best.pt` SHA-256 (Prefix) |
|---:|---:|---|---:|---:|---:|---:|---|
| **1** | `76960` | Fish | 11 | 21 | 0.1955 | 93.67% | `fefb4ca65f6c...` |
| **2** | `76961` | Flowers | 11 | 21 | 0.1472 | 94.67% | `5aef18cd6525...` |
| **3** | `76962` | Furniture | 21 | 31 | 0.1814 | 95.00% | `09e976819c8f...` |
| **4** | `76963` | Insects | 9 | 19 | 0.1613 | 94.67% | `707dd4012847...` |
| **5** | `76964` | Reptiles | 24 | 34 | 0.2043 | 92.67% | `ac5b7fe80309...` |
| **6** | `76965` | Fish | 15 | 25 | 0.1926 | 92.33% | `20842184c743...` |
| **7** | `76966` | Flowers | 7 | 17 | 0.2239 | 91.67% | `8c9fbae1bd89...` |
| **8** | `76967` | Furniture | 11 | 21 | 0.2174 | 92.33% | `af5a7fd41d5e...` |
| **9** | `76968` | Insects | 9 | 19 | 0.2341 | 93.00% | `07922e88933e...` |
| **10** | `76969` | Reptiles | 12 | 22 | 0.1325 | 95.00% | `8ebb2bab3208...` |

*(Audit report: [`confirmation_audit.json`](../../results/summary/cifar_data_design/confirmation_audit/confirmation_audit.json); checkpoint summary: [`summary.csv`](../../results/summary/cifar_source_validation/confirmation_checkpoints/summary.csv)).*
