# thesis-ada

**One-Shot Active Domain Adaptation with a Convolutional Neural Network**  
*MSc Thesis in Computer Science and Engineering, Politecnico di Milano (Submission: 19 November 2026)*

`thesis-ada` provides a clean, reproducible, and verifiable benchmark for studying the interaction of **active acquisition, source replay, and importance weighting** across four distinct distribution shift families under strictly controlled label budgets.

---

## 1. Core Research Scope & Framework

In one-shot active domain adaptation, a ResNet-18 trained on a labelled source domain meets an unlabelled target pool $P$. A single batch of $B$ target images is selected, their labels are purchased from an oracle, and the model is adapted.

The benchmark investigates:
1. **Acquisition Mechanics (RQ1):** How uncertainty, diversity/coverage, and hybrid acquisition strategies behave across shifts and budgets.
2. **Replay & Weighting Mechanics (RQ2):** When source replay is beneficial vs. harmful (`source_plus_acquired` vs. `acquired_only`), and whether importance weighting (`Equal`, `IW`, `MIS`, `MIS Split`) can overcome selection bias and density estimation error.
3. **Four Distribution Shift Families:**
   - **Uniform Input Shift:** $P(X)$ changes uniformly across all classes ($\rho \in \{0.0, 0.6, 1.0\}$).
   - **Class-Dependent Input Shift:** $P(X \mid Y)$ changes with varying unseen shares per class (`input_class_dependent` vs. `input_matched_uniform` control).
   - **Label Shift:** $P(Y)$ changes while $P(X \mid Y)$ remains invariant (`label_rare` and `label_common` at 2:1, 5:1, 10:1 ratios with matched-size controls).
   - **Posterior Drift:** $P(Y \mid X)$ changes due to semantic label swaps (`posterior_swap` vs. `posterior_control`).
4. **Partial Unseen Exposure Ablation:** Evaluating source models pre-exposed to $k=10$ images per unseen fine type (`limited_k10`) against the primary zero-exposure baseline.

---

## 2. Statistical Design & Protocol (Decision D-20)

- **8 Independent Confirmation Repeats (`76960–76967`):**
  - Paired comparisons across all methods, conditions, and budgets with two-sided 95% Student-$t$ confidence intervals ($df=7, t_{0.975, 7} = 2.3646$).
  - Two reserved confirmation seeds (`76968`, `76969`) are kept **strictly unused** in reserve.
  - Development repeats (`6960–6964`) and historical Stage B data are preserved as exploratory/development evidence.
- **Common Fractional Budget Grid:**
  - All drift conditions share the fractional grid: **`%1, %5, %10, %20, %40, %60, %80, %100`** of the pool ($B = \lfloor N_P \cdot f + 0.5 \rfloor$).
  - At `%100` ($B = N_P$), selections canonicalize under `shared_full_pool/` to avoid redundant GPU training.
- **Strict Role Separation & Official Test Isolation:**
  - `src/data.py:LabelOracle` enforces that acquisition and density fitting never access target labels.
  - Training runs perform forward-only inference on unlabelled official test images (`columns=['img']` only) saving `test_inventory_logits_step_0512.npz`.
  - Official test labels are read and scored only by `scripts/confirmation/score_official_test.py` after training and predictions are frozen.

---

## 3. Acquisition Candidates (Decision D-20)

1. `random`: Uniform random acquisition baseline.
2. `entropy`: Classic Shannon entropy uncertainty sampling (Settles, 2009).
3. `maxherding_conditioned`: Source-aware lazy greedy kernel herding coverage (Bae et al., ECCV 2024).
4. `maxherding_unconditioned`: Target-density lazy greedy kernel herding coverage (Bae et al., ECCV 2024).
5. `badge`: Gradient-embedding $k$-means++ hybrid (Ash et al., ICLR 2020).
6. `clue`: Entropy-weighted clustering active domain adaptation hybrid (Prabhu et al., ICCV 2021).
7. `uherding` / `uherding_pool_bw`: Uncertainty-weighted kernel herding (Bae et al., ICLR 2025). Faithful original algorithm collapses to margin ranking on deep features ($K \approx I$); adapted variant uses 15-NN pool bandwidth.

---

## 4. Repository Layout

```
├── AGENTS.md, PLAN.md, README.md   # Project rules, step log, and documentation
├── src/
│   ├── data.py                     # Dataset loading and strict LabelOracle role enforcement
│   ├── select.py                   # Label-free acquisition selectors and greedy coverage algorithms
│   ├── weights.py                  # Equal, IW, MIS, and MIS Split weighting formulas and ESS
│   ├── adapt.py                    # Stage 5 remedies: EM MLLS, permutation guard, contradiction gate
│   └── figures.py                  # Publication-ready matplotlib figure style and colour definitions
├── scripts/
│   ├── confirmation/
│   │   ├── run_unified_update.py   # Unified 19-condition, multi-selector, multi-arm training runner
│   │   └── score_official_test.py  # Locked Stage 2 R13 official test scoring script
│   ├── acquisition/
│   │   ├── run_stage_b.py          # 1,050-trajectory Stage B development screen runner
│   │   └── verify_uherding_cpu.py  # CPU verification and Jaccard audit of UHerding bandwidths
│   ├── cifar_data_design/
│   │   ├── generate.py             # Manifest generator for the 19 CIFAR-100 drift conditions
│   │   ├── generate_limited_exposure.py # Stage 3 limited_k10 manifest generator
│   │   └── audit_confirmation_repeats.py# Seed collision audit and confirmation repeat verifier
│   └── cifar_source_validation/
│       ├── validate_source.py      # ResNet-18 source checkpoint training
│       └── validate_weighted_update.py # Core update trajectory and GMM density fitting functions
├── tests/                          # Known-answer unit test suite (71 tests)
├── docs/
│   ├── scope.md                    # Research questions, estimands, and boundaries
│   ├── decisions.md                # Binding decision ledger (D-01 through D-20)
│   ├── repeat_plan.md              # Confirmation repeat allocations and statistical rules
│   └── figure_style.md             # Visual presentation guidelines and palette
└── results/summary/                # Tracked metadata, summary tables, and JSON reports
```

---

## 5. Verification & Testing

To run the complete known-answer test suite (ensuring label non-leakage, formula correctness, budget mapping, and runner integrity):

```bash
python -m pytest tests/ -v
```

---

## 6. Execution & Compute Allocation

Experiments are executed across three dedicated FP32 compute platforms, assigning complete repeat blocks to a single device (`AGENTS.md` §4):

- **GB10 Server (CUDA FP32):** High-throughput confirmation repeats.
- **Google Colab (CUDA FP32, A100 GPU):** Independent confirmation repeats using persistent resume storage.
- **Mac M3 Pro (MPS FP32):** Confirmation repeats and fast diagnostic audits.
