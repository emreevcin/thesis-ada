# Acquisition × weighting protocol (RQ1 × RQ2)

6 November 2026. **Latest owner decisions ([D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)).**
Stage B development screening (1,050 trajectories across 10 methods, 7 budgets, 3 rhos, 5 repeats) completed on 6 November 2026 (D-19).
Under D-20, confirmation uses **8 independent confirmation repeats (`76960–76967`)** and evaluates a theoretically grounded 7-method acquisition set across all four drift families:
`random`, `entropy`, `maxherding_conditioned`, `maxherding_unconditioned`, `badge`, `clue`, and `uherding`/`uherding_pool_bw` (audited on CPU).

## Confirmation Packages and Sequence (D-20)

| Stage | Focus | Conditions & Arms | Hardware & Repeats |
|---|---|---|---|
| Stage 1 | Uniform Input Drift Main Experiments | $\rho \in \{0, 0.6, 1.0\}$, 7 acquisition methods, 5 arms (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`, `AO Equal`), 8 budgets (`%1..%100`) | 8 confirmation repeats (`76960–76967`) across GB10, Colab A100, Mac M3 Pro |
| Stage 2A | Other Drift Families: Acquisition & Replay Curves | Class-dependent, Label shift rare/common 2/5/10 + controls, Posterior swap/control; 7 methods, 2 arms (`SPA Equal`, `AO Equal`), 8 budgets | 8 confirmation repeats; zero-GPU scoring of structural equivalents |
| Stage 2B | Other Drift Families: Weighting Scope | `SPA IW`, `SPA MIS`, `SPA MIS Split` across non-uniform drift conditions (Full Factorial & Pre-Specified Representative options) | 8 confirmation repeats |
| Stage 3 | Partial Unseen Exposure (`limited_k10`) | $N_S=2,000$ ($15 \times 10$ unseen in source train), 5 arms, compared to zero-exposure | 8 confirmation repeats |
| Stage 4 & 5 | Error Diagnosis & Targeted Adaptation | Diagnostic analysis of acquisition/replay/weighting failures; Density sensitivity (`PCA-8`/`Raw-512`/`Direct Logistic`), `MLLS` + guard, `Contradiction Gate` | 8 confirmation repeats |

Without P1 the thesis cannot connect its two research questions. 4C motivates it: the weighting behaves differently under different selectors. For example, MIS's acquired share depends on the selector, and raw 512 moves away from the pool under k-center at rho 0.6.

## Choosing the acquisition methods (owner: why entropy, why not margin or least confidence, why k-center?)

4C used entropy and k-center only as representatives. The thesis set is chosen by testing each method against the others in its family. Implementations: [src/select.py](../../src/select.py). All are label-free.

| Family | Methods | Source |
|---|---|---|
| Baseline | Random | — |
| Uncertainty | least confidence, margin, entropy | [Settles (2009), §3.1](https://research.cs.wisc.edu/techreports/2009/TR1648.pdf) |
| Coverage / representativeness | k-center greedy from the labelled source rows; k-center greedy over the pool only; k-means representatives; TypiClust | [Sener and Savarese (ICLR 2018)](https://arxiv.org/abs/1708.00489); [Hacohen et al. (ICML 2022)](https://arxiv.org/abs/2202.02794) |
| Hybrid | BADGE; CLUE (domain-adaptation specific) | [Ash et al. (ICLR 2020)](https://arxiv.org/abs/1906.03671); [Prabhu et al. (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/html/Prabhu_Active_Domain_Adaptation_via_Clustering_Uncertainty-Weighted_Embeddings_ICCV_2021_paper.html) |

Why test within families:
- With five classes, the three uncertainty scores can rank images differently (unit test: least confidence and margin pick different rows).
- Hacohen et al. report that the best strategy flips between low and high budgets. Typical examples work better at low budgets, unrepresentative ones at high budgets. The thesis budgets span 1% to 100%.

Deviations from the papers, stated in the code:
- features come from the frozen source CNN, whereas TypiClust uses a self-supervised representation;
- selection is one-shot, with no retraining between rounds.

### Stage A — label-free screen (no GPU; running now)

[screen_families.py](../../scripts/acquisition/screen_families.py) runs every method on the development pools: 3 repeats × rho 0 / 0.6 / 1 × 25, 250 and 1,000 labels. It records:
- overlap between methods (Jaccard);
- MMD to the pool;
- mean predictive entropy of the selected images;
- diversity: nearest-neighbour distance within the selection;
- after selection, audit only: unseen-fine-type share, class total variation, missing classes and the smallest class count.

Purpose:
- to find redundant methods (near-identical selections), whose choice is then immaterial;
- to find degenerate behaviour, such as missing classes or outlier collection.

Stage A alone does not choose the thesis set.

#### Stage A results (5 November 2026)

Medians over three repeats (Random: over its three draws first). 1,000 labels is half the development pool, so even two Random draws overlap with Jaccard 0.32 there (0.02 at 25 labels, 0.08 at 250).

![Selection properties](../../figures/acquisition/family_screen/selection_properties.png)

*Rows: MMD² to the pool (raw 512), class total variation from the pool, unseen fine-type share (rho 0.6 pool only; the dotted line is the pool's 60%), and mean predictive entropy of the selected images. Columns: budget. Methods are grouped by family. Colour: condition. Dot: median over repeats; bar: range.*

![Overlap](../../figures/acquisition/family_screen/overlap.png)

*Median Jaccard overlap between the methods' selections at each budget.*

- **Uncertainty family: the choice matters only at small budgets.**
  - Overlap is 0.11–0.47 at 25 labels, 0.54–0.84 at 250 and 0.96–0.98 at 1,000.
  - At 25 labels, entropy misses a class in the rho 0.6 and rho 1 pools; least confidence and margin do not.
  - Margin selects the less extreme set: rho 1 MMD to the pool 17.7 against 26.4 for entropy and 19.4 for least confidence. Its mean entropy is lower (1.10 against 1.43 nats).
- **Coverage family.**
  - k-center started from the source rows collects outliers: MMD to the pool is 5–7 times Random at 25 labels, it misses a class at 25 labels, and its smallest class has 6–15 images at 250. This is a known tendency of core-set selection at small budgets.
  - k-center over the pool alone is less extreme.
  - k-means and TypiClust represent the pool best: lowest class total variation, unseen share close to 60%, no missing class. Beyond 250 labels they are near-identical (Jaccard 0.95–1.00).
- **Hybrid family.** BADGE and CLUE choose almost disjoint sets at 25 labels (0.02). BADGE misses a class at rho 0.6. Both concentrate on uncertain images, as uncertainty sampling does.
- **Across families.** Uncertainty and hybrid methods over-select unseen fine types (72–88% against the pool's 60%). Pool-coverage methods do not.

These are selection properties, not CNN results. No method is excluded on Stage A alone: none misses a class at 250 or 1,000 labels. The flags (entropy and BADGE missing a class at 25 labels; k-center from source collecting outliers) feed tie-break 3 of the Stage B rule.

#### Which budgets resolve the within-family choice? (Stage A extended to 125 and 500 labels)

Median Jaccard overlap between family members:

| Budget | LC–margin | LC–entropy | margin–entropy | k-center source–pool | k-means–TypiClust | BADGE–CLUE |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 0.22 | 0.47 | 0.11 | 0.22 | 0.32 | 0.02 |
| 125 | 0.67 | 0.54 | 0.34 | 0.39 | 0.87 | 0.14 |
| 250 | 0.84 | 0.63 | 0.54 | 0.45 | 0.95 | 0.37 |
| 500 | 0.94 | 0.91 | 0.86 | 0.57 | 0.98 | 0.66 |
| 1,000 | 0.98 | 0.98 | 0.96 | 0.73 | 1.00 | 0.86 |

The members of each family part ways between 25 and 500 labels, and from 1,000 labels they select nearly the same images. The worst repeat at 25 labels misses a class even for margin and least confidence. With Stage B budgets of 25, 250 and 1,000, only one budget (250) falls inside this transition.

**Owner decision (5 November 2026): every screen uses the main-experiment budgets**, so no question remains about untested budgets. These are 25, 125, 250, 500, 1,000, 1,500, 2,000 and 2,500 labels (D-09).
- 2,500 is the whole main pool, where every acquisition method selects the same set. It is therefore informative for the weighting arms but not for Stage B.
- Whether the CNN screens can reach 2,500 depends on the development-pool decision in [D-13](../decisions.md#d-13-development-pool-for-cnn-screens-proposed).
- Size: 10 methods × 3 conditions × 7 selection-relevant budgets (25 to 2,000) × **5 paired repeats = 1,050 Equal-weighted trajectories** (D-16). This replaces the earlier 630-run plan; runtime is measured after Step 5 freezes the recipe.
- The rule averages over all condition × budget cells, and the per-budget ranking is reported.

### Stage B — CNN within-family screen (after Step 5; GPU)

| Factor | Setting |
|---|---|
| Methods | All Stage A methods not excluded for degeneracy |
| Weighting | Equal only, so the acquisition effect is not mixed with a weighting effect |
| Conditions × budgets | rho 0, 0.6 and 1 × the main budgets up to 2,000 labels |
| Repeats | **Five paired development splits, 6960–6964**, with their frozen source checkpoints and Step 5 recipe (owner, D-16) |
| Metrics | Paired R13 target cross-entropy and accuracy differences against Random within repeat, with 95% t intervals across five repeats. No official-test ranking. |

The following common ranking is **owner-frozen (5 November 2026, D-17)** before
Stage B starts. The owner's fixed decisions are five repeats (`6960–6964`, 1,050 trajectories),
**R13 target Accuracy as the primary metric** (for Stage B, P1 and P2), paired target CE reported alongside,
mandatory numerical validity, no universal 1 pp margin and no official-test selection. Methods compete only
within their own family; every family keeps a representative even if it does
not beat Random. Families are not ranked against one another.

1. Record numerical failures and investigate them before an affected method
   can be treated as a reference. Numerical validity across all development cells
   is mandatory; do not hide failures by deleting cells.
2. Rank by the **highest mean R13 target accuracy**, averaging the 21
   condition × budget cells equally within each repeat, then over five repeats.
   Report paired accuracy and target cross-entropy (CE) differences against Random,
   with 95% t intervals over repeats, and all individual cell results.
3. For an exact accuracy tie, use lower mean R13 target cross-entropy (CE). If both are exactly
   tied, report the tie and ask the owner to choose before confirmation.
   The old "within 1 pp" tie-break is withdrawn; a wide interval is not a tie
   or proof of equivalence.
4. Retain Random plus one representative per family after owner review.
   Report every screened method, per-budget ranking changes, Stage A coverage
   flags and any accuracy/CE or condition-specific trade-off. A development
   ranking is not a significance or safety claim.

The Stage B grid uses the source-plus-acquired regime to keep the screen
bounded. Selected representatives still require both RQ1 regimes downstream;
this screen alone does not select the best acquired-only representative.
Selecting on development splits introduces winner's bias. Freeze the methods,
recipes, contrasts and failure handling before **ten separate confirmation
repeats** in Step 6B. Their IDs must be reserved and checked for prior use;
the ten existing development checkpoints are not the confirmation set.

Stage B now has **1,050** trajectories. Do not scale the earlier 630-run estimate
and call it a measured runtime. The real-checkpoint CUDA rehearsal measured
roughly 0.106–0.110 s/step in a late interval including evaluation for full-sized
batches; feature extraction and the eventual evaluation schedule require a
separate timing record. Record completed-run wall time and projected completion
once the actual recipe starts.

## P1 development and main confirmation (to be frozen after Stage B)

- The chosen acquisition set × Equal, IW, MIS and MIS split (estimator choice under D-16) × rho 0, 0.6 and 1 × the main budgets (25 to 2,500; [R11, R12](../importance_weighting/step4f_decision_report.md#frozen-rules)) × **5 development repeats**, followed by **10 separate confirmation repeats** after freezing.
- Same checkpoint, acquisition order, recipe and batch order across the arms within each cell.
- Report paired arm differences per acquisition and budget, and the acquisition × arm interaction.
- Carry the 4C findings into the interpretation: selectors do not represent the pool; MIS and MIS split can separate at small budgets; feature closeness is not accuracy; 8D can overstate the correction.

The density-candidate comparison is specified separately in
[density_variant_comparison.md](../importance_weighting/density_variant_comparison.md):
PCA 8, raw 512 and direct density-ratio estimation may enter common reliability
and paired CNN development evaluation. No estimator wins on AUC or ESS alone,
and no 1 pp benefit/safety gate remains. Do not silently add a direct-ratio CNN
arm before its runner integration is tested and its comparison is frozen.

P1's exact run count depends on the final acquisition representatives, estimator
scope, regimes and confirmed drift coverage. Compute it from that frozen matrix;
the older three-repeat 864/432 projections are superseded. Report paired RQ1/RQ2
accuracy differences and 95% intervals, with CE alongside; practical equivalence
needs its own scientifically justified bound if such a claim is later required.
