# Step 2 — Data audit

> [!NOTE]
> **Data Audit & CIFAR-First Grounding (Governing Decisions [D-02](decisions.md#d-02-cifar-first-pacs-separate) and [D-03](decisions.md#d-03-cifar-class-scope))**
> - **Audit Scope:** Audited 110 saved constructions from the archive (0073 ladder) across 11 conditions and 10 trials, confirming pairwise disjoint IDs and split integrity.
> - **CIFAR-First Decision ([D-02](decisions.md#d-02-cifar-first-pacs-separate)):** CIFAR-100 carries the main controlled study because split integrity and subpopulation drift are verified by construction. PACS duplicate thresholds and image-feature alignment are unverified, relegating PACS to a separate exploratory role.
> - **Five-Class Freeze ([D-03](decisions.md#d-03-cifar-class-scope)):** Superseded earlier 7-class candidate by adopting 5 coarse classes (Fish, Flowers, Furniture, Insects, Reptiles; 2 seen and 3 unseen fine types per class).

## Checks on the archived splits

**CIFAR-100.** Checked 110 saved constructions from the 0073 ladder (11 conditions, 10 trials each).
Source training, source validation, target pool and test contain unique, pairwise disjoint image IDs
within each construction. Source training contains 1,119–1,121 images and validation contains 279–281.
The pool contains 3,500. Test contains 1,400 for the non-label-shift conditions and 1,220 for label shift.
Source evidence: `reports/image/cnn_benchmark_0073/ladder/*/*/construction.npz` in the archive.

**PACS.** Rebuilt the 0079 manifest on the Mac from the existing feature cache. Signature
`a4ad70fff95fddae` matches the recorded protocol. The archive checks passed. Fixed test IDs and
within-domain near-duplicate groups are excluded from source training, source validation and tuning.
The check uses the archive's existing duplicate grouping. It does not independently confirm the
duplicate thresholds, cross-domain matches, or that image and feature-cache rows align.

| Domain | Source train | Source validation | Target pool | Fixed test | Smallest test class |
|---|---:|---:|---:|---:|---:|
| Photo | 1,003 | 250 | 1,253 | 417 | 46 |
| Art | 1,229 | 307 | 1,536 | 512 | 46 |
| Cartoon | 1,404 | 353 | 1,757 | 587 | 36 |
| Sketch | 2,358 | 589 | 2,947 | 982 | 20 |

Source counts are for repeat 40. The target pool is the development part of each domain in the
archived protocol. The PACS checks come from `image/pacs_protocol.py` in the archive.

## Open decisions

- Justify source training size, target pool size and test precision separately. The archive checks
  establish split integrity for the tested IDs. They do not establish that the sizes are adequate.
- Decide how to report rare-class uncertainty in PACS. Sketch has only 20 test images in its smallest
  class despite having the largest test set.
- Verify PACS image-to-feature mapping and cross-domain duplicates before relying on the split.
- Keep final-test IDs out of all choices. The old PACS Stage 0 tuning labels came from the development
  part that also serves as the main pool. State this access if reusing those settings.
- Build the standalone data path after resolving which archive split definitions to retain. Store
  stable image IDs and verify the splits in the new repo without importing the archive.

## CIFAR-first decision for review

> Historical seven-class design record (4 November 2026). Superseded by the owner-confirmed
> [five-class splits](cifar_data_design/thesis_splits.md). Kept as the audit trail for the choice.

Finish the CIFAR data design and experiment path first. Keep PACS as a separate natural-shift study.
Its data decisions need not delay CIFAR. Use the CIFAR split manifest as the common source for the
problem formulation, methods, experimental setup and result figures.

### Proposed reference construction

Retain the archived seven-class construction as the starting design for the controlled
subpopulation-shift comparison. Each class has five fine types. The source contains two types
per class, with 100 images per type before the source train/validation split. This gives 1,120
source training images and 280 source validation images in the balanced construction. Keep the
3,500-image target pool and 1,400-image test set as candidate sizes. They give 500 pool and 200
test images per class, and accommodate the full 3,500-label endpoint.

Compare no shift, intermediate shift and full subpopulation shift with rho = 0, 0.6 and 1.
Hold source training and validation IDs fixed within each matched trial when varying rho. For
rho = 0.6, each class has 300 unseen-type images in the pool and 120 in the test. For rho = 1,
all pool and test images come from types absent from source training and validation. Keep the
class counts fixed. Treat label shift, posterior drift and limited exposure as separate choices
when freezing the final grid.

### Before freezing

- Inspect the class and fine-type counts from the selected manifests. Plot source training,
  source validation, target pool and test separately. Verify that measured counts match the
  intended counts and that no image ID crosses these splits within a trial.
- Check source validation evidence before retaining the source training size. Use saved
  comparisons if they match the construction. Source training size changes the starting model.
- Justify test size against the precision required for the main paired contrast. A larger test
  changes precision. It does not train a better model. Use development data or a design
  calculation for this choice.
- If pool-size sensitivity is needed, hold the source checkpoint, absolute label budgets,
  update recipe and test IDs fixed. Treat it as a separate comparison from the full-pool curve.
- Freeze the construction, trials and split IDs before fitting the new source models. Record
  any change from the archive and what it means for reuse. No size change or training is
  authorised by this proposal.

## First CIFAR figures and checks

The earlier seven-class generator produced these checks. The current [five-class generator](cifar_data_design/thesis_splits.md) uses NumPy, PyArrow and Matplotlib. The script reads the original label columns. It does
not import the archive or fit a model. The source files used for the figures match the
train and test SHA-256 values in the archived CIFAR cache metadata. The default trial
writes a split manifest, a table of fine-type counts and a dataset fingerprint. Image IDs
are row indices with the official training rows first and official test rows second.

- The earlier split-size check shows exactly 160 source training,
  40 source validation, 500 pool and 200 test images per class in the candidate design.
- The earlier subpopulation-shift check shows that the
  pool and test each contain the intended 0%, 60% or 100% unseen fine types. Source
  training and validation IDs are held fixed across the three levels.
- [Fine-type counts](../results/summary/cifar_data_design/trial_6960/class_and_subtype_counts.csv) include zero counts.
  The script checks the counts for every class and split, unique and disjoint IDs, and
  the official training/test boundary.

This is a new candidate manifest. It balances counts within the seen and unseen groups
as closely as integer counts allow. It does not reproduce the archived trial's image IDs.
Use the figures as setup evidence, not as results from the archived runs.

### Why these classes and levels?

The prior task-design pilot compared three candidate taxonomies. It recommended these
seven existing CIFAR coarse classes because each has exactly five fine types, the taxonomy
was judged interpretable and the task had room for adaptation. The pilot had three trials
at rho = 0.6 and narrowly missed two headroom thresholds. Reptiles had the lowest reported
class purity, with dinosaur toy images flagged. This supports a controlled design choice.
It does not establish that seven is optimal. Archive source:
`reports/image/task_design_0071/report.md`.

The three candidate levels test no new fine-type exposure, partial exposure and complete
replacement. The choice of 0.6 preserves the interpretation of the archived intermediate
condition. It is not an optimum. If the scientific question requires locating where a
weighting failure begins, add an intermediate development level before choosing the main grid.
A feature-space plot is optional. Use it to describe overlap in a named representation,
not to verify the split or select the best-looking classes.

### Other drift checks before training

- Label shift: show measured class priors and check that within-class subtype proportions
  stay close to the intended values. Record pool and test counts for the changed class.
- Posterior drift: show an original-to-assigned label table and count the changed labels
  by subtype and split. Verify the change on matched image IDs.
- Limited exposure: show source counts for the previously unseen subtypes and check that
  the matched target pool and test IDs stay fixed.

The current figures cover subpopulation shift only. Source size still needs a learning
or validation check. The pool supports the budget range by construction. Test size still
needs a precision justification for the paired effect sizes of interest. No dataset sizes
or drift grid have been frozen.

## Final CIFAR design review — 4 November 2026

> Historical seven-class design record (4 November 2026). Superseded by the owner-confirmed
> [five-class splits](cifar_data_design/thesis_splits.md). Kept as the audit trail for the choice.

Treat the next approved design as the thesis design. Reopen it only if a check exposes a concrete
validity or precision problem, or an alternative provides a material benefit for a declared question.

### Class selection

Retain the seven-class candidate unless a better matched comparison shows a concrete benefit.
The archived alternatives change both the number of classes and the group definitions, so their
pilot differences cannot identify an effect of the class count. The seven-class task allows five
fine types per class without remapping. Retaining it also preserves a link to earlier CNN evidence.
No comparable current-recipe CNN ranking of all three candidate taxonomies was found in the
task-design pilot. Its results do not justify selecting a task based on where MIS wins.

### Shift levels

The 0.6 level has a structural justification. The source uses two of the five fine types. At
rho = 0.6 the target puts 40% on the two seen types and 60% on the three unseen types, with 20%
per type. This is the unique level that gives a uniform five-type target under even allocation
within each group. It is also feasible at 500 pool and 200 test images per coarse class.
At rho = 0 and 1 the target uses only the seen or only the unseen types, respectively.

As a separate check, the ten archived Random 175-label MIS rows gave mean out-of-fold CNN-feature
domain AUC 0.660 at rho = 0.6 and 0.797 at rho = 1 (0073 ladder, trials 6960–6969,
`subpop_0.6` and `subpop_1.0`, `random_0_175_platform.csv`). These measurements concern the
archived representation and trials. The new manifests verify composition, not separability in
that representation. The uniform-target argument supports 0.6 as a reference case. It does not
establish the best level for locating the onset of weight instability.

### CNN source and test sizes

Read ten archived base source curves (`source_models_112/curves_*_base_112_0.003.json`,
trials 6960–6969). At each minimum validation-loss epoch, validation accuracy ranged from 88.93%
to 94.29% (median 92.68%) and median training accuracy was 99.64%. All curves contain 30 epochs.
Minimum-loss epochs ranged from 16 to 30, with median 19.5. The counts support a usable CNN
baseline under that recipe. These curves do not compare source sizes, validate patience 10 or
show the stability of checkpoint choice under a different validation sample.

For the saved Mac MIS vs MIS split comparison at 175 labels, calculate the per-image correctness
difference on the shared test set. The median across ten trials of the approximate 95% test-only
half-width, computed as 1.96 times the standard deviation of that difference divided by sqrt(1400),
was 1.03 percentage points at rho = 0.6 and 1.27 at rho = 1. These are single-trial precision checks.
They do not include variation across trials or justify a sub-point claim in one trial.
Use a stated minimum effect of interest and the paired trial design to judge adequacy.
The 3,500-image pool gives 35 labels at 1% and 3,500 at 100%. Its effect on acquisition relative
to a different pool size has not been established for the proposed final CNN recipe.

### Drift mechanisms for review

Prioritise the subpopulation construction for the main weighting question. It changes fine-type
coverage at fixed coarse priors, so it probes source support and weight concentration. Keep label
shift if the thesis needs a case where a class becomes rarer or more common while conditional
subtype proportions stay fixed. Keep posterior drift if the thesis needs a case where input
density weights cannot directly correct a changed label rule. For a pure posterior contrast,
compare matched image IDs with and without relabelling. A relabelling can also change the
observed class priors. Report that change. Choose mechanisms for what they distinguish, then
report adverse and null outcomes alongside favourable ones.

The [validation before freeze](cifar_data_design/validation_before_freeze.md) note records
the recomputed CNN pilot and precision checks, plus the proposed checks for remaining decisions.
The [drift literature screening](drift_adaptation/literature_and_candidates.md) records
the first primary-source review and the one-shot questions it motivates.
