# CIFAR thesis splits

4 November 2026. The owner confirmed the five-class scope: Fish, Flowers,
Furniture, Insects and Reptiles. Use these verified splits for source CNN
validation. The generation and structural checks passed for trials 6960–6969.
These are development trial IDs.
Reserve separate trial IDs for final confirmation.

## Inventory per trial

| Role | Images | Per class |
|---|---:|---:|
| Source training | 2,000 | 400 |
| Source validation | 300 | 60 |
| Target development, seen fine types | 200 | 40 |
| Target development, unseen fine types | 1,000 | 200 |
| Main target inventory | 9,000 | 1,800 |
| Official test inventory | 2,500 | 500 |

The five selected CIFAR classes contain 15,000 images in total. Each image has
one inventory role. Source training, source validation and seen target
development reserve 200, 30 and 20 images per seen fine type. The remaining
250 images per seen type permit a balanced 500-image-per-class target pool
at rho = 0. The 300 source validation images provide 30 per seen fine type.
Checkpoint stability remains a source-training check.

Target development is split within fine types into disjoint acquisition and
evaluation parts. Each part contains 100 seen-type images. The unseen acquisition and evaluation parts contain 495 and 505 images because the split rounds within each fine type.
These small splits support source transfer checks. Use the separate update development manifest below for update recipe validation.

## Drift conditions

| Condition | Pool | Test | Control |
|---|---:|---:|---|
| Input drift, rho = 0 / 0.6 / 1 | 2,500 each | 1,000 / 2,500 / 1,500 | Same source IDs and balanced coarse priors |
| Label shift, selected class rarer or more common | See capacity table below | See capacity table below | Matched-size nearly balanced control on seen types |
| Posterior drift, reciprocal label swap | 2,500 | 1,000 | Same IDs with original labels |

For label shift, rotate the selected class across trials. Sample source and
target images from the same two seen fine types in each class with equal
within-class subtype proportions. This implements a shared conditional
sampling rule. The empirical image distributions need not be identical in
finite samples. Keep acquisition blind to labels. See
[Lipton et al.](https://proceedings.mlr.press/v80/lipton18a.html) for the
distribution-level assumption.

| Ratio of selected class to each other class | Main pool | Official test |
|---|---:|---:|
| 1:2 | 2,250 | 900 |
| 1:5 | 2,100 | 840 |
| 1:10 | 2,050 | 820 |
| 2:1 | 1,500 | 600 |
| 5:1 | 900 | 360 |
| 10:1 | 700 | 280 |

The 500-pool and 200-test cap per seen coarse class binds at the most common
class. Each variant has a same-size control. When a fully balanced control
would give an odd count per class, distribute counts in pairs to keep the
two seen fine types equal. Main CNN coverage of all six cases is not yet
committed. Prioritise the three rare cases and use a common-class case as a
directional check if compute permits. Use equal absolute budgets for any
direct comparison across severity or direction.

For posterior drift, swap one seen fish fine type with one seen reptile fine
type. Choose the lower fine label ID among the two seen types in each class
as a deterministic rule that does not use model outputs. This is a synthetic
label policy change. It preserves the class counts and changes 500 pool and
200 test labels. The unchanged condition uses identical images. The other
three classes have unchanged labels. Report affected-type and unaffected-type
accuracy separately.

Within each condition, methods share pool and test IDs and absolute budgets.
Use stable IDs and keep pool labels out of acquisition. The generated manifest
stores labels for simulation and auditing. The acquisition entry point must
receive only the image IDs or features, with labels released only for purchased
IDs. Do not use the official test for tuning.

[Generator](../../scripts/cifar_data_design/generate.py) ·
[Input drift counts](../../results/summary/cifar_data_design/thesis/trial_6960/class_and_subtype_counts.csv) ·
[Label and posterior counts](../../results/summary/cifar_data_design/thesis/trial_6960/drift_class_counts.csv)

Generate with `python scripts/cifar_data_design/generate.py <cifar_parquet_directory> --trial 6960`.
No CNN training was run for this design.


## Comparing methods when drift conditions have different sizes

The main comparison is between acquisition functions within each drift. Share the source
checkpoint, target pool, annotation count, update recipe and test IDs across compared
methods in that condition. For a weighting comparison, also share the acquired IDs.

Input drift keeps the pool count fixed and changes the fine-type mixture. Test sizes differ
to use all eligible official test images at each exact mixture. Use paired method differences
and report their uncertainty within each condition. Test sizes affect precision.

Label shift has its own equal-size balanced control. Each shift and its own control have equal counts. The 2,500-image no-shift input pool is a different condition. Posterior drift uses
identical IDs in its control and changed arms, so the label rule is the only change.

Report absolute label counts and pool fractions. A common percentage can buy different
counts across the drift families. If a later claim compares method effects across families,
define the comparison and use matched absolute budgets where feasible. Do not attribute
a difference across families to drift alone when the pool or labelling rule also changes.

## Class-dependent input drift

Add one matched comparison within input drift. The uniform control has 60%
unseen fine types in every class. The class-dependent condition uses
0%, 40%, 70%, 90% and 100%. Both have 60% unseen images overall, five equal
coarse priors, 2,500 pool images and 1,000 test images. Reuse the existing
uniform rho = 0.6 pool exactly. Use a 200-per-class subset of its existing
test for the matched comparison. Retain the original 2,500-image test for
the standalone uniform condition.

Keep source training and validation IDs fixed. Use the same per-type image
orders in both target draws so the smaller draw for a type is nested in
the larger draw. The matched test uses the same count rule as the pool.
Rotate the five severity slots across the five coarse classes. Over ten
development trials each class receives each severity twice. This keeps severity from being tied to one particular class.

The mechanism question is whether acquisition allocates labels to the classes
with less source coverage, and whether weighting helps the affected classes
without a material cost to the others. Use equal absolute budgets within the
matched contrast. Compare selected class and fine-type counts against pool
counts, then report class-wise accuracy and paired differences. Also report
realised acquired weight share and ESS in weighted arms. Use true class
and fine-type IDs only for the simulation and post-selection analysis.
Do not infer a detector of class-dependent drift from this comparison.

[Measured counts](../../results/summary/cifar_data_design/thesis/trial_6960/matched_input_counts.csv) ·
[Target pool figure](../../figures/cifar_data_design/thesis/trial_6960/cifar_class_dependent_input_shift.png)


The severity levels meet three design constraints. Include an unchanged class
and a fully shifted class. Assign five distinct levels. Match the uniform
control's 60% overall unseen share. With 500 pool images per class,
0 + 200 + 350 + 450 + 500 = 1,500 unseen images, the same as 5 × 300
in the uniform control. Equally spaced levels between 0% and 100% would
average 50%. The intermediate levels are a feasible design choice, not
empirically optimal. Claude Code recommended distinct levels so the maximum
would not occur twice. The 200-per-class matched test is the largest balanced
test compatible with the unchanged class's two seen fine types. Both arms use
this count. The design changes the dispersion of the assigned levels while
holding their mean fixed. It does not hold CNN feature separability fixed.
[Fine-type audit](../../results/summary/cifar_data_design/thesis/trial_6960/matched_input_subtype_counts.csv).


## Update development capacity and metrics

Use update development manifests only on development trials 6960–6969. Take
the would-be target pool of each development trial and reserve 100 seen and
100 unseen images per coarse class for evaluation. The evaluation sets contain
500 seen and 500 unseen images, with no IDs in the corresponding acquisition
pools. The acquisition pool contains 2,000 images at each uniform input level.
Label-shift development pools are derived from the remaining seen images.
For 1:10 rarity, there are 40 rare and 400 per other class, totalling 1,640.
Even the smallest reverse pool has 560 images. All can support a 250-label
update. Do not report development trial outcomes as final confirmation.
The official test is excluded. Different development and confirmation trial
IDs do not guarantee disjoint pool image IDs. Measure that overlap before
claiming an image-disjoint evaluation. Final confirmation uses the fixed
official-test boundary and no recipe selection on its outcomes.

Use balanced seen evaluation for development label-shift checks. Estimate
per-class recall from 100 images per class. Combine recalls with the
construction's target class priors to estimate target accuracy. Use known
priors only in this scoring diagnostic. The selector and weight estimator
must not receive them. Varying evaluation priors on a fixed set does not
replace varying the acquisition pool, which changes the selected batch.
For the final rare-class diagnostic, also evaluate the fixed balanced
official seen-type reference (200 per class) with the same checkpoint.
Report this recall separately from accuracy on the shifted test. This
avoids relying on only 20 rare-class examples at 1:10.

Validate the update recipe at small, 250-label and high-budget points on the
development pools. Include equal and concentrated weights on the same
acquired IDs. Record steps, effective passes, ESS and failed updates. The
largest input development pool has 2,000 images, so the 2,500-label main
endpoint still exceeds the development capacity. Record that limitation
unless a separate high-budget check covers it.

- Input drift: overall accuracy, mean class recall, seen and unseen accuracy.
- Label shift: target-prior accuracy, mean class recall, changed-class recall,
  per-class accuracy and acquired class coverage.
- Posterior drift: affected and unaffected accuracy, mean class recall and
  changed-label coverage among acquired images.
- All: absolute and fractional budget, paired method differences and confidence
  intervals. Separate test-sampling and trial variation where possible.

Claude Code supported the development-only manifest and balanced evaluation
with prior-weighted scoring. The chosen capacity is larger than its compact
example so 250 acquired labels do not consume the entire development pool.

[Development counts](../../results/summary/cifar_data_design/thesis/trial_6960/update_development_counts.csv)
