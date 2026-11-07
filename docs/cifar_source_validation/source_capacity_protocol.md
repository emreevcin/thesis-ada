# Source size and validation capacity audit

> [!NOTE]
> **Governing Protocol & Evidence for Decision [D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid)**
> - **Empirical Evaluation:** Evaluated nested source sizes 2,000 vs 3,000 on GB10 FP32 across three development trials (`6960–6962`).
> - **Trade-Off & Finding:** While 3,000 source images yielded a +2.13 pp gain in unseen accuracy, unseen loss did not change (-0.001) and it consumed images from the seen-type inventory, shrinking the balanced target pool from 2,500 to 1,500 images.
> - **Formal Decision ([D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid)):** Retained $N_S = 2,000$ source images and $N_{\text{val}} = 300$ validation images to protect the full $N_P = 2,500$ target pool capacity and the common 8-budget fractional grid (%1 to %100: 25 to 2,500 labels).

5 November 2026. Owner requested a source-size check before fixing the weighted
update. The historical 2,240/3,220 proposal concerned seven coarse classes and
14 seen fine types. It is not a current five-class decision.

## Counts and the constraint

The current five classes each have two seen fine types. There are 500 official
training images per fine type. The current allocation per seen fine type is
200 source training, 30 source validation, 20 earlier target development and
250 main target inventory. These sum to 500. Thus enlarging source while keeping
every existing allocation fixed is impossible. Source data does not come from
unused copies of the same images.

Compare nested source sizes 2,000, 2,240 and 3,000, or 200, 224 and 300 images
per seen type. The 2,240 candidate tests the owner's proposed modest increase.
The 3,000 candidate tests a larger, balanced 50% increase. Neither is claimed
optimal. The old seven-class maximum 3,220 does not transfer to this allocation.

Create separate development audit IDs. Preserve the frozen original manifests.
Take additions from the current seen development pool, with the same additions
nested within types. Keep the original 300 source-validation images and both
500-row target-development evaluation sets fixed. Reserve a further 200 rows
from the seen development pool as a validation audit, 20 per seen fine type.
The extra 200 are never used for training or early stopping. The common seen
development pool left after these reservations contains 800 rows, 80 per seen
fine type. It can still support 25- and 250-label uniform-input diagnostics.
This does not establish 250-label capacity for every label-prior variant.

| Source candidate | Per coarse class | Per seen fine type |
|---|---:|---:|
| 2,000 | 400 | 200 |
| 2,240 | 448 | 224 |
| 3,000 | 600 | 300 |
| Fixed source validation | 60 | 30 |
| Independent validation audit | 40 | 20 |
| Fixed seen evaluation | 100 | 50 |
| Common seen development pool | 160 | 80 |

At the largest source, these roles use 480 rows per seen type. The other 20
belong to the earlier target-development inventory. Unused additions at the
smaller source sizes stay reserved rather than entering their common pool.
The unseen evaluation remains 100 per coarse class across the three unseen
fine types with the original manifest's integer rounding.

## Training and selection

First run development split 6960, then assess whether the comparison needs the
other two source splits. Run all size arms on GB10 FP32, with TF32 disabled.
Do not mix the old Mac results with GB10 results as a paired size comparison.
Reuse the frozen source recipe: ImageNet V1 ResNet-18, 112 pixels, SGD,
LR 0.003, momentum 0.9, weight decay 0.0005, batch 128 and source augmentation.
Keep cosine decay at 480 optimiser steps for every size, then hold 0.00003.
Use original 300-row validation loss, patience 10 epochs and cap 200 epochs.
Restore its best checkpoint. The extra audit set does not affect stopping.

The number of steps per epoch differs. This compares practical source-training
recipes at fixed learning-rate horizon, not data size at equal realised compute.
Record actual steps, source learning curves and restored-checkpoint target metrics. If a larger arm improves,
do not attribute the whole difference to added images without that qualification.

Save every epoch's predictions on both validation sets. Compare the selected
epochs under 300-row and combined 500-row loss, and bootstrap the saved rows
within fine type to assess selection sensitivity. This sensitivity check is
conditional on the trajectory stopped by the original 300-row criterion. It
does not show how long training would continue under 500-row stopping.
The independent 200-row audit
also checks the restored checkpoint. This does not prove that 300 or 500 is a
universal sufficient size. Report uncertainty and any different selected epoch.

Report seen/unseen target development loss and accuracy on identical IDs.
Do not choose a source size because a weighting arm wins there. Inspect source
loss, target transfer, validation sensitivity and the resulting capacity for
every planned drift. Present the measured trade-off to the owner before
replacing the frozen splits or invalidating current source checkpoints.

The allocation report must include every label-shift direction and severity.
For example, adopting both 3,000 source and 500 validation labels would leave
only 224 images in the reverse 10:1 development pool after the fixed evaluation
reserve. That cannot validate a 250-label update for that condition. This is a
capacity constraint, independent of CNN accuracy. The extra 200-row validation
audit is a temporary diagnostic reservation; whether to include such rows in
the final validation allocation remains undecided.

Weighted-update training waits for this audit. Its runner is prepared but has
not been launched. Official-test images and labels remain excluded.

## Review

A separate read-only reviewer checked source nesting, role separation and the
fixed optimiser-step cosine horizon. No blocking issue was found. The review
identified two reporting limits: target transfer is measured at the restored
checkpoint, not every epoch; and validation-selection sensitivity is conditional
on the original stopping trajectory. Both limits are stated above. Agent review
does not establish that the source size is sufficient.

## Setup decision for the main experiment

5 November 2026. Owner confirmed. The tracked summary was
regenerated from the saved logits of all nine runs (trials 6960–6962 × three
sizes) by [analyse_source_capacity.py](../../scripts/cifar_source_validation/analyse_source_capacity.py).
The earlier summary omitted 6962. Every metric matches its run's `result.json`.

| Trial | Size | Selected / stop epoch | Validation loss (300) | Audit loss (200) | Seen accuracy | Unseen accuracy | Unseen loss |
|---:|---:|---|---:|---:|---:|---:|---:|
| 6960 | 2,000 | 10 / 20 | 0.317 | 0.326 | 89.0% | 69.4% | 0.978 |
| 6960 | 3,000 | 20 / 30 | 0.204 | 0.230 | 91.6% | 71.4% | 0.997 |
| 6961 | 2,000 | 13 / 23 | 0.174 | 0.140 | 93.6% | 66.2% | 1.207 |
| 6961 | 3,000 | 8 / 18 | 0.157 | 0.114 | 95.0% | 67.8% | 1.155 |
| 6962 | 2,000 | 7 / 17 | 0.253 | 0.137 | 93.0% | 66.8% | 1.114 |
| 6962 | 3,000 | 8 / 18 | 0.236 | 0.081 | 93.6% | 69.6% | 1.142 |

Seen and unseen evaluation use 500 rows each. The 3,000-image arm has lower
source validation and audit loss and higher unseen accuracy in all three trials.
The paired mean unseen accuracy difference is +2.13 pp, 95% t interval
[+0.62, +3.65] over three trials. Within each trial the image-bootstrap
interval includes zero (+2.0 [−1.0, +5.0], +1.6 [−1.0, +4.2], +2.8 [−0.2, +6.0]).
Unseen cross-entropy does not agree: it is higher for 3,000 in 6960 and 6962,
paired mean −0.001 [−0.110, +0.108]. The larger source therefore gives a
modest accuracy gain with no measured loss gain on unseen types.
[Checkpoint metrics](../../results/summary/cifar_source_validation/source_capacity/checkpoint_metrics.csv) ·
[paired differences](../../results/summary/cifar_source_validation/source_capacity/paired_source_size_differences.csv) ·
[validation sensitivity](../../results/summary/cifar_source_validation/source_capacity/validation_sensitivity.csv) ·
[allocation capacity](../../results/summary/cifar_source_validation/source_capacity/allocation_capacity.csv).

![Source size learning curves](../../figures/cifar_source_validation/source_capacity/training_and_validation.png)

*Columns: repeats 1–3 (development splits 6960–6962). Rows: augmented training loss (log scale) and validation loss. Green ramp: 2,000 / 2,240 / 3,000 source images. Solid: 300-image validation set used for stopping. Dashed: the separate 200-image check set. Dots: restored checkpoints.*

All sizes fit the augmented training set to a similar loss. The 3,000-image arm settles on a lower validation and audit plateau. This is the pattern expected when the source is limited by data rather than by optimisation. See also the [saturation check](source_recipe_audit.md#does-training-at-2000-source-images-saturate).

Validation-size sensitivity for the 2,000-image arm: under 1,000 within-type
bootstrap resamples of the 300 rows, the original epoch is reselected in 29%,
76% and 43% of resamples. The median excess validation loss of the resampled
choice is at most 0.008 and its 97.5th percentile at most 0.027. Combining with
the 200 audit rows does not lower the excess materially (median at most 0.0044).
The 300-row validation set can move the selected epoch but changes the selected
checkpoint's loss only slightly on these trajectories. The 2,240-image arm is an
intermediate diagnostic and is not needed for the allocation decision.

The main experiment nevertheless retains 2,000 source-training images. Under
the frozen five-class fine-type allocation, increasing source training to
3,000 consumes rows from the seen-type target inventory. It therefore reduces
the balanced input-drift pool and cannot preserve both the 2,500-image pool
and the complete 1%--100% budget curve. Using 3,000 would change the pool
estimand and make the high-budget comparison incomparable with the approved
pool construction. This is a protocol-capacity decision, not a claim that
2,000 is the best standalone source-training size.

Frozen allocation for the main CIFAR comparison (owner confirmed 5 November 2026).
The budgets are 1%, 5%, 10%, 20%, 40%, 60%, 80% and 100% of the 2,500-image pool,
which matches the scope's low-budget candidates and high-budget grid:

- 2,000 source-training images, balanced across the five classes;
- 300 source-validation images, kept separate from training and target data;
- 2,500-image target pool for the balanced input-drift conditions;
- 25, 125, 250, 500, 1,000, 1,500, 2,000 and 2,500 acquired-label budgets;
- the drift-specific official-test capacities already recorded in
  [`thesis_splits.md`](../cifar_data_design/thesis_splits.md).

The 3,000-image source checkpoint remains a development sensitivity result. It
must not be mixed into the main weighting comparison, because changing source
size also changes the source/acquired mixture and the weighting denominator.
