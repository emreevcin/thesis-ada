# CIFAR source size development check

> [!NOTE]
> **Historical 7-Class Exploration (Pre-Freeze Development Evidence)**
> This document records the preliminary source size exploration on 4 November 2026 under the archived 7-class configuration (14 seen fine types; 1,120 vs 2,240 vs 3,220 candidates).
> It has been superseded by the five-class [Source Capacity Protocol](source_capacity_protocol.md) and [Decision D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid), which froze source training at $N_S = 2,000$ images across five coarse classes to protect the $N_P = 2,500$ target pool.

Historical seven-class development evidence. The 2,240 and 3,220 candidates
below are not the current five-class allocation. See the [5 November source
capacity audit](source_capacity_protocol.md) before using these counts.

4 November 2026. Start with one matched development repeat (6960). Compare nested
1,120 and 2,240 source training images. Keep the 280 source validation images,
the 1,400 target development images from unseen fine types and the ImageNet
initialisation fixed. Target development images are drawn from official training
rows outside the source, validation and all candidate pools. The official CIFAR
test is not loaded by this run.

Use the archived 112 px and 0.003 recipe as a controlled starting point, with
source-validation-loss early stopping, patience 10 and a 30-epoch cap. Both
sizes use 128 images per mini-batch, SGD, momentum 0.9, weight decay 0.0005,
cosine annealing and Mac MPS FP32. The comparison holds the epoch schedule
rule fixed. A larger source set therefore takes more steps per epoch. Record
both the selected and stopping epochs. Evaluate target development only after
restoring the source checkpoint. This is a first paired check, not a final
size decision or an optimisation of the CNN recipe.

## Result and next decision

The first matched repeat finished. The 1,120-image model restored epoch 22
and hit the 30-epoch cap before patience expired. The 2,240-image model
restored epoch 17 and stopped at epoch 27 after patience expired. Source
validation accuracy was 91.43% and 95.00%. Unseen-type target development
accuracy was 72.29% and 76.71%, a difference of +4.43 percentage points.
These are development measurements for one repeat.

The larger size adds 80 images for each of the 14 seen fine types and keeps
the class and subtype balance. It doubles training examples per epoch
and increases optimiser steps from 9 to 18 per epoch. The result compares
two source training setups. It does not isolate sample size at equal steps.

Before choosing a size, repeat the comparison with a cap that lets patience
act. Start with a 100-epoch cap as a candidate and specify the cosine decay
horizon separately. Increasing the cap and stretching cosine at the same
time changes the learning-rate trajectory. Check that the selected source
recipe is adequate for both sizes on matched development trials. Consider an
equal-step comparison if the observed gain needs to be attributed to extra
images rather than extra updates. The final test stays excluded.

The source learning rate and the later weighted-update learning rate are
separate decisions. The weighted-update check must include equal and
concentrated weights on the same acquired batch, especially at small budgets.

## Longer cap check

Owner approved a 200-epoch cap. Keep patience 10. Decay from 0.003 to
0.00003 over 30 epochs and hold that floor if training continues. The small
positive floor allows further updates without restarting the cosine schedule.
This is a development choice. It differs slightly from the earlier cosine
schedule to zero. Run both sizes again on the same development repeat and
record the results separately under `trial_6960_cap_200`.

## Larger source option

The owner wants to test a larger source set if 2,240 images do not provide
an adequate starting model. The current manifest leaves 230 training images
per seen fine type after reserving the 250 pool images at rho = 0 and the
20 source validation images. This permits a balanced maximum of 3,220 source
training images across 14 types with the current splits held fixed. If more
source data is warranted, compare a nested 3,220-image source set with the
2,240-image set on matched development trials. Use the same recipe and IDs
for validation and target evaluation. Decide using a practical performance
margin and stability across trials. If the source pool geometry changes,
recompute the capacity before running.
