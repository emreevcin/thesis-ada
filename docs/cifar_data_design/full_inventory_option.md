# CIFAR full inventory option

4 November 2026. Owner direction: use the data more fully, settle the split design
and move to CNN recipe validation. The class scope still needs confirmation.

## Separate data allocation from a controlled experiment

In each trial, assign every included official training image to source training,
source validation or target inventory. Reserve all included official test images
as test inventory. Build each drift condition by drawing matched-size subsets from
the target and test inventories. Keep the source IDs fixed across conditions.
An image outside a condition's draw stays in its inventory. It is not moved into
source training or used to tune settings. Reserve target development evaluation
within the training inventory before drawing any main pools.

The same fixed source and complete target inventory cannot yield both rho = 0 and
rho = 1. The first requires only seen types, the second only unseen types. Using
the entire inventory for each condition would require changing the source or the
drift definition. A full-inventory run can be a separate scale condition.

## Illustrative allocation with five fine types per class

The following counts use the earlier capacity check. They are a feasible example,
not an approved split. Reserve 230 source train and 20 validation images for each
of the two seen types per coarse class. This leaves 250 target-inventory images
from each seen type and all 500 from each of the three unseen types. Reserve all
500 official test images per coarse class as test inventory.

| Scope | Source train | Source validation | Target inventory | Official test inventory |
|---|---:|---:|---:|---:|
| Current seven coarse classes | 3,220 | 280 | 14,000 | 3,500 |
| All 20 coarse classes | 9,200 | 800 | 40,000 | 10,000 |

With this allocation, before development reservations, the common maximum across
rho = 0 and rho = 1 is 500 pool and 200 test images per class, because the seen
types limit rho = 0. Test counts for other contrasts can use more of the test
inventory if they do not require these matched sizes. Recompute feasibility after
reserving development IDs and before selecting budgets. The 20-class option
changes the classification task, absolute label budgets and training cost. Earlier
seven-class results stay development evidence for their own task.

## Priority once class scope is fixed

1. Write and verify the split manifest. Record every image's inventory role,
   condition-specific draws, class counts and allowed label access.
2. Validate the source CNN recipe on development data. Record training length,
   patience, selected epoch and stopping epoch. Use the running source-size
   check as evidence about the old candidate sizes, not as a reason for another
   broad size sweep.
3. Validate the update learning rate and step count on matched equal-weight and
   concentrated-weight arms, including a small annotation budget. Freeze the
   recipe and proceed to main training.

## Implemented seven-class allocation

Keep the current seven coarse classes for CNN recipe validation. Class composition
remains subject to class-wise checks. For each trial, choose two seen fine types per
class and allocate 200 training, 30 source-validation and 20 seen-type target
development images per seen type. Set aside 200 unseen-type target development
images per class. The remaining training images form the target inventory.
Keep all official test images in a separate test inventory.

| Role | Images | Images per coarse class |
|---|---:|---:|
| Source training | 2,800 | 400 |
| Source validation | 420 | 60 |
| Seen target development | 280 | 40 |
| Unseen target development | 1,400 | 200 |
| Main target inventory | 12,600 | 1,800 |
| Official test inventory | 3,500 | 500 |

The 21,000 eligible IDs have exactly one inventory role. For each shift draw,
use a 3,500-image pool and a 1,400-image official test subset to keep counts
constant across shift levels. The 500 pool images per class at rho = 0 use
all remaining seen images. Each source size was chosen to leave enough
images for this pool and for both validation and development evaluation.
The official test inventory is not loaded by the CNN recipe validation.

The seven-class generator option has been retired. Its saved counts and fingerprints remain historical evidence. The current generator implements the [five-class design](thesis_splits.md).
The first source training check uses the fixed 112 px, 0.003, 200 cap and
patience 10 recipe, with cosine decay over 30 epochs. It checks the new
allocation. It does not select the final resolution, source learning rate
or weighted update steps.
