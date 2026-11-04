# CIFAR design decisions before recipe tuning

4 November 2026. The 2,800-image run is a feasibility check for one allocation
and one source recipe. It does not select the classes, the split or the learning
rate. Do not start another source run until the purpose and comparison are clear.

## Class scope

Use the seven existing CIFAR coarse classes as the reference candidate. The
archive pilot supports the choice by taxonomy and class balance. Its alternatives
also change the class definitions, so it cannot identify the effect of class count.
The weakest recorded class was reptiles. Review held-out class-wise source and
target development performance and recompute aggregate contrasts leaving one
class out. Inspect a flagged class before proposing an exclusion or replacement.
Do not choose the task from where a method happens to win. A different class count
would require a separate task comparison with stated budget and compute controls.

## Split trade-off

Each seen fine type has 500 official training images. With 20 reserved for seen
target development, source training, source validation and the rho = 0 pool
can together use 480. Examples with two seen types per class and seven classes:

| Allocation | Source train | Source validation | Common target pool maximum |
|---|---:|---:|---:|
| More validation and pool | 2,240 | 560 | 3,920 |
| Current candidate | 2,800 | 420 | 3,500 |
| More source training | 3,080 | 420 | 3,220 |

These rows show feasible trade-offs. A comparison between rows changes more than
one factor. For a source-size check, hold validation and pool fixed. For a pool
check, hold source IDs, absolute label budgets and test IDs fixed. For validation,
compare checkpoint choices on nested validation subsets using the same per-epoch
predictions, where available. Check the result on a common independent development
evaluation set. Do not read the official test to make these choices.

The official test has 100 images per fine type. With two seen types per class,
rho = 0 has a maximum of 1,400 test images. This caps a common test size across
the three shift levels. Rho = 0.6 can use up to 3,500 and rho = 1 up to 2,100 if
condition-specific test sizes are permitted. Use the same test IDs for compared
methods within a condition. Choose the rule and report per-class counts and
uncertainty before opening final test results.

## Source training and update steps

Keep 112 px, patience 10 and the 200-epoch cap as owner choices for this stage.
The source rate 0.003 came from the old 112 px pilot. It is a starting candidate.
In the source run, report the selected epoch, stopping epoch and their optimiser
step counts. The CNN uses a 30-epoch cosine decay with a positive floor. The
current run does not compare step counts or learning rates.

Choose the later update step count separately. Compare update lengths on the same
source checkpoint, acquired batch and development evaluation set. Include equal
and concentrated weights at a small budget. If testing learning rate as well,
state that it is the update rate and hold other factors fixed. Record stability
and development accuracy. Do not transfer the source rate to the update by default.

## Completed 2,800-image feasibility check

One Mac FP32 run restored epoch 36 and stopped at epoch 46 (22 optimiser
steps per epoch). Source validation accuracy was 91.67%. Seen-type target
development accuracy was 95.00% and unseen-type target development accuracy
was 76.79%. These are not size contrasts with the earlier pilot, which used
different validation and target development IDs.

Re-evaluation of the restored checkpoint on official training rows gave
unseen-type accuracy from 33.5% for reptiles to 98.0% for furniture.
Fish reached 58.0% and insects 69.0%. Each class had 200 unseen development
images. See [class-level output](../../results/summary/cifar_source_validation/full_inventory/trial_6960/accuracy_by_class.csv).
This confirms substantial class variation in this trial. Inspect the
selected reptile subtypes and check other trials before deciding whether
the class poses a validity problem. No additional training ran.
