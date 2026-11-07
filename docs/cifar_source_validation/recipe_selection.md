# Step 3 — Source CNN recipe selection

> [!NOTE]
> **Step 3 Closure & Governing Decisions (4 November 2026)**
> Step 3 was formally closed with owner approval on 4 November 2026:
> - **[Decision D-07](../decisions.md#d-07-source-learning-rate):** Selected source learning rate $\text{LR}=0.003$ based on lower mean source validation loss (0.2473 vs 0.2537) and substantially faster stopping (mean 18.7 epochs vs 44.3 epochs) across three matched development trials (`6960–6962`).
> - **[Decision D-08](../decisions.md#d-08-other-source-settings):** Froze ImageNet V1 ResNet-18, 112 px, SGD momentum 0.9, weight decay 0.0005, batch 128, reflection/crop/flip, cosine decay over 480 steps to 0.00003, early stopping patience 10 (200-epoch cap), Mac MPS FP32.

## Fixed for the first comparison

Use ResNet-18, 112 px, patience 10, a 200-epoch cap and the verified five-class
development manifests. Keep the same ImageNet initialisation, source IDs,
validation IDs, target development evaluation IDs, augmentation and FP32
environment across candidates within each trial. Keep official test labels
out of the process.

The 2,000 training and 300 validation images follow the allocation of 200 and
30 images per seen fine type across ten seen types. Each seen fine type also
reserves 20 target development images and 250 main-pool images. This accounts
for all 500 official training images of a seen fine type. It justifies the
allocation and pool feasibility. It does not establish optimal sample sizes.

## Order and outputs

1. **Source learning rate.** Compare 0.001, 0.003 and 0.01 on the same development
   split with the historical SGD recipe held fixed. Use the saved pilot to
   motivate the grid. Check the closest candidates on additional matched trials
   if the first comparison leaves the choice unresolved. Rank by source
   validation loss. Show seen and unseen target development accuracy as a
   transfer check, along with runtime, failures and selected and stopped epochs.
   Plot validation loss and accuracy against optimiser steps, with one curve per
   rate and a marker at the selected checkpoint.
2. **Checkpoint and validation stability.** Save per-epoch source-validation
   predictions. Compare the full 300-image validation decision with stratified
   150-image subsets. Check whether the selected checkpoint and its accuracy on
   the common development evaluation set change materially. Review the
   source training curve for saturation or overfitting. Reopen the allocation
   if the evidence points to a concrete problem.
3. **Other source settings.** Start with batch 128, SGD, momentum 0.9, weight
   decay 0.0005 and the 30-epoch cosine schedule with floor 0.00003. These are
   historical candidates. Record a measurement or applicable primary-source
   convention for each. If the curves show a problem or the available evidence
   fails to justify a consequential setting, test a targeted alternative with
   other settings fixed. State the comparison, criterion and cost before
   running it. Avoid an all-combinations grid.
4. **Decision.** Record the accepted settings, evidence and remaining limits
   in one table. Keep this source recipe separate from the later weighted
   update rate and step-count check.

## First matched trial — 6960

All three Mac FP32 runs completed. The source, validation and target development
IDs match across the runs. The [curves](../../figures/cifar_source_validation/saturation/source_learning_curves.png)
and [checkpoint table](../../results/summary/cifar_source_validation/learning_rate/source_split_01_6960/selected_checkpoints.csv)
come from the saved epoch logs. The full-set minimum-loss epochs were also
recomputed from the saved validation predictions.

Rate 0.003 gave the lowest source validation loss (0.3039). Rate 0.001 gave the
highest unseen target development accuracy (72.08% vs 71.29% at 0.003), but
required 35 epochs rather than 18. Rate 0.01 gave source validation loss 0.3143
and unseen target accuracy 70.10%. This is one trial and does not select a rate.

On the recorded trajectories, reselecting the checkpoint in 100 stratified
150-image validation subsets (15 images per seen fine type, seed 6960) gave
the same epoch as the full set in 29, 33 and 51 subsets for 0.001, 0.003 and
0.01. This measures checkpoint choice on fixed trajectories. It does not
rerun early stopping or measure the target accuracy of the alternate checkpoints.

The follow-up compared 0.001 and 0.003 on two additional matched development trials.
Keep 0.01 as a reported screened candidate. Select by paired source validation
loss, with target development and training cost as checks. The remaining
source settings and checkpoint decision are reviewed before Step 3 closes.


## Follow-up and source-rate decision

All four follow-up runs completed. Compared arms use the same saved source,
validation and target development IDs within each trial. Recomputed the
minimum-loss checkpoint from saved validation predictions for all six runs.

| Source rate | Mean source validation loss | Mean unseen target accuracy | Mean stopping epoch |
|---|---:|---:|---:|
| 0.001 | 0.25366 | 70.56% | 44.3 |
| 0.003 | 0.24733 | 71.42% | 18.7 |

Use 0.003 for the current source recipe. It has lower source validation
loss in two of three trials and a lower paired mean. It also takes fewer
epochs in all three trials. The mean target difference is +0.86 percentage
points, with one unfavourable trial (−0.79, +1.98, +1.39). The 95% t interval
over the three paired trials is [−2.77, +4.48]. Paired validation loss differences
(0.003 − 0.001) are −0.0139, −0.0064 and +0.0013. The selection therefore rests on
lower mean validation loss and the shorter training. Target accuracy does not
distinguish the two rates. This is development evidence from three trials, not
a robust target accuracy claim.

With 100 stratified 150-image subsets per trial, the full-set checkpoint
was selected in 19.0% of subsets at 0.001 and 37.3% at 0.003. Keep the
300-image validation allocation for now. This diagnostic does not measure
alternate checkpoint performance or prove that 300 images is optimal.

[Paired results](../../results/summary/cifar_source_validation/learning_rate/paired_rate_comparison.csv) ·
[training, validation and learning-rate curves for all seven runs](../../figures/cifar_source_validation/saturation/source_learning_curves.png)
(discussed in the [recipe audit](source_recipe_audit.md#does-training-at-2000-source-images-saturate)).
Step 3 closed on 4 November 2026. See the [frozen source recipe](source_recipe_audit.md#frozen-source-recipe). The update rate and update step count remain separate decisions. No additional training was run.
