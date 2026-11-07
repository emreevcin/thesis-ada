# Source CNN recipe audit

> [!NOTE]
> **Governing Audit for Decisions [D-07](../decisions.md#d-07-source-learning-rate) and [D-08](../decisions.md#d-08-other-source-settings)**
> - **Audit Scope:** Audited seven saved source runs across three development splits (`6960–6962`), verified 204 prediction files, and confirmed model saturation on 2,000 source images (98.6–99.5% train accuracy, validation loss plateau).
> - **Frozen Settings:** ImageNet V1 ResNet-18, 112 px, initial SGD learning rate 0.003, momentum 0.9, weight decay 0.0005, batch 128, cosine schedule over 480 steps to 0.00003, early stopping patience 10 (200-epoch cap), Mac MPS FP32.

4 November 2026. Audited seven saved source-rate runs across three five-class
development splits. Recomputed loss and accuracy from 204 saved prediction
files and checked learning-rate progression, stopping and checkpoint choice.
Loaded the seven saved checkpoints and verified their validation loss and
accuracy by fresh inference. No training was repeated.

| Setting | What was used and checked | Basis |
|---|---|---|
| Architecture | ImageNet V1 ResNet-18, five-output linear head, all parameters trainable. All seven saved checkpoints have the expected head. | Common model for all source-rate arms. Downstream acquisition and weighting arms must reuse the same selected source checkpoint per repeat. |
| Optimiser | SGD, momentum 0.9, weight decay 0.0005. Recorded configuration matches across arms except for initial rate. | SGD with momentum 0.9 is a ResNet precedent. The exact decay is the historical common setting. It was held fixed and not independently tuned. |
| Batch | 128, with the final batch of 80 retained. The 2,000 source images give 16 optimiser steps per epoch. | Common batch schedule. Verified steps against the logs. No batch-size ranking is claimed. |
| Preprocessing | RGB divided by 255. Training uses reflection padding of four pixels, random 32-pixel crop and horizontal flip with probability 0.5. Training and evaluation use bilinear resizing to 112 and ImageNet channel normalisation. | Crop and flip follow a CIFAR ResNet precedent. Reflection, resize and normalisation are specified choices. Evaluation uses no random transformations. |
| Schedule | Cosine per optimiser step to 0.00003 over 480 steps (30 epochs), then hold the floor. Verified saved learning rates. At the frozen rate 0.003 all three runs stopped at epochs 17–21, before the horizon; the last recorded rates were 0.00106, 0.00064 and 0.00121, and the restored epochs 7–11 lie earlier still. In practice the source models use a truncated cosine, and the floor is never reached. The 0.001 runs stopped at epochs 35–53 and did reach the floor. | Cosine decay is established. The exact horizon and floor are controlled thesis choices, not separately tuned. The rate comparison therefore compares rates under different realised schedule fractions. That is part of the tested recipe, not a separate effect. |
| Early stopping | Source-validation cross-entropy, patience 10, strict decrease (equivalent to min_delta 0), cap 200. | Replayed the stopping rule from recorded loss curves. All seven runs stopped by patience. |
| Checkpoint | Restore the first epoch with the lowest recorded source-validation loss. | Recomputed the selected epoch from logits, then checked the restored checkpoint by inference. |
| Randomness and paired inputs | The script seeds model initialisation and a separate generator for shuffling and augmentation with the repeat ID. Source, validation and target development IDs match in order within each split. All comparisons use Mac MPS FP32. | The code pairs the initialisation and random draw sequence across rates within the shared epochs. The historical runs do not store initial-weight or batch-order hashes, so actual equality of those tensors and full device determinism cannot be audited from the files. |

The [ResNet paper](https://arxiv.org/abs/1512.03385) provides precedent for
momentum and CIFAR crop/flip. Its reported weight decay is 0.0001, so it
does not justify the exact 0.0005 value as a reproduced literature setting.
[SGDR](https://arxiv.org/abs/1608.03983) provides the cosine-decay precedent.
The present schedule does not restart.

## Does training at 2,000 source images saturate?

5 November 2026. Checked from the saved curves, plus fresh inference with the
restored checkpoints on the 2,000 source-training images, without augmentation.

![Source learning curves at 2,000 source images](../../figures/cifar_source_validation/saturation/source_learning_curves.png)

*Columns: repeats 1–3 (development splits 6960–6962). Rows: augmented training loss (log scale), validation loss on 300 images (axis cut at 0.8), and the learning rate in each epoch. Blue ramp: source learning rate 0.001 / 0.003 / 0.01. Dots: restored checkpoints. Lines end at the patience stop. Dotted lines: end of the 480-step cosine and the 0.00003 floor.*
[Figure script](../../scripts/cifar_source_validation/plot_source_saturation.py) ·
[restored-checkpoint fit table](../../results/summary/cifar_source_validation/saturation/restored_checkpoint_fit.csv).

| Trial | Rate | Restored epoch | Source-train accuracy / loss | Validation loss at restore | Validation loss range over the remaining epochs |
|---:|---:|---:|---|---:|---|
| 6960 | 0.003 | 8 | 98.65% / 0.062 | 0.304 | 0.308–0.335 |
| 6960 | 0.001 | 25 | 98.65% / 0.078 | 0.318 | 0.319–0.324 at the floor |
| 6961 | 0.003 | 11 | 99.45% / 0.026 | 0.183 | 0.185–0.195 |
| 6961 | 0.001 | 43 | 98.50% / 0.061 | 0.189 | 0.190–0.193 at the floor |
| 6962 | 0.003 | 7 | 98.85% / 0.051 | 0.255 | 0.265–0.290 |
| 6962 | 0.001 | 35 | 98.60% / 0.064 | 0.254 | 0.255–0.258 at the floor |

- The source-training fit is essentially complete at the restored checkpoint, with 98.6–99.5% training accuracy.
- After the restored epoch, validation loss is flat or rises slightly in every run. None of the ten patience epochs improves on it.
- The 0.001 runs reached the 0.00003 floor and stayed there for 5–23 epochs. They plateau at the same validation loss as the truncated 0.003 runs. The 6960 run at 0.01 reached 0.314.
- Within each trial, three different realised schedules end at the same validation loss level. This indicates that the 2,000-image source model is limited by its data, not by unfinished optimisation.
- The source-size audit supports the same reading: 3,000 images lower validation loss in all three trials (0.204 / 0.157 / 0.236).

Not tested: 0.003 with a completed anneal, for example patience counted only after the 480-step horizon. The 0.001 evidence makes a large gain unlikely but does not measure it.

## Frozen source recipe

The owner closed Step 3 on 4 November 2026. Use the common source recipe
above with initial learning rate 0.003, 112 px and FP32. This rate had the
lowest mean source-validation loss across the three matched development
splits and stopped earlier in each split than 0.001. The remaining values
are fixed settings of the tested recipe. Choose weighted-update settings
separately using development data.
