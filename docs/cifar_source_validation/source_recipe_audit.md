# Source CNN recipe audit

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
| Schedule | Cosine per optimiser step to 0.00003 over 480 steps (30 epochs), then hold the floor. Verified saved learning rates. | Cosine decay is established. The exact horizon and floor are controlled thesis choices, not separately tuned. |
| Early stopping | Source-validation cross-entropy, patience 10, strict decrease (equivalent to min_delta 0), cap 200. | Replayed the stopping rule from recorded loss curves. All seven runs stopped by patience. |
| Checkpoint | Restore the first epoch with the lowest recorded source-validation loss. | Recomputed the selected epoch from logits, then checked the restored checkpoint by inference. |
| Randomness and paired inputs | The script seeds model initialisation and a separate generator for shuffling and augmentation with the repeat ID. Source, validation and target development IDs match in order within each split. All comparisons use Mac MPS FP32. | The code pairs the initialisation and random draw sequence across rates within the shared epochs. The historical runs do not store initial-weight or batch-order hashes, so actual equality of those tensors and full device determinism cannot be audited from the files. |

The [ResNet paper](https://arxiv.org/abs/1512.03385) provides precedent for
momentum and CIFAR crop/flip. Its reported weight decay is 0.0001, so it
does not justify the exact 0.0005 value as a reproduced literature setting.
[SGDR](https://arxiv.org/abs/1608.03983) provides the cosine-decay precedent.
The present schedule does not restart.

## Frozen source recipe

The owner closed Step 3 on 4 November 2026. Use the common source recipe
above with initial learning rate 0.003, 112 px and FP32. This rate had the
lowest mean source-validation loss across the three matched development
splits and stopped earlier in each split than 0.001. The remaining values
are fixed settings of the tested recipe. Choose weighted-update settings
separately using development data.
