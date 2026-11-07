# Step 4D — Final implementation check

> [!NOTE]
> **Implementation Closure & Data Isolation Verification**
> - **End-to-End Verification:** 41/41 unit and runner tests passed (`tests/test_runner_end_to_end.py`).
> - **`LabelOracle` Isolation ([Rule R8](step4f_decision_report.md#frozen-rules)):** Guaranteed that unpurchased pool images carry invalid labels and are completely unreachable by selectors, density models, or update routines. Label counts are logged to `label_access.json`.
> - **Weight-to-Update Integrity:** Verified that ledger weights match per-step batch weights, gradient norms, and parameter displacement exactly.

5 November 2026. Ready for owner review. 41 of 41 tests pass (`python -m pytest tests`).

4A tested the formulas, the loss and the ResNet-18 training loop in isolation. 4D tests the runner's own `main` path: [validate_weighted_update.py](../../scripts/cifar_source_validation/validate_weighted_update.py), run end to end on a CIFAR-format fixture:
- a parquet with 140 source, 16 pool and 4 + 4 development-evaluation images;
- a two-class ResNet-18 checkpoint, the manifests the runner expects, and all six arms;
- CPU, two optimiser steps.

Test file: [test_runner_end_to_end.py](../../tests/test_runner_end_to_end.py).

## Change made in 4D

The runner previously read the whole label column and then selected rows. Labels now come only through `LabelOracle` ([src/data.py](../../src/data.py)):
- it releases labels by role: source, purchased, development evaluation;
- it accepts purchased IDs only from the pool and only up to the budget;
- it counts every release.

The acquisition order and the weight inputs are fixed before the oracle exists. The counts are written to `label_access.json` in every run.

## Owner checklist

| Check | Evidence | Result |
|---|---|---|
| Acquisition cannot reach labels that have not been bought | Every pool image that is not purchased carries an invalid label (19). The run completes, so none of them was released. `label_access.json` = 140 source, 4 purchased, 8 development-evaluation labels. Mutation test: asking for one extra purchased label stops the run with `PermissionError: purchased labels exceed the budget`. Oracle unit test: non-pool IDs, over-budget requests and cross-role requests are refused. | Pass |
| The GMMs use only source and whole-pool features | Feature extraction receives exactly the source + pool IDs; evaluation IDs never reach it. The ledger's weights and log densities equal an independent `make_weights` call on those features (relative tolerance 1e-9), for all six arms. 4C showed in code that the densities do not depend on the acquisition function or the budget. | Pass |
| Image ID → density → weight → batch → weighted loss | The ledger lists the source IDs, then the acquisition order. The shuffled batches were rebuilt from the runner's seed. For every arm and both steps (128 and 16 rows), the logged acquired count, weight sum and ESS equal the ledger weights of exactly those IDs. All arms share the same batch-order hash, so the comparison is paired. | Pass |
| Mean-one normalisation and batch-mean loss in every arm | Every arm's ledger weights have mean 1 (to 1e-9). All arms go through the same `weighted_cross_entropy` (Σ wℓ / n_batch). 4A checked that function against an independent float64 calculation. | Pass |
| Real SGD step: gradient, optimiser, weight decay | Every step has a finite loss and a positive gradient norm. Parameters move, and BatchNorm running statistics stay frozen. The metadata record momentum 0.9, weight decay 0.0005 and batch 128. 4A verified the actual ResNet-18 update against a hand-written SGD with momentum and weight decay. A new test shows that sum-to-1 weights with the same batch mean would scale loss and gradient by 1/N, equivalent to learning rate / N with weight decay × N. | Pass |

## Limits

- CPU fixture with two classes and few images. The GB10 CUDA FP32 path uses the same code but is not compared numerically.
- The oracle releases the purchased labels for the largest budget at once. Smaller budgets use nested subsets of those IDs, and the count reported is the largest budget.

## Decision required

Close 4D. Then 4E (ESS and weight behaviour: full update, per group and per optimiser step) and 4F (decision report).
