# Thesis experiment scope

Owner approved on 4 November 2026.

## Goal

Build the experiment pipeline that will produce the thesis results. The owner must be able to trace a result from the test predictions back to the data split, selected images, weights, source checkpoint and update settings.

## Study

- Use ResNet-18 on two datasets. Use constructed CIFAR-100 shifts for the main study. The selected compact task uses Fish, Flowers, Furniture, Insects and Reptiles. See [class decision](cifar_data_design/class_scope_and_test_size.md#decision-after-independent-review--five-classes). Use PACS to look for natural-shift conditions that the CIFAR construction may miss. Source–target separability is a candidate diagnostic. The earlier PACS observation is exploratory.
- RQ1. How does each acquisition function compare with Random when the update uses only acquired labels or also uses source labels?
- RQ2. How should source and acquired target examples be weighted when updating the CNN under shift? Use equal weights, IW, MIS and MIS split as reference arms. The matched-share contrast separates a change in the total acquired weight share from a change in weights within the two groups.
- Keep selection blind to target labels. Count the purchased labels. Record tuning label access separately. Keep the final test outside all fitting and setting choices.
- Choose the thesis role of PACS based on the quality of the experiment and what it adds. A reliable result on a problem absent from CIFAR can warrant a dedicated section. Record all tested pairs and the reason for the coverage selected for the thesis.

## Supervisor feedback as relayed by the owner

- The supervisor asked for early stopping with patience 10 during the transition to the CNN. The maximum epoch count, validation metric, and applicability to target updates remain open. The value 200 was an example. Record the epoch at which training stops and the epoch of the restored checkpoint separately. A fixed 30-epoch run with best-checkpoint restoration does not implement early stopping.
- The supervisor asked to see whether the CNN continues to improve after a 20% label budget. The owner chose 20%, 40%, 60%, 80% and 100% for the high-budget comparison with source plus acquired labels. Use the main comparison figure for this question. Report both label counts and fractions. At 100%, share the result across selectors only if the inputs and training settings are identical. Keep at least one genuinely small budget for the separability question. The candidate low-budget points are 1%, 5% and 10%. The exact subset remains open.
- Retain acquisition functions with a clear role in the literature or the comparison. The exact subset remains open.

## Validate the data sizes before freezing the protocol

- Source training size changes the starting model. Check the source learning curve and the per-class counts. Keep source validation separate and record how its size supports checkpoint choice.
- Target pool size changes the options available to an acquisition function. To check sensitivity to pool size, hold the source model, absolute label budgets, update recipe and test set fixed. Report counts and pool fractions. Check that a pool can support the intended high budgets.
- Test size changes measurement precision. Use class counts and the precision of paired comparisons to justify it. Keep the final test fixed and out of all size, recipe and budget choices. Use development data or a design calculation for these checks.
- Decide separately which of these need a measured sensitivity check and which can be justified by counts and precision. Exact sizes and checks remain open.

## Update recipe and weight diagnostics

- Historical recipe: SGD, momentum 0.9, weight decay 0.0005 and a cosine schedule over a fixed number of optimiser steps per run. These values are candidates only. Justify the optimiser, momentum, weight decay, schedule, learning rate and update length with relevant evidence or a cited convention whose applicability is explained. Choose settings on development data, separate from the final test. Freeze the rule before the main comparisons. Record steps, batch size, examples processed and effective passes. State what is held fixed across arms and what varies by budget.
- Check a small set of candidate learning rates and update lengths on equal weights and a concentrated-weight arm, using the same checkpoint and selected IDs. Use comparable cosine schedules. Record non-finite steps, failed runs and validation performance. Choose a shared recipe with evidence that it trains the compared arms. Where stability depends on the recipe, retain the failure in the record and qualify the comparison.
- Implement the density ratio r and the effective sample size (ESS) as separate calculations. Check both with known-answer tests. Compute ESS from the actual weights, after clipping and normalisation where applicable. Save full-update ESS and its fraction of the training set. At each optimiser step, log ESS and its fraction of the batch using the weights that actually enter that step, along with the realised target weight share. If an arm uses resampling, document sampling concentration separately from the loss-weight ESS.
- Keep one readable path for training, weighting and evaluation. Review the running archive jobs as their outputs become available. Carry over an existing result without retraining when its saved inputs and settings match the approved comparison and its required diagnostics can be verified or reconstructed. Record the source and the checks. If essential settings or records differ, use the result as development evidence or rerun only the needed cells.

## MIS reference

Use the published MIS balance formula with two Gaussian mixture models (GMMs) in the same CNN feature space.

1. Fit the source GMM on source training features and the acquired GMM on selected target features. Class labels do not enter either fit. Use $p_A$ for the acquired density and reserve $p_T$ for the full target pool.
2. Evaluate both densities on each image used in the update. Let n_S and n_A be the source and acquired counts, with N = n_S + n_A. Compute the raw weight as $p_A(x) / [(n_S/N) p_S(x) + (n_A/N) p_A(x)]$. Record both log densities, the raw weight and the weight used in training. See the [estimand and assumptions check](importance_weighting/validation_plan.md#weighting-estimand-and-assumptions).
3. Choose the feature dimension, GMM component count and covariance type on development data. Record the selection rule and how it handles failed fits. Keep the final test out of those choices.

If the acquired batch is too small to fit a reliable target GMM, record the failure. A GMM fitted on the full unlabelled pool can then be tested as a separate variant. The archived domain-classifier ratio can serve as a separate comparison when useful.

## Evidence before the main runs

| Question | Evidence for owner review |
|---|---|
| Are the data splits usable? | Source, tuning, pool and test counts by class, image IDs, and split overlap and duplicate checks. |
| Does the source CNN learn? | Training and validation curves, source validation metrics by class, checkpoint choice and its recorded rule. |
| Is the update recipe adequate for the comparison? | Paired development results for the planned settings. Record precision, BatchNorm, augmentation, learning rate, steps, passes and failure status. State which factors are held fixed within each comparison. |
| Are the weights implemented as intended? | Hand-calculated examples and one traceable batch showing raw ratios, final weights, acquired weight share, ESS and the loss passed to the optimiser. |
| Does the reported result follow from the run? | A run record that links the code version, split, checkpoint, selected IDs, configuration, predictions and metrics. Keep failed runs in the record. |

## Contribution decision

Start with a measured problem in the existing acquisition or update procedure, or a problem documented in primary literature that can occur in this setup. For a literature-led problem, check whether it occurs here before testing a remedy. The search can cover any budget or shift in scope. Compare a targeted response with the simplest relevant control. A contribution candidate must state the problem, its practical consequence, what prior work already provides, the proposed change, and the result that would rule it out. Independent reviews can propose candidates during scope work and as results arrive. Investigate anomalies and plausible alternatives using saved evidence, independent agents and primary literature. Consider alternatives beyond IW and MIS if they address the same measured problem. Add a method or experiment only after owner approval.

## Optional extension — FixMatch-style updating

Consider this extension only after the core CNN comparisons and their checks are complete, if time remains and the owner approves. Ask whether a small acquired batch plus the unlabelled target pool reaches a pre-specified accuracy target with fewer purchased labels than supervised updating at a larger budget.

Compare FixMatch-style and supervised updates at the same small budget, using the same source checkpoint, acquired IDs and test split. Then compare against the supervised budget curve for the same acquisition function. Record the unlabelled data used, paired accuracy uncertainty, purchased label counts and update time. State the smallest measured supervised budget that reaches the accuracy target. If the tested budgets or uncertainty cannot resolve a saving, report it as unresolved. Check saved archive results before proposing any new runs. Keep this extension separate from RQ1 and RQ2.

## Decisions still open

Before freezing the main experiments, decide the exact acquisition functions, shift conditions, low-budget subset, split sizes, repeats, training settings and acceptance rules, additional weighting competitors and run order. These choices do not need to be settled before building the local skeleton and checking the archive. Treat archive results as evidence with their original settings. Track any code or result carried over. Keep exploratory reviews separate from the final test. The scope approval opens Step 1. New training requires approval under the plan.

## Independent scope review — 4 November 2026

Two separate Claude Code sessions received a short study brief without historical results or repository files. The sessions proposed a hand-checkable weight ledger and a contrast between MIS and group-uniform weights at the same acquired share. These are design suggestions.

- Check the share on the final training weight vector. With shuffled mini-batches, the realised share can vary across batches. Record its variation alongside per-step ESS.
- Record selection before acquiring labels. A manifest checksum identifies the split. An access check is needed to show the test is excluded from tuning.
- Check for non-finite updates and inspect learning and validation curves. Do not require monotonic training loss.
- A low ESS measures concentration. It does not establish the cause of an accuracy loss. A wide interval does not establish equivalence.
- Verify the closest primary literature for a comparison that fixes the source–target loss share and varies only within-group weights. Keep the practical value and novelty of this comparison open until that check and the controlled results are available.
