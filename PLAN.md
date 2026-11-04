# Plan

Each step ends with the listed output. Status: `open` (being worked on), `review` (output ready for the owner),
`done` (owner approved, with date). Only one step is `open` at a time.

| # | Step | Output for the owner | Status |
|---|---|---|---|
| 0 | **Scope** — RQs, datasets, learner, methods, budgets, repeats, what is in and out | `docs/scope.md`, one page | open |
| 1 | **Skeleton** — modules, tests, CI on GitHub | repo layout, passing tests | — |
| 2 | **Data** — CIFAR constructions and PACS splits; class shares, duplicate check, split sizes, leakage test | class-share and split figures, test output | — |
| 3 | **Source training** — one rule for both datasets: learning-rate grid, early stopping, annealed schedule, image size | training/validation curves, choice table | — |
| 4 | **Weights** — ratio estimator, IW, MIS, MIS split, share limit, tempering, α = 0.5; sources and known-answer tests | weight histograms, domain-classifier calibration, α / ESS table (no training) | — |
| 5 | **Update settings** — BatchNorm, precision, augmentation, mechanism (loss vs resampling), learning rate, length; rules written before runs | one figure per factor, decision table | — |
| 6 | **Main runs** — RQ1 (functions × modes) and RQ2 (weighting methods), CIFAR and PACS, frozen run order | result tables, run log | — |
| 7 | **Analysis** — every thesis figure and table from one script per figure | `figures/`, `results/summary/` | — |
| 8 | **Supervisor update** — settings with evidence (steps 2–5), then results | message draft with figures | — |

Deadlines: code 12 November; analysis 10–11 November; submission 19 November.

## Inputs from the archive (finishing there, then checked here)

- Mac: CIFAR CNN IW comparison (equal, IW, MIS, MIS split; FP32; 10 trials × 4 conditions × 1/5/20 %).
- GB10: PACS settings audit (precision, BatchNorm, augmentation, mechanism, class-weighted source, 224 px), source
  annealing diagnostic, PACS Stage 0 learning-rate stage.
- Confirmed CIFAR results (RQ1 mode interaction, MIS ≈ MIS split, MIS split − equal): candidates for reuse under
  `CLAUDE.md` §6.
- Reviews to carry into step 0: literature on weighting (`notes/reviews/2026-11-04_literature_weighting.md`),
  validation options (`notes/reviews/2026-11-04_validation_options.md`), CNN settings audit
  (`notes/reviews/2026-11-04_cnn_settings_audit.md`) — all in the archive.

## Step log

(Each step appends: date, what was decided, the figure/table, and the owner's approval.)
