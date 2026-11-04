# thesis-ada — project guide

The clean code base for the MSc thesis (Politecnico di Milano, submission 19 November 2026). It replaces the
exploratory repository `~/Projects/active_learning_pipeline`, which stays as the archive. Read this file and
`PLAN.md` before any work. `PLAN.md` says which step is open; work only on that step.

## 1. The thesis in one paragraph

**One-shot active domain adaptation with a CNN.** A ResNet-18 trained on a labelled source domain meets an
unlabelled target pool. Once, a batch of B target images is selected, their labels are bought, and the model is
updated. Two questions:
- **RQ1:** does the best acquisition function depend on how the model is updated (acquired labels only vs source +
  acquired)?
- **RQ2:** how does importance weighting of the update (equal weights, IW, MIS, MIS split, share limit, tempering,
  α = 0.5) change accuracy, and through which quantity?

Datasets: CIFAR-100 (7 classes, constructed shifts; mechanism and confirmation) and PACS (natural shift; check),
the latter only if its setup passes the audit. Logistic regression is **not** part of this repository.

## 2. Working rules (owner, binding)

1. **Step by step.** One step of `PLAN.md` at a time. Every step ends with a figure or table and a short note; the
   owner reads it and approves before the next step starts. No step is marked done without that approval.
2. **No decision without evidence.** Every setting has one of: a measurement here (figure/table path), a result
   carried over from the archive with its provenance, or a cited convention with the reason it is safe. "Default",
   "usual" or "from before" is not a reason. Say "unknown" instead of guessing.
3. **Check before claiming.** Before saying something is correct, show the output that shows it (a test, a count,
   a plot). Never say "I checked everything".
4. **Names come from the literature.** Never invent a name for an existing quantity. Notation:
   - α = acquired (target) images' share of the total training weight; β = n_A / N, their count share
     (Ben-David et al. 2010, Theorem 3).
   - IW = classic importance weighting (source rows p_T/p_S, acquired rows 1). Not "plain IW", not "IS".
   - ESS share e(w) = (Σw)² / (N Σw²) (Kish 1965), reported for every weighted update.
5. **Independent study.** Never name the company or its platform. MIS is described only as the published balance
   heuristic (Veach & Guibas 1995). General MLOps context is fine with citations.
6. **Reader-facing text:** British spelling; no internal IDs or codes in figures, captions or the thesis; never the
   word "seed" (say repeat or trial). Times written into records come from `date`, not memory.
7. **Small, readable code.** Plain functions, flat modules, docstrings that state the formula and its source. No
   classes, registries or config frameworks. Every formula has a test with a known answer.
8. **Uncertainty.** Paired differences over repeats with 95 % t intervals; budgets on the x-axis as % of the pool
   with label counts beside them; mean + 95 % CI bands; fixed colours per method.
9. **Commits.** Small commits per approved step, made when the owner asks. Never commit data, model weights or
   large result files (see `.gitignore`); results live under `results/` and are summarised in tracked CSV/JSON.

## 3. Information access (what each stage may use)

- Selection: source images and labels, unlabelled pool images, the source model. No target label.
- Weights: source and pool features from the source model. No target label.
- Update: source labels and the B purchased labels (counted). Test labels never.
- Tuning of training settings: separate tuning splits only, stated with their label counts; the fixed test sets
  are never loaded by tuning code.

## 4. Compute

- **GB10 server (company machine).** Be careful: never disturb other users' processes, stop only our own processes
  by exact PID, never change fans, clocks or power limits, keep the thermal watcher (tmux `al0073`, window `thermal`)
  running, respect `~/al_runs/STOP`, never handle credentials. Throughput does not rise with parallel jobs.
- **Mac (M3 Pro, MPS):** analyses and FP32 runs; one comparison never mixes machines or precisions.
- **Cloud sessions** (credits available): for independent reviews and CPU analysis, not for GPU training.

## 5. Layout

```
CLAUDE.md, PLAN.md       rules and the step plan (PLAN.md records each step's outcome)
src/                     data.py, train.py, select.py, weights.py, evaluate.py
scripts/                 one script per step or experiment (run_*.py, fig_*.py)
tests/                   known-answer tests for every formula and split
results/                 per-run outputs (ignored); results/summary/ holds tracked tables
figures/                 the figures used in the thesis and in supervisor updates
docs/decisions.md        one entry per decision: question, options, evidence, choice, date
docs/carried_over.md     results reused from the archive, with source files and the check that validated them
```

## 6. Carried-over results

Results from the archive are reused only if (a) they are confirmed results, (b) their settings match the final
settings here, or the difference is stated, and (c) a cell is reproduced here first. Each one is listed in
`docs/carried_over.md` with its archive path and the reproduction check.
