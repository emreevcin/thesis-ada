# thesis-ada — project guide

The clean code base for the MSc thesis (Politecnico di Milano, submission 19 November 2026). It replaces the
exploratory repository `~/Projects/active_learning_pipeline`, which stays as the archive. Read this file and
`PLAN.md` before any work. `PLAN.md` records the active step. A step in review awaits the owner’s approval before the next step opens.

## 1. The thesis in one paragraph

**One-shot active domain adaptation with a CNN.** A ResNet-18 trained on a labelled source domain meets an
unlabelled target pool. Once, a batch of B target images is selected, their labels are bought, and the model is
updated. The research questions, budgets, acceptance checks and open decisions are in [the scope](docs/scope.md).
CIFAR-100 is the main controlled study. PACS can reveal natural-shift problems absent from the CIFAR
construction. Its role in the thesis depends on the audit and what the results add. The experimental
pipeline uses ResNet-18 only.

## 2. Working rules (owner, binding)

1. **Step by step.** One step of `PLAN.md` at a time. Every step ends with the reviewable output in the plan and a short note; the
   owner reads it and approves before the next step starts. No step is marked done without that approval.
2. **No decision without evidence.** Every setting has one of: a measurement here (figure/table path), a result
   carried over from the archive with its provenance, or a cited convention with the reason it is safe. "Default",
   "usual" or "from before" is not a reason. Say "unknown" instead of guessing.
3. **Check before claiming.** Before saying something is correct, show the output that shows it (a test, a count,
   a plot). Never say "I checked everything".
4. **Names come from the literature.** Never invent a name for an existing quantity. Notation:
   - α = acquired (target) images' share of the total training weight; β = n_A / N, their count share
     (Ben-David et al. 2010, Theorem 3).
   - IW = classic importance weighting (source rows p_T/p_S, acquired rows 1).
   - The MIS reference uses separate GMMs fitted on source training features (p_S) and on the whole
     unlabelled target pool (p_T): w = p_T / [(1−β) p_S + β p_T] on source and acquired rows. The platform
     fits its reference density on all post-drift data; it has no acquisition step. The pool is the analogue
     here. Never fit the reference density on the acquired batch alone. Use the actual counts of the
     source and acquired groups for β. See [MIS reference](docs/scope.md#mis-reference) and decision D-10.
   - ESS = (Σw)² / Σw² and ESS share = ESS / N (Kish 1965). Compute these separately from the
     density ratio, on the final full-update weights and the weights used in each optimiser step.
     Record the realised target weight share at each step.
5. **Small, readable code.** Plain functions, flat modules, docstrings that state the formula and its source.
6. **Uncertainty.** Paired differences over repeats with 95 % t intervals; budgets on the x-axis as % of the pool
   with label counts beside them; mean + 95 % CI bands; fixed colours per method. Every thesis figure follows
   [the figure style](docs/figure_style.md) and is drawn with `src/figures.py`.
7. **Commits.** Small commits per approved step, made when the owner asks. Never commit data, model weights or
   large result files (see `.gitignore`); results live under `results/` and are summarised in tracked CSV/JSON.

## 3. Information access (what each stage may use)

- Selection: source images and labels, unlabelled pool images, the source model. No target label.
- Weights: source, pool and acquired-batch features from the source model. No target label.
- Update: source labels and the B purchased labels (counted). Test labels never.
- Tuning of training settings: separate tuning splits only, stated with their label counts; the fixed test sets
  are never loaded by tuning code.

## 4. Compute

- **GB10 server (company machine).** Be careful: never disturb other users' processes, stop only our own processes
  by exact PID, never change fans, clocks or power limits, keep the thermal watcher (tmux `al0073`, window `thermal`)
  running, respect `~/al_runs/STOP`, never handle credentials. Throughput does not rise with parallel jobs.
- **Mac (M3 Pro, MPS):** analyses and FP32 runs; one comparison never mixes machines or precisions.
- **Google Colab (CUDA GPUs: A100, L4, G4, T4):** every Colab run must verify and record the exact git commit, dataset parquet and source-checkpoint SHA-256 hashes, deterministic FP32 execution (`TF32=False`, `cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), and exact GPU device identity (`nvidia-smi` and PyTorch device name) before training. Measure and record wall time per trajectory and Compute Units (CCU) consumed from a small matched benchmark before launching large screens. Write outputs to persistent storage with trajectory-level resume (`complete.json` / `failure.json` skip-on-restart) so interrupted sessions lose no completed work. When distributing a multi-repeat stage between Colab and GB10, allocate only complete repeat blocks (all compared arms, conditions and budgets of a repeat on the same device) and verify cross-device compatibility first.
- **Cloud / subagent sessions:** for independent reviews and CPU work where available. Verify the hardware before scheduling compute.

## 5. Layout

```
CLAUDE.md, AGENTS.md, PLAN.md  rules and the step plan (PLAN.md records each step's outcome)
src/                     data.py, train.py, select.py, weights.py, evaluate.py
scripts/<topic>/         runnable scripts grouped by broad research topic
tests/                   known-answer tests for every formula and split
results/<topic>/         per-run outputs (ignored)
results/summary/<topic>/ tracked tables and metadata
figures/<topic>/         figures grouped under the same topic names
docs/decisions.md        one entry per decision: question, options, evidence, choice, date
docs/carried_over.md     results reused from the archive, with source files and the check that validated them
```

Use the same descriptive topic name across scripts, figures and results. Add a run or trial subfolder when outputs would otherwise overwrite one another.

## 6. Carried-over results

Review saved results and outputs from ongoing archive jobs before scheduling a new run. Use an archive result
as main evidence when its saved inputs, settings and evaluation match the approved comparison and the required
checks can be verified or reconstructed. Record the source files, code version and checks in
`docs/carried_over.md`. Use other relevant results as development evidence, with their original settings.
Repeat only the cells needed to resolve an evidence gap. A matching result does not require a repeat run.


## 7. Research discretion

Read and question the results as they arrive. Look for unexpected patterns, confounds, counterexamples and
practical alternatives. You may search the web, review primary literature and ask independent agents to
critique evidence or propose alternatives during the active step. Give reviewers the question and the evidence
they need. Record the relevant sources and distinguish hypotheses from supported findings. Investigate problems found in the results or documented in primary literature when they can occur in this setup.
Check whether literature-led problems occur here before testing a remedy. The reference weighting arms establish comparisons. Other methods are welcome when they address the research question.
Owner approval is required before adding a method to the protocol or launching a new experiment.
