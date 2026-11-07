# Archive mode-interaction review before Step 5

> [!NOTE]
> **Archival Provenance & Methodological Audit (Governing Reference for Decision [D-14](../decisions.md#d-14-step-5-scope-and-regime-specific-recipe-selection))**
> - **Reconstruction Accuracy:** Reconstructed all 13,200 rows and 66 table cells from the legacy archive (`active_learning_pipeline`) with numerical difference $\le 7.11 \times 10^{-15}\text{ pp}$.
> - **Exposed Confounders:** The audit uncovered that the archive's reported interaction confounded regime comparison with floating-point precision (BF16 in regime B vs FP32 in regime A) and unequal exposure (different step floors).
> - **Methodological Resolution:** In accordance with [Decision D-14](../decisions.md#d-14-step-5-scope-and-regime-specific-recipe-selection) and [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b), the thesis pipeline enforces identical deterministic FP32 execution across both regimes, tracks exposure per row, and brackets learning rates empirically on development splits.

5 November 2026. Reconstructed from saved scalar rows without loading test
images, predictions or labels. Historical seven-class evidence, not the current
five-class experiment and not a pure source-replay contrast.

`audit_archive_modes.py` read **13,200** finite, unique A/B rows from
`active_learning_pipeline/reports/image/cnn_benchmark_0073/ladder/`.
Within repeat, condition, regime and budget it averages random draws, subtracts
Random from each acquisition function, then averages equally across budgets.
The interaction is `(function − Random)_A − (function − Random)_B`, with A
acquired-only and B source-plus-acquired. The mean and 95% t interval over ten
paired repeats reconstruct all **66** saved table rows, maximum numerical
difference **7.11e-15 pp**.

| Condition | Margin − Random, A | Margin − Random, B | Interaction, mean [95% t interval], pp |
|---|---:|---:|---|
| rho 0.6 | −2.929 | +1.682 | −4.611 [−5.831, −3.390] |
| rho 1 | −1.838 | +1.957 | −3.795 [−5.651, −1.940] |

These reproduce the archive's descriptive interaction; they do not establish
the current CNN recipe or the causal effect of source replay:

- **Precision differs by regime.** All 6,600 B rows use BF16 and the accelerated
  execution bundle; A's 6,600 rows are FP32. For 329 A rows additional backend
  flags are not recorded. Existing precision checks do not erase this confound.
- Steps and acquired-image exposure differ. At the smallest budget, different
  acquired-only pass candidates all hit the same 180-step floor. The historical
  length grid therefore did not identify the acquired-only length there.
- The source/pool sizes, task, budget grid and test-informed historical
  update-length selection differ from the current design. Test exposure was
  already documented in the archive matched-share check.
- Update LR .001 appears in every A/B row; it was held fixed, not optimised by
  this interaction. Archive protocol 0077 proposes .001 versus .003 and a longer
  update, but mixes Equal and FixMatch in its criterion. It motivates candidates;
  it does not select the current supervised-update LR.

**Implication:** preserve both regimes, use identical CUDA FP32 execution,
inspect early and late milestones, and choose the current recipe using
development loss. .001 and .003 have historical roles; .0003 is a deliberate
downward bracket to check less aggressive updating. No archive result is reused
as a current main-experiment result.

[Reconstructed interaction](../../results/summary/cifar_source_validation/archive_modes/interaction.csv) ·
[Execution configurations](../../results/summary/cifar_source_validation/archive_modes/execution_configs.csv) ·
[Checks](../../results/summary/cifar_source_validation/archive_modes/checks.json) ·
[Input paths and SHA-256](../../results/summary/cifar_source_validation/archive_modes/inputs.json).
