# D-33 — Fixed acquired-share sweep and thesis evidence

Use Fable's 12 November plan with the owner's final revisions. Finish the thesis on
16 November 2026 for submission on 19 November. If the sweep is not fully scored and
analysed by the evening of 15 November (Europe/Rome), use the guaranteed analysis for
the thesis and evaluate any later sweep results separately.

## Questions and hypotheses

RQ1 asks how acquisition gains over Random change between source plus acquired (SPA)
and acquired-only (AO) updates. RQ2 asks how much of the effect of density weighting
is associated with total acquired weight share and where that mechanism falls short
when the labelling rule changes.

- H1: Changing the acquired share at fixed batch and update recipe has a systematic
  accuracy effect in the tested conditions. MIS versus MIS split compares within-group
  variation at the same acquired share.
- H2: The best observed share on the tested grid varies with shift and budget under
  the fixed update recipe.
- H3: In the label-swap stress test the input-only density shares differ from the best
  observed share on the tested grid.

The sweep, best-on-grid share and density share gaps are exploratory. Best-on-grid
uses official test scores in hindsight. It estimates neither a population optimum
nor a label-free rule. No selector or share rule will be tuned using these scores.

## Design and implementation

- Five seeds 76960–76964. Five conditions: uniform input shift at rho = 0 and 1,
  posterior swap, class-dependent input shift and common-10 label shift.
- Random and pool-bandwidth UHerding. Budgets 1, 5, 10, 20 and 60 percent of the
  condition's pool, with half-up rounding. There are 250 cells and 2,000 runs.
- Eight arms per cell: SPA Equal, share_010, share_025, share_050, share_075, MIS
  and MIS split, plus AO Equal. Equal is the fixed-share point at beta. AO is a
  separate reference with different training rows and sample exposure.
- Source checkpoint, manifests and ordered purchased IDs come from the primary
  confirmation packages. Verify all input hashes and selection membership before
  training. Reuse the frozen update recipe, evaluation milestones and R13 scorer.
  Use four PyTorch CPU threads, matching the confirmation worker environment.
  Use a separate results/share_sweep root. Assign all eight arms in a cell to
  one physical GPU and pin that GPU across resume. Package whole seed–condition
  groups for feature reuse on the two Snake A6000s and GB10.
- Run unit tests for the group weights (mean one, requested alpha, Equal at beta,
  MIS split at its measured alpha). Use a production-cell smoke test to check
  label access, requested shares, logits and reference parity. Cross-device
  comparison with the old Equal run is a diagnostic, with the device reported.
  The smoke cell counts towards the 2,000 on its assigned device.
- Freeze hashes for code, protocol, input inventory and device allocation before
  launch. Audit run status, selected IDs, input hashes, GPU UUID and blind logits
  before scoring. Official confirmation scoring stays frozen. Sweep scoring uses
  that scorer on sweep outputs after separate owner approval.

## Analysis

Form contrasts within seed, condition, method and budget. Report the mean paired
effect, nominal 95% Student-t interval, valid pairs, and failure/incomplete counts
for accuracy and cross-entropy. No multiplicity adjustment. Preserve all arms and
show the fixed-share response and separate AO reference. Mark MIS split at its
own alpha. The weight identity is tested directly and imposes no interpolation
or bracketing criterion on accuracy.

Report MIS minus MIS split, MIS split minus Equal, and MIS minus Equal. Report
the intervals without an equivalence claim. No outcome-derived threshold is used.
If the MIS minus Equal interval excludes zero, the ratio of mean contrasts
(MIS split minus Equal) / (MIS minus Equal) is an optional descriptive diagnostic
for this specific contrast path. It is not a causal percentage and can fall
outside [0, 1].

For hindsight, choose the alpha with the largest mean test accuracy over common
completed seeds among Equal and the four fixed-share arms within each condition,
method and budget. Report ties explicitly and report differences from the recorded
density shares. IW is a historical density-share comparator from the original
confirmation inputs. It is not a ninth sweep arm. Label the gap as exploratory.

## Guaranteed analysis and writing

Use the existing confirmation scores for the three RQ2 paired contrasts and
saved weights for alpha, beta and ESS. Compute the frozen RQ1 interaction
(acquisition minus Random in SPA, minus acquisition minus Random in AO). Compare
the class counts, seen/unseen shares and f0 batch error on the already purchased
rows. Interpret these diagnostics as observational evidence about possible
mechanisms. Promote RQ1 alongside RQ2 in Chapters 7–8 if the paired patterns
and their uncertainty support a substantive finding.

Check density ratios under rho = 0 and posterior swap and the existing
seen/unseen positive controls. Add independent held-out CPU simulations for mean
and variance shift with known Gaussian ratios. Keep this off the GPU critical path.

Draft Chapters 7–9 from these results in parallel with the sweep. Align Chapters
1, 3, 5 and 6 and the front matter with the evidence included by the cutoff.
Prepare a one-page supervisor evidence summary by 16 November with both RQs,
two or three figures, effect sizes and an explicit comparison with the closest
prior work. Follow the thesis review and separate Overleaf approval workflow.
