# Official-test scoring and analysis protocol (frozen)

Frozen on 10 November 2026 by the owner's decision ([D-26](../decisions.md)), before any official-test
score of the rerun exists. It follows thesis sections 4.4 and 6.6 and adds nothing to them except the
trigger, the blind period and the two budget-averaged summaries named in section 5.

## 1. Blind period

From the launch of the rerun until the trigger in section 2:

- no official-test label is read and no official-test accuracy, loss or per-class score is computed, by
  any script or by hand, for any rerun trajectory;
- checks on finished trajectories are label-blind: file presence, shapes, hashes, image IDs, the
  inference guard, the predicted-class counts stored in `complete.json`, and held-out diagnostic values;
- no setting, condition list, budget grid, method list or scope is changed in response to any
  official-test quantity. The held-out diagnostic set may be inspected; it is not the primary metric.

The official-test scores computed during the first campaign (`results/summary/confirmation/*_interim_scores.csv`)
came from logits without preprocessing and carry no information about the models; they are not used.

## 2. Trigger

Scoring is run once, when all of the following hold:

1. all 45 core packages are done (36 on Snake, 9 on GB10): 11,250 trajectories, five seeds ×
   {ρ = 0, 0.6, 1; k = 10, 20 at ρ = 1; `posterior_swap`; `input_class_dependent`; `label_common_10`;
   `label_common_10_control`};
2. `scripts/confirmation/verify_rerun_artifacts.py` reports 0 problems on both hosts;
3. no `HALT` file exists; every package set aside for a recorded failure is listed with its cause;
4. the scorer and the analysis script still have the hashes of section 3;
5. the owner gives the go-ahead.

If a package cannot be completed, the owner decides whether to score without it; the missing cells are
reported as missing and are not replaced by held-out values.

## 3. Frozen code

| File | SHA-256 |
|---|---|
| `scripts/confirmation/score_official_test.py` | `068dd9f6b3e4d811728cade4833e83b90ad67954fdad527557fecb5349ef29a0` |
| `scripts/confirmation/analyze_confirmation.py` | `0710ce22a6a2110881a00abe42c0661756c4adf1b44c0991821c709d94797805` |

A defect found in either file before the trigger is fixed with a test on synthetic logits, recorded
here with the new hash, and never by looking at real scores.

## 4. Scores

Per trajectory, from `test_inventory_logits_step_0512.npz` and the test labels of its condition
(`score_official_test.py`, estimand R13):

| Condition | Test set | Primary metric |
|---|---|---|
| `input_rho_0`, `0.6`, `1` (and k = 10, 20 at ρ = 1) | `rho_<ρ>_test` | accuracy over the test set, which holds the unseen share ρ in every class |
| `input_matched_uniform` (scored on the ρ = 0.6 models) | `input_matched_uniform_test` | mean of the five class recalls |
| `input_class_dependent` | `input_class_dependent_test` | mean of the five class recalls |
| `label_common_10`, `label_common_10_control` | their test sets | accuracy over the test set, which follows the target class prior |
| `posterior_swap`, `posterior_control` (scored on the ρ = 0 models) | their test sets, swap labels for `posterior_swap` | accuracy; affected and unaffected fine types reported separately |

Secondary: cross-entropy on the same sets; seen and unseen accuracy (seen fine types fixed by the design
of the seed, [D-25](../decisions.md)); macro class recall; changed-class recall under label shift.
Each scored row is joined to its run by the SHA-256 of its logits.

## 5. Contrasts and summaries

As implemented in `analyze_confirmation.py`; every difference is formed within a seed first.

- **RQ1** gain over Random under equal weights, per regime (SPA, AO), each of the six other functions;
  not formed at the full pool, where all functions share one run.
- **RQ1 interaction:** gain under SPA minus gain under AO.
- **Regime:** SPA minus AO under equal weights on the same batch.
- **RQ2** under SPA on the same batch: IW − Equal, MIS − Equal, MIS split − Equal, MIS − MIS split.
- **Exposure:** change of the regime contrast and of each RQ2 contrast from k = 0 to k = 10 and to
  k = 20 at ρ = 1, within the same seed, method and budget.

Each contrast is summarised per condition, exposure level, method and budget by the number of pairs,
the mean and a nominal 95 % Student-t interval over seeds (thesis eq. 6.1, t₀.₉₇₅,₄ = 2.776 for five
pairs); no interval for fewer than two pairs; no adjustment for multiple comparisons.

Two budget-averaged summaries are added, fixed here because they were used on the held-out diagnostic
set and not chosen on test data: for each contrast, the mean within a seed over (a) all budgets below
the full pool and (b) budgets of at most 20 % of the pool, then the same interval over seeds.

## 6. Run status and failures

A run is completed (`complete.json`), a numerical failure (`failure.json` without `complete.json`), or
incomplete. Only completed, scored runs enter contrasts; the number of valid pairs is reported with
every summary. A stop requested by the owner or by another GPU user leaves no failure record.

## 7. What is reported with the scores

Device of each seed (Snake: 76960, 76962, 76963, 76964; GB10: 76961), the code tree hash recorded in
the packages, the checkpoint status of each package (kept, offloaded and verified, or not written),
and the verifier output of section 2.
