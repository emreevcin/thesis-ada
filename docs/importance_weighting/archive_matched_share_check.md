# Archived matched-share comparison by condition and budget

> [!NOTE]
> **Archival Provenance & Recomputation Record (TR-0083)**
> - **Recomputation:** Recomputed paired accuracy contrasts across 120 matched cells from the legacy archive (`active_learning_pipeline`) on Mac MPS FP32.
> - **Matched Share Evidence:** Provided initial empirical motivation for the share hypothesis: under full subpopulation shift ($\rho=1.0$), both MIS arms assigned 30.3% weight to acquired rows (vs 13.5% in Equal) and gained +0.91 pp and +0.87 pp over Equal, while differing by only 0.04 pp from each other.
> - **Historical Exposure Disclosure:** Section 3 audits the historical test overlap, confirming that historical update-length selection had viewed test accuracy, reinforcing our strict isolation of the official test set in the current thesis pipeline.

4 November 2026. This check recomputes the paired accuracy differences from
the saved Mac FP32 outputs for [TR-0083](../../../active_learning_pipeline/notes/evidence/cifar_cnn_iw_mac_1104.md).
It is development evidence for the old seven-class task, with 1,120 source
training images, 280 source validation images, a 3,500-image pool and a
1,400-image test. The archive used Random draw 0, a historically
test-informed update recipe and a domain-classifier ratio with the
unlabelled pool as the reference. The current CIFAR GMM design is separate.

## Verification and calculation

Read the one-row CSVs in
`reports/image/cnn_benchmark_0073/plain_iw_mac/<condition>/<trial>/`.
Match trials 6960–6969 at each condition and count 35, 175 and 700 by
`trial`, `condition` and `budget`. The 120 matched cells contain all four
arms. Check finite accuracy, acquired share and ESS, Mac MPS FP32 flags
and agreement in steps, passes, learning rate and mechanism within each
cell. The two MIS arms match acquired share to within 0.000001 in each
cell. Test ID, label and prediction checks are documented in TR-0083.

Compute each paired accuracy difference in percentage points and
take the mean and two-sided 95% t interval over the ten trials.
Intervals are descriptive and unadjusted across cells. Group summaries
use the mean of `acquired_share` and `ess_share` over the same ten trials.
These intervals describe repeat variation for the archived evaluation
design. They are not equivalence tests.

| Archived condition | Labels | MIS − Equal | MIS split − Equal | MIS − MIS split | Acquired weight share, both MIS arms | MIS ESS share | Split ESS share |
|---|---:|---:|---:|---:|---:|---:|---:|
| limited_k10 | 35 | +0.18 [-0.14, +0.50] | +0.03 [-0.20, +0.26] | +0.15 [-0.20, +0.50] | 3.6% | 83.4% | 99.9% |
| limited_k10 | 175 | +0.11 [-0.32, +0.55] | -0.03 [-0.41, +0.35] | +0.14 [-0.20, +0.49] | 15.4% | 87.1% | 99.7% |
| limited_k10 | 700 | +0.16 [-0.22, +0.53] | +0.03 [-0.30, +0.36] | +0.13 [-0.28, +0.54] | 40.9% | 93.5% | 99.7% |
| posterior_P2 | 35 | -0.04 [-0.21, +0.12] | -0.06 [-0.28, +0.17] | +0.01 [-0.23, +0.26] | 3.0% | 99.9% | 100.0% |
| posterior_P2 | 175 | -0.05 [-0.32, +0.22] | -0.16 [-0.43, +0.12] | +0.11 [-0.28, +0.49] | 13.5% | 99.9% | 100.0% |
| posterior_P2 | 700 | +0.15 [-0.21, +0.51] | -0.05 [-0.44, +0.34] | +0.20 [-0.03, +0.43] | 38.5% | 100.0% | 100.0% |
| subpop_0.6 | 35 | +0.07 [-0.25, +0.40] | -0.15 [-0.40, +0.10] | +0.22 [-0.11, +0.55] | 4.3% | 78.4% | 99.4% |
| subpop_0.6 | 175 | +0.41 [-0.03, +0.86] | +0.09 [-0.24, +0.42] | +0.32 [+0.04, +0.60] | 17.0% | 82.8% | 98.9% |
| subpop_0.6 | 700 | +0.15 [-0.15, +0.45] | +0.01 [-0.43, +0.46] | +0.14 [-0.22, +0.49] | 42.9% | 90.8% | 99.2% |
| subpop_1.0 | 35 | +0.48 [-0.12, +1.07] | +0.49 [+0.13, +0.84] | -0.01 [-0.48, +0.47] | 10.5% | 26.9% | 83.6% |
| subpop_1.0 | 175 | +0.91 [+0.28, +1.55] | +0.87 [+0.39, +1.35] | +0.04 [-0.36, +0.44] | 30.3% | 43.0% | 80.5% |
| subpop_1.0 | 700 | +0.54 [+0.11, +0.97] | +0.39 [-0.11, +0.90] | +0.15 [-0.42, +0.72] | 55.6% | 67.6% | 88.9% |

## Implication for the new study

- Full subpopulation shift at 175 labels is a useful positive control
  for the share hypothesis. Equal assigns 13.5% of weight to the
  acquired group. Both MIS arms assign 30.3%, both improve over Equal
  and their mean gap is 0.04 points. The interval still permits differences
  in either direction.
- At moderate subpopulation shift and 175 labels the within-group
  contrast is +0.32 points with an unadjusted interval of [+0.04, +0.60].
  This is an exploratory counterexample to describing every archived
  cell as identical. Directly subtracting the full-shift contrast
  from the moderate-shift contrast within the same trial at 175
  labels gives +0.28 points [−0.18, +0.73]. This comparison leaves
  the difference between these drift levels unresolved.
- If compute is limited, these two cells motivate contrasting
  conditions in development. Choose the confirmation contrast using
  the new protocol and its own evidence. The archive provides no
  GMM refit stability, optimiser-step ESS or active-selector contrast.
  Avoid using the global ESS differences as a causal explanation.


## Historical test inventory overlap

5 November 2026. The old transfer manifest and new split metadata give
the same test parquet SHA-256. Both loaders index the train rows before
the test rows. Read only the `test_ids` arrays in the 480 Mac prediction
files. Their union contains 3,500 IDs. Intersect it with `test_inventory`
in each new thesis split file for trials 6960–6962. Each intersection
contains all 2,500 IDs of that inventory.

The precision validation v3 prediction archive contains 105 files and
3,218 unique IDs. The same intersection contains 2,299 IDs for each new
trial. This second check does not identify the exact images used to
select the historical update length. The historical protocol documents
that the update-length pilot used test accuracy.

Describe the new test boundary as separation from current development
and model selection. Disclose the historical exposure if thesis results
use these images. Keep the historical result exploratory. A shared
recipe controls settings between arms but can interact with weighting.
The direction of any resulting bias remains unmeasured.
