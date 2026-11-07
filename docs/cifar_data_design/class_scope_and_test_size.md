# CIFAR class scope and test-size decision

4 November 2026. Development screen and design recommendation. No new CNN training.

## Compare all classes on development data

Use the pinned DINOv2 cache as a cheap feature screen. Verify its recorded SHA-256.
Use only the 50,000 official training rows. Across ten development repeats, randomly
choose two seen fine types per coarse class. Fit each cosine centroid on 80 images
per seen type. Evaluate 30 other images per seen type and 40 per unseen type.
For the seven-class comparison, restrict candidate centroids to the current seven.
Keep the evaluated image IDs and centroids for the common classes fixed.

| Output classes | Evaluated classes | Seen accuracy | Unseen accuracy |
|---|---|---:|---:|
| All 20 | All 20 | 90.54% | 54.36% |
| All 20 | Current seven | 92.17% | 66.44% |
| Current seven | Current seven | 96.40% | 80.49% |

Results average class accuracies over trials. This is a frozen-feature nearest-centroid
diagnostic. It does not estimate CNN updating gains. Comparing the last two rows shows
how removing competing classes changes accuracy on the same images. Across all 20
classes, unseen accuracy ranges from 31.4% (Vehicles 2) to 94.3% (People). Reptiles
is 36.0%. Difficult unseen recognition is not unique to the reptiles class.

- [Screen script](../../scripts/cifar_data_design/screen_classes.py)
- [All class and trial results](../../results/summary/cifar_data_design/class_screen/development_accuracy.csv)

### Decision recommendation

Prefer the original 20 coarse classes if a development feasibility run confirms
that the label and compute budgets can support that task. This gives a standard
taxonomy and avoids selecting classes based on adaptation outcomes. Keep the
seven-class benchmark as a separately identified controlled option if the larger
task is infeasible at the required budgets. At the current 400 source-training
images per class, the larger task uses 8,000 images rather than 2,800. With batch
size 128 this is 63 versus 22 steps per epoch, before validation cost. Do not choose a subset based on where
the proposed method wins. At 1% of a 500-per-class pool, both designs have five
labels per class on average under uniform sampling, but the total counts are
35 vs 100. At a common absolute 35-label budget they have 5 vs 1.75 labels per
class on average. Record both comparisons if making a claim about class count.

## Test size and comparability

| Scope | rho = 0 | rho = 0.6 | rho = 1 |
|---|---:|---:|---:|
| Seven classes, condition capacity | 1,400 | 3,500 | 2,100 |
| Twenty classes, condition capacity | 4,000 | 10,000 | 6,000 |

Capacities preserve exact seen/unseen proportions and coarse class balance. With
identical test IDs across methods within each condition, differing
test sizes change precision rather than the nominal drift distribution. For the
primary within-condition paired method comparisons, use all eligible official
test images for each drift. If a headline claim compares method effects across
drifts, also repeat the analysis on fixed, stratified common-size test subsets.
Use the same prediction arrays and pre-specify subset rules. Give equal weights
to drift conditions when reporting a macro summary. Do not pool their individual
images into one accuracy. For uncertainty, account for test IDs shared across
conditions and trials. Keep the between-trial and test-sampling components explicit.

These are proposed rules. Do not inspect final CNN test results to choose either
the class scope or the test size.

## Revised scope after the compute constraint

The owner prioritised a small, meaningful task. The main comparisons are between
acquisition functions within a drift. Use the same target pool, budget, test IDs
and update protocol for all methods in each matched comparison. Test sizes can
differ across drift conditions. A common-size sensitivity analysis is needed only
if a later claim compares method effects across drift conditions.

### Fine-type screen and compact recommendation

For each coarse class, enumerate all ten pairs of seen types. For each of the three
held types, compare the cosine similarity of its DINOv2 centroid to its closest
seen type with its closest fine type outside the class. Their difference is the
cosine margin. This yields 30 scores per class and 600 total, using official
training images only. The nearest competing type is searched across all 20 classes
to keep the screening reference fixed. The diagnostic concerns frozen feature
geometry. It does not measure final CNN errors or adaptation gains.

| Proposed class | Median cosine to closest seen type | Median cosine margin | Negative margins |
|---|---:|---:|---:|
| Furniture | 0.541 | +0.098 | 1 / 30 |
| Fish | 0.691 | +0.065 | 10 / 30 |
| Reptiles | 0.606 | -0.087 | 20 / 30 |

Recommend these three classes for a compact candidate. They represent low,
intermediate and frequent overlap with competing classes. Furniture shows that
modest within-class similarity can still be adequate if other classes are
farther away. Fish and reptiles also preserve an existing candidate for a
relabelling control if posterior drift is retained. Inspect the reptile fine
types before freezing their role, because dinosaur images can contain toys.
This is a design choice. It does not establish that three is the optimal
class count or that this is the unique set of three classes.

At 500 pool images per class, the three-class task gives a 1,500-image pool and
15 acquired labels at 1%. Treat missing classes under severe label shift as an
expected risk at this budget. Show class coverage and report absolute counts
as well as percentages. The official test capacity is 600, 1,500 and 900 for
rho = 0, 0.6 and 1 respectively. These capacities require exact drift shares
and use all eligible test IDs for each condition. Verify precision for the
within-condition paired comparisons before making small-effect claims.

[All subtype-pair geometry](../../results/summary/cifar_data_design/class_screen/subtype_pair_geometry.csv)

## Decision after independent review — five classes

Select Fish, Flowers, Furniture, Insects and Reptiles for the compact thesis task.
Two independent read-only reviews both recommended five classes and agreed on
Fish, Furniture, Insects and Reptiles. One recommended Flowers and the other
Trees as the fifth. Choose Flowers because its held types retain some overlap
with competing classes in the compact task. Trees was a valid more separated
control. Furniture already provides that role.

Repeat the subtype margin calculation using only competing fine types in each
candidate task. This matters because many of the nearest competitors in the
20-class screen are excluded from a compact task. For the three-class candidate,
the negative margins are Fish 7/30, Furniture 0/30 and Reptiles 6/30. For the
selected five they are Fish 7/30, Flowers 3/30, Furniture 0/30, Insects 8/30 and
Reptiles 9/30. This screen uses frozen DINOv2 features and official training rows.
It measures geometry, not CNN adaptation or an optimal class count.
[Compact-scope scores](../../results/summary/cifar_data_design/class_screen/compact_scope_geometry.csv).

At the candidate counts of 400 source and 500 pool images per class, five classes
give 2,000 source images and a 2,500-image pool. Batch size 128 gives 16 source
steps per epoch, compared with 10 for three classes and 22 for seven. The 1%,
5% and 10% budgets give 25, 125 and 250 labels. The exact subtype-balanced test
capacities for rho 0, 0.6 and 1 are 1,000, 2,500 and 1,500. Use matched IDs for
methods within each drift. These are planning counts. The independent data
manifest and final recipe still need to be validated.

- Input drift: retain variety in seen-to-unseen geometry. Do not freeze seen pairs
  by model performance. Record weight share, ESS and fit failures.
- Label drift: at 1:10 rarity against each of the other four classes, about 61 of
  2,500 pool images are rare. Random sampling without replacement misses that
  class in about 54% of 25-label batches. Keep class-coverage and rare-class recall
  visible. Treat 1% as a stress condition and keep larger budgets.
- Posterior drift: Fish and Reptiles retain the candidate affected classes, with
  three unaffected classes for comparison. Match image IDs across the label-rule
  control and changed condition. Use a balanced relabel rule if isolating the
  rule change from class-prior change, or report the change in prior explicitly.
  Inspect dinosaur imagery before choosing the affected fine types.
- GMM: 25 selected images provide little support for estimating several full
  covariance matrices in 20 dimensions. Validate a simple, regularised model
  in lower dimensions on development data. Log insufficient samples or failed
  fits. (Resolved by [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool): the MIS
  reference now fits its density on the whole pool, not on the selected images.)
