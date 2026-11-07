# Thesis figure style

Every figure intended for the thesis is drawn with [src/figures.py](../src/figures.py). A reader learns the conventions once and then reads every figure the same way.

| Rule | Convention |
|---|---|
| Size | Full text width 6.5 in. Panel titles 9 pt, axis labels 8 pt, ticks and legends 7 pt. PNG at 300 dpi. |
| Titles | No figure-level title; the caption says what the figure shows. Panel titles only name the panel. |
| Legend | One legend per figure, below the panels, no frame. |
| Repeats | "Repeat 1–3": independent random data splits. Split IDs (6960–6962) appear only in captions. |
| Summaries over repeats | Dot or line = median; bar or band = range (minimum–maximum) over the three repeats. Results that need statistical intervals use the mean and 95% t intervals and say so in the caption. |
| Reference lines | A dotted grey line marks the value expected with no effect: α/β = 1, AUC = 0.5, ESS = 100%. |
| Budgets | x-axis read as % of pool, with label counts. |

## Colour follows the entity

| Entity | Encoding |
|---|---|
| Weighting arms | Equal orange `#E69F00`, IW green `#009E73`, MIS blue `#0072B2`, MIS split light blue `#56B4E9` |
| Fine types | Seen in source: neutral grey `#8C8C8C`. Unseen: vermillion `#D55E00` |
| Drift severity rho 0 / 0.6 / 1 | One vermillion hue, light to dark: `#F2A97E`, `#D55E00`, `#7A3500` |
| Source learning rate 0.001 / 0.003 / 0.01 | Blue ramp, light to dark |
| Source size 2,000 / 2,240 / 3,000 | Green ramp, light to dark |
| Density feature dimension 8 / 16 / 32 / 512 | Purple ramp, light to dark |
| Null controls and superseded variants | Neutral grey |
| Fit mode | Marker fill: filled = cross-fitted (or the adopted variant); open = in-sample (or superseded) |
| Density variant of an arm | Same arm colour. Solid line = PCA 8 diagonal (primary, D-11); dashed line = raw 512 Ledoit–Wolf, cross-fitted |
| Acquisition function | Fixed colour per method in `src/figures.py`: `random` black `#000000`; `entropy` dark vermillion `#8C3B00` (uncertainty); `maxherding_conditioned` blue `#0072B2` (coverage); `maxherding_unconditioned` green `#009E73` (coverage); `badge` pink `#CC79A7` (hybrid); `clue` orange `#E69F00` (hybrid); `uherding_pool_bw` sky blue `#56B4E9` (adapted hybrid). A figure colours **one** entity type: if acquisition methods carry the colour, weighting arms go to panels, and vice versa. Screens with all ten methods put them on a categorical x-axis instead. |

The categorical arm palette passes the colour-vision check. The worst adjacent pair has ΔE 11.4 under protanopia. The two light colours fall below 3:1 contrast, so every figure carries a legend and markers. Grey is deliberately colourless and is used only for references.

Figures for superseded analyses (the acquired-density diagnostics of TR-0084) are not redrawn. They are not thesis figures.

## Learning curves (owner convention since the start of the project)

Use this form whenever a quantity is shown against the label budget, above all accuracy:
- x-axis: budget on a log scale, ticks as % of the target pool, with the label count below (CLAUDE.md requires counts);
- one line per method in its fixed colour, Random in black; markers at the measured budgets;
- a shaded band around each line, stated in the caption (95% t interval over repeats for results; range over repeats for diagnostics);
- a dotted "source only" and a dashed "all pool labels" reference level where they exist, labelled on the plot. "Source only" is the zero-label budget, which a log axis cannot place, so it is always a horizontal reference line;
- panels for training regimes (e.g. acquired labels only; source + acquired labels), with a zoomed y-axis when the differences are small and the zoom stated in the panel title;
- legend inside the first panel when it does not cover data, otherwise below.

Helpers: `budget_axis`, `learning_curve` and `reference_levels` in `src/figures.py`.
