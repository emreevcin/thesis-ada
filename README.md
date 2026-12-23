# Active learning under domain shift

**MSc thesis · Emre Evcin · Politecnico di Milano · 2026**

An image classifier starts seeing different data, and you can afford to label just one batch of new images. **Which images should you choose, and should you still train on the old ones?**

I studied these decisions together using PyTorch and a ResNet-18 classifier on five broad categories from CIFAR-100. The experiments simulate changes in the kinds of images the model sees, how common each class is, and how images are labelled.

[Explore the results](results/summary/) · [Read the experiment guide](REPRODUCING.md) · [Browse the code](src/)

## What changed when the labelling rule changed?

I started each comparison with the same trained model and the same batch of newly labelled images. One update used only those images. The other mixed them with the original training set, giving each example equal weight.

| Test condition | More accurate update | Accuracy advantage |
| --- | --- | ---: |
| Original labelling rule | Keep the old images alongside the new ones | 0.62 percentage points |
| Labels swapped for two subgroups | Use only the new images | 6.51 percentage points |

The advantage reversed even though both updates had access to the same new labels. In this experiment, the old examples could reinforce a rule that no longer applied.

These figures use random image selection as a baseline, with the source exposure parameter set to zero. Each result averages paired differences across seven labelling budgets and five random seeds. The size and direction of the effect depend on the shift and budget.

<details>
<summary>Verify the comparison in the published data</summary>

Open the [paired results table](results/summary/core/budget_averaged.csv). Filter for the following values.

| Column | Value |
| --- | --- |
| contrast | `SPA - AO [equal]` |
| metric | `target_accuracy` |
| budgets | `below_full_pool` |
| exposure | `0` |
| method | `random` |

Compare `posterior_control` with `posterior_swap` in the `evaluated_condition` column. Multiply `mean` by 100 to get percentage points. Positive values favour keeping the original data. Negative values favour updating on the newly labelled batch alone.

</details>

## How the experiments work

| Research question | Implementation | Results |
| --- | --- | --- |
| Which images should we label? | [Seven selection strategies](src/select.py), including random sampling and uncertainty sampling | [Selection and shift comparisons](results/summary/core/) |
| How much weight should the new images get? | [Weighting rules](src/weights.py) and [model updates](src/train.py) | [Weighting experiments](results/summary/fixed_share/) |
| Can the new labels help decide whether to keep the old data? | [Update policies](src/policies.py) | [Policy comparisons](results/summary/update_choice/) |

## Run the tests

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev --locked
uv run pytest -q
```

The synthetic tests run on a CPU without CIFAR-100. Tests requiring local data or archived runs skip when those files are absent.

The repository includes code, tests and [summary tables](results/summary/). Raw images, model checkpoints and training logs are excluded. The [experiment guide](REPRODUCING.md) covers data requirements, training commands, hardware settings and a failed run in the weighting experiment.

## Thesis

*One-Shot Target Sample Selection and Model Updating for Domain Adaptation across Distribution Shift Scenarios*

Computer Science and Engineering, Politecnico di Milano. Research conducted with ML cube.
