"""Loss reduction for the source-plus-acquired weighting comparison."""

from torch.nn import functional as F


def weighted_cross_entropy(logits, labels, weights):
    """Apply globally normalised row weights and divide by batch row count.

    The caller must align each weight with its image and enforce the
    zero-total-weight policy before stepping the optimizer.
    """
    if weights.ndim != 1 or weights.shape != labels.shape or not weights.numel():
        raise ValueError("one weight per labelled row is required")
    losses = F.cross_entropy(logits, labels, reduction="none")
    return (losses * weights).mean()
 