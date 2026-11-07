"""Measure small-sample density bias on synthetic data with known densities.

Historical diagnostic of the superseded acquired-batch MIS variant: the MIS target density
is fitted on the acquired rows only. The thesis reference now fits it on the whole pool
(docs/decisions.md, D-10). Kept unchanged so the recorded results stay reproducible.

Run from the repository root with
python -m scripts.importance_weighting.check_density_null
"""

from collections import defaultdict
from statistics import median

import numpy as np

from src.weights import mis_weights, weight_diagnostics


SOURCE_COUNT = 2000
ACQUIRED_COUNTS = (25, 125)
DIMENSIONS = (8, 32, 128, 512)
REPEATS = 20
SEED = 8462
VARIANCE_FLOOR = 1e-6


def log_diagonal_normal(rows, mean, variance):
    return -0.5 * np.sum(np.log(2 * np.pi * variance) + (rows - mean) ** 2 / variance, axis=1)


def fitted_log_density(rows, fit_rows):
    variance = np.maximum(fit_rows.var(axis=0), VARIANCE_FLOOR)
    return log_diagonal_normal(rows, fit_rows.mean(axis=0), variance)


def diagnostics(log_source, log_acquired, acquired):
    result = mis_weights(log_source, log_acquired, int(acquired.sum()))
    return weight_diagnostics(result.final_weights, acquired)


def main():
    rng = np.random.default_rng(SEED)
    recorded = defaultdict(list)
    for acquired_count in ACQUIRED_COUNTS:
        count = SOURCE_COUNT + acquired_count
        acquired = np.arange(count) >= SOURCE_COUNT
        for _ in range(REPEATS):
            fit = rng.normal(size=(count, DIMENSIONS[-1]))
            probe = rng.normal(size=fit.shape)
            for dimension in DIMENSIONS:
                for shift in (0.0, 2.0):
                    fit_rows = fit[:, :dimension].copy()
                    probe_rows = probe[:, :dimension].copy()
                    fit_rows[acquired, 0] += shift
                    probe_rows[acquired, 0] += shift
                    source_fit, acquired_fit = fit_rows[~acquired], fit_rows[acquired]
                    for evaluation, rows in (("fit", fit_rows), ("probe", probe_rows)):
                        fitted = diagnostics(
                            fitted_log_density(rows, source_fit),
                            fitted_log_density(rows, acquired_fit),
                            acquired,
                        )
                        shifted_mean = np.zeros(dimension)
                        shifted_mean[0] = shift
                        exact = diagnostics(
                            log_diagonal_normal(rows, 0, 1),
                            log_diagonal_normal(rows, shifted_mean, 1),
                            acquired,
                        )
                        if shift == 0:
                            np.testing.assert_allclose(
                                [exact["acquired_share"], exact["ess_share"]],
                                [acquired_count / count, 1],
                                rtol=0,
                                atol=1e-12,
                            )
                        recorded[acquired_count, dimension, shift, evaluation].append(
                            (fitted["acquired_share"], fitted["ess_share"], exact["acquired_share"])
                        )
    print("| Acquired | Dimension | Shift | Rows | Fitted acquired share | Fitted ESS share | Exact acquired share |")
    print("|---:|---:|---:|---|---:|---:|---:|")
    for key, values in sorted(recorded.items()):
        shares = " | ".join(f"{100 * median(column):.2f}%" for column in zip(*values))
        print("| " + " | ".join(map(str, key)) + f" | {shares} |")


if __name__ == "__main__":
    main()
