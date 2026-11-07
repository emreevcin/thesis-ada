"""CPU verification of UHerding bandwidth degeneration on the 2,000-source / 2,500-pool CIFAR features.

Evaluates both:
1. `uherding` (faithful original algorithm of Bae et al., ICLR 2025, Sec. 3.2 & Alg. 1):
   L2-normalised features, bandwidth h = min_{s_i != s_j in S, d > 0} ||s_i - s_j||_2,
   kernel k(u, v) = exp(-||u - v||_2^2 / h^2), source floor_u = max_{s in S} k(u, s),
   and margin uncertainty weight U(u) = 1 - (p_(1)(u) - p_(2)(u)).
2. `uherding_pool_bw` (adapted variant replacing the minimum source distance h with
   MaxHerding's 15-NN median pool bandwidth sigma on raw features).

Writes:
  results/summary/acquisition/uherding_cpu_verification.json
  results/summary/acquisition/uherding_cpu_verification_overlap.csv

python -m scripts.acquisition.verify_uherding_cpu
"""

import json
import time
from pathlib import Path

import numpy as np

from scripts.acquisition.screen_families import probabilities
from scripts.importance_weighting.check_density_candidates import MAIN_BUDGETS, load_main
from scripts.importance_weighting.check_gmm_stability import write_csv
from src import select

ROOT = Path(__file__).resolve().parents[2]
TRIALS = (6960, 6961, 6962, 6963, 6964)
RHOS = ("0", "0.6", "1")
COMPARE_METHODS = (
    "margin",
    "entropy",
    "least_confidence",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "uherding_pool_bw",
    "uherding_pool_bw_unconditioned",
    "badge",
    "clue",
)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = set(a.tolist()), set(b.tolist())
    return float(len(sa & sb) / len(sa | sb))


def main():
    out_dir = ROOT / "results/summary/acquisition"
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel_stats = []
    overlap_rows = []
    timings = {}

    for trial in TRIALS:
        ids, features, source_pos, pools = load_main(trial, device="cpu")
        run_dir = next(
            (ROOT / "results/cifar_source_validation/learning_rate").glob(f"source_split_*_{trial}")
        ) / "lr_0.003"
        ckpt = run_dir / "source_2000/best.pt"
        source_features = features[source_pos]

        for rho in RHOS:
            pool_pos = pools[rho]
            pool_features = features[pool_pos]
            probs = probabilities(pool_features, ckpt)

            # 1. Measure original UHerding kernel & floor statistics
            t0 = time.perf_counter()
            k_orig, floor_orig, h_orig = select.uherding_author_kernel_and_floor(pool_features, source_features)
            t_orig_kernel = time.perf_counter() - t0
            off_diag_mask = ~np.eye(len(pool_features), dtype=bool)
            off_diag_vals = k_orig[off_diag_mask]

            # 2. Measure MaxHerding / adapted pool-bandwidth kernel & floor statistics
            t0 = time.perf_counter()
            k_pool, floor_pool, sigma_pool = select.maxherding_kernel_and_floor(pool_features, source_features)
            t_pool_kernel = time.perf_counter() - t0
            off_diag_pool = k_pool[off_diag_mask]

            kernel_stats.append(
                dict(
                    trial=trial,
                    rho=float(rho),
                    n_source=int(len(source_features)),
                    n_pool=int(len(pool_features)),
                    author_h_min_source_l2_dist=float(h_orig),
                    author_kernel_offdiag_mean=float(off_diag_vals.mean()),
                    author_kernel_offdiag_median=float(np.median(off_diag_vals)),
                    author_kernel_offdiag_q99=float(np.quantile(off_diag_vals, 0.99)),
                    author_kernel_offdiag_max=float(off_diag_vals.max()),
                    author_floor_mean=float(floor_orig.mean()),
                    author_floor_median=float(np.median(floor_orig)),
                    author_floor_q99=float(np.quantile(floor_orig, 0.99)),
                    pool_bw_sigma_15nn=float(sigma_pool),
                    pool_bw_kernel_offdiag_mean=float(off_diag_pool.mean()),
                    pool_bw_kernel_offdiag_median=float(np.median(off_diag_pool)),
                    pool_bw_floor_mean=float(floor_pool.mean()),
                    pool_bw_floor_median=float(np.median(floor_pool)),
                    author_kernel_seconds=round(t_orig_kernel, 4),
                    pool_kernel_seconds=round(t_pool_kernel, 4),
                )
            )

            # 3. Precompute greedy-prefix selections at B=2500
            prefix_picks = {}
            for m in (
                "uherding",
                "uherding_pool_bw",
                "uherding_pool_bw_unconditioned",
                "margin",
                "entropy",
                "least_confidence",
                "maxherding_conditioned",
                "maxherding_unconditioned",
                "badge",
            ):
                t_start = time.perf_counter()
                prefix_picks[m] = select.select(
                    m, pool_features, probs, max(MAIN_BUDGETS[:-1]), source_features=source_features, seed=trial + 84000
                )
                elapsed = time.perf_counter() - t_start
                timings.setdefault(m, []).append(elapsed)

            for budget in MAIN_BUDGETS[:-1]:  # 25..2000 (at 2500 all select the entire pool)
                u_orig = prefix_picks["uherding"][:budget]
                u_pool = prefix_picks["uherding_pool_bw"][:budget]
                u_pool_uncond = prefix_picks["uherding_pool_bw_unconditioned"][:budget]

                # CLUE is refit per budget
                t_start = time.perf_counter()
                clue_picks = select.select(
                    "clue", pool_features, probs, budget, source_features=source_features, seed=trial + 84000
                )
                timings.setdefault(f"clue_B{budget}", []).append(time.perf_counter() - t_start)

                for other in COMPARE_METHODS:
                    other_picks = clue_picks if other == "clue" else prefix_picks[other][:budget]
                    overlap_rows.append(
                        dict(
                            trial=trial,
                            rho=float(rho),
                            budget=budget,
                            other_method=other,
                            uherding_author_jaccard=round(jaccard(u_orig, other_picks), 6),
                            uherding_author_shared_count=int(len(set(u_orig.tolist()) & set(other_picks.tolist()))),
                            uherding_author_exact_order_match=bool(np.array_equal(u_orig, other_picks)),
                            uherding_pool_bw_jaccard=round(jaccard(u_pool, other_picks), 6),
                            uherding_pool_bw_shared_count=int(len(set(u_pool.tolist()) & set(other_picks.tolist()))),
                            uherding_pool_bw_uncond_jaccard=round(jaccard(u_pool_uncond, other_picks), 6),
                        )
                    )

    write_csv(out_dir / "uherding_cpu_verification_overlap.csv", overlap_rows)

    # Aggregate summary across all 5 trials x 3 rhos (15 pools)
    summary_by_budget = {}
    for budget in MAIN_BUDGETS[:-1]:
        b_rows = [r for r in overlap_rows if r["budget"] == budget]
        summary_by_budget[str(budget)] = {}
        for other in COMPARE_METHODS:
            m_rows = [r for r in b_rows if r["other_method"] == other]
            summary_by_budget[str(budget)][other] = dict(
                uherding_author_mean_jaccard=round(float(np.mean([r["uherding_author_jaccard"] for r in m_rows])), 4),
                uherding_author_mean_shared=round(float(np.mean([r["uherding_author_shared_count"] for r in m_rows])), 2),
                uherding_pool_bw_mean_jaccard=round(float(np.mean([r["uherding_pool_bw_jaccard"] for r in m_rows])), 4),
                uherding_pool_bw_mean_shared=round(float(np.mean([r["uherding_pool_bw_shared_count"] for r in m_rows])), 2),
                uherding_pool_bw_uncond_mean_jaccard=round(
                    float(np.mean([r["uherding_pool_bw_uncond_jaccard"] for r in m_rows])), 4
                ),
            )

    summary = dict(
        description=(
            "CPU verification of original UHerding (Bae et al., ICLR 2025) vs adapted pool-bandwidth "
            "UHerding (`uherding_pool_bw`) on the 5 development repeats (6960-6964), N_S=2000, N_P=2500, D=512."
        ),
        n_trials=len(TRIALS),
        n_pools=len(kernel_stats),
        kernel_summary=dict(
            author_h_mean=round(float(np.mean([k["author_h_min_source_l2_dist"] for k in kernel_stats])), 5),
            author_h_min=round(float(np.min([k["author_h_min_source_l2_dist"] for k in kernel_stats])), 5),
            author_h_max=round(float(np.max([k["author_h_min_source_l2_dist"] for k in kernel_stats])), 5),
            author_offdiag_kernel_mean=float(np.mean([k["author_kernel_offdiag_mean"] for k in kernel_stats])),
            author_offdiag_kernel_q99=float(np.mean([k["author_kernel_offdiag_q99"] for k in kernel_stats])),
            author_floor_mean=float(np.mean([k["author_floor_mean"] for k in kernel_stats])),
            pool_bw_sigma_mean=round(float(np.mean([k["pool_bw_sigma_15nn"] for k in kernel_stats])), 5),
            pool_bw_offdiag_kernel_mean=round(float(np.mean([k["pool_bw_kernel_offdiag_mean"] for k in kernel_stats])), 5),
            pool_bw_floor_mean=round(float(np.mean([k["pool_bw_floor_mean"] for k in kernel_stats])), 5),
        ),
        mean_selection_seconds_at_B2500={
            k: round(float(np.mean(v)), 4) for k, v in timings.items()
        },
        overlap_by_budget=summary_by_budget,
        per_pool_kernel_stats=kernel_stats,
    )
    (out_dir / "uherding_cpu_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["kernel_summary"], indent=2))
    print("\nMean Jaccard at B=25 and B=250:")
    for b in ("25", "125", "250", "500"):
        print(f"  Budget B={b}:")
        for other in ("margin", "entropy", "maxherding_conditioned", "uherding_pool_bw", "badge", "clue"):
            row = summary_by_budget[b][other]
            print(
                f"    vs {other:26s}: author_jaccard={row['uherding_author_mean_jaccard']:.4f} "
                f"(shared {row['uherding_author_mean_shared']}/{b}), "
                f"pool_bw_jaccard={row['uherding_pool_bw_mean_jaccard']:.4f} "
                f"(shared {row['uherding_pool_bw_mean_shared']}/{b})"
            )


if __name__ == "__main__":
    main()
