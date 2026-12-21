"""Generate the two reviewer-requested extension analyses.

The script uses only deterministic computations and already frozen revision
outputs.  It produces:

* exact_audit_planning.csv: minimum simple-random-sample size for a finite
  pool under a fixed (N, K, epsilon, delta) planning scenario;
* answer_level_fdp_raw.csv and answer_level_fdp_aggregated.csv: empirical
  false-discovery proportions at the answer-set level.

The empirical FDP table is descriptive.  It is not a calibrated answer-level
false-discovery-rate guarantee.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, t as student_t


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results_revised"


def hypergeometric_upper_bounds_vectorized(
    population_size: int,
    sample_size: int,
    observed_successes: np.ndarray,
    delta: float,
) -> np.ndarray:
    """Return exact one-sided finite-population upper endpoints for many x.

    For each observed count x, the endpoint is the smallest integer K such
    that P(X <= x | N, K, n) <= delta under hypergeometric sampling.  The
    vectorized binary search implements the same definition as
    ``pacer_optimizer.hypergeometric_upper_bound``.
    """

    xs = np.asarray(observed_successes, dtype=int)
    if population_size <= 0:
        return np.zeros_like(xs)
    alpha = max(float(delta), 1e-12)
    if sample_size >= population_size:
        return xs.copy()

    lower = xs.copy()
    upper = np.full_like(xs, population_size)
    while np.any(lower < upper):
        active = lower < upper
        mid = (lower[active] + upper[active]) // 2
        cdf = hypergeom.cdf(xs[active], population_size, mid, sample_size)
        tail_is_small = cdf <= alpha
        active_upper = upper[active]
        active_lower = lower[active]
        active_upper[tail_is_small] = mid[tail_is_small]
        active_lower[~tail_is_small] = mid[~tail_is_small] + 1
        upper[active] = active_upper
        lower[active] = active_lower
    return lower


def _success_probability(
    population_size: int,
    true_successes: int,
    sample_size: int,
    epsilon: float,
    delta: float,
    xs: np.ndarray,
    upper: np.ndarray,
) -> float:
    probabilities = hypergeom.pmf(
        xs, population_size, true_successes, sample_size
    )
    # U_n(X) - X is the residual upper bound after subtracting audited
    # failures.  The event U_n(X) - X <= epsilon*N is the sampling success
    # event used by the resource-planning calculation.
    is_success = (upper - xs) <= epsilon * population_size
    probability = float(probabilities[is_success].sum())
    return min(1.0, max(0.0, probability))


def exact_audit_plan_grid(
    population_sizes: List[int],
    success_fractions: List[float],
    epsilon: float,
    delta: float,
) -> pd.DataFrame:
    """Compute n*(N, K, epsilon, delta) over a compact planning grid."""

    rows: List[Dict[str, float | int]] = []
    target_probability = 1.0 - delta

    for population_size in population_sizes:
        scenarios = [
            (fraction, int(round(fraction * population_size)))
            for fraction in success_fractions
        ]
        resolved: Dict[int, Dict[str, float | int]] = {}
        smallest_k = min(k for _, k in scenarios)
        largest_k = max(k for _, k in scenarios)

        for sample_size in range(0, population_size + 1):
            unresolved = [
                (fraction, k)
                for fraction, k in scenarios
                if k not in resolved
            ]
            if not unresolved:
                break

            if sample_size == 0:
                xs = np.zeros(1, dtype=int)
            else:
                xs_lower = max(0, smallest_k - (population_size - sample_size))
                xs_upper = min(sample_size, largest_k)
                xs = np.arange(xs_lower, xs_upper + 1, dtype=int)

            upper = hypergeometric_upper_bounds_vectorized(
                population_size, sample_size, xs, delta
            )
            for fraction, true_successes in unresolved:
                probability = _success_probability(
                    population_size,
                    true_successes,
                    sample_size,
                    epsilon,
                    delta,
                    xs,
                    upper,
                )
                if probability >= target_probability:
                    if sample_size == 0:
                        previous_probability = 0.0
                    else:
                        previous_xs_lower = max(
                            0,
                            smallest_k - (population_size - (sample_size - 1)),
                        )
                        previous_xs_upper = min(sample_size - 1, largest_k)
                        previous_xs = np.arange(
                            previous_xs_lower,
                            previous_xs_upper + 1,
                            dtype=int,
                        )
                        previous_upper = hypergeometric_upper_bounds_vectorized(
                            population_size,
                            sample_size - 1,
                            previous_xs,
                            delta,
                        )
                        previous_probability = _success_probability(
                            population_size,
                            true_successes,
                            sample_size - 1,
                            epsilon,
                            delta,
                            previous_xs,
                            previous_upper,
                        )
                    resolved[true_successes] = {
                        "N": population_size,
                        "k_over_N": fraction,
                        "K": true_successes,
                        "epsilon": epsilon,
                        "delta": delta,
                        "n_star": sample_size,
                        "n_star_over_N": sample_size / population_size,
                        "success_probability_at_n_star": probability,
                        "success_probability_at_n_star_minus_1": (
                            previous_probability
                        ),
                    }

        for fraction, true_successes in scenarios:
            if true_successes not in resolved:
                raise RuntimeError(
                    f"Planning grid failed to resolve N={population_size}, "
                    f"K={true_successes}."
                )
            rows.append(resolved[true_successes])

    return pd.DataFrame(rows).sort_values(
        ["N", "k_over_N"], kind="stable"
    )


def compute_answer_level_fdp(
    results_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute empirical answer-level FDP from the frozen budget sweep."""

    raw = pd.read_csv(results_dir / "budget_sweep_raw.csv")
    tp = pd.to_numeric(raw["tp"], errors="raise")
    fp = pd.to_numeric(raw["fp"], errors="raise")
    output_count = tp + fp
    raw = raw.copy()
    raw["output_count"] = output_count
    raw["fdp"] = np.where(output_count > 0, fp / output_count, 0.0)
    # Proxy-only executes no calls, while its result is still evaluated at
    # each budget scenario.  Use budget_axis so all policies can be compared
    # on the same five scenarios.
    raw["budget"] = raw["budget_axis"]
    columns = [
        "budget",
        "policy",
        "repeat",
        "tp",
        "fp",
        "output_count",
        "fnr",
        "f1",
        "fdp",
    ]
    fdp_raw = raw[columns].sort_values(
        ["budget", "policy", "repeat"], kind="stable"
    )

    aggregate_rows: List[Dict[str, float | str]] = []
    for (budget, policy), group in fdp_raw.groupby(
        ["budget", "policy"], sort=True
    ):
        n_repeats = len(group)
        mean = float(group["fdp"].mean())
        sd = float(group["fdp"].std(ddof=1)) if n_repeats > 1 else 0.0
        critical = (
            float(student_t.ppf(0.975, n_repeats - 1))
            if n_repeats > 1
            else 0.0
        )
        ci95 = critical * sd / np.sqrt(n_repeats)
        aggregate_rows.append(
            {
                "budget": int(budget),
                "policy": str(policy),
                "n_repeats": n_repeats,
                "answer_fdp_mean": mean,
                "answer_fdp_sd": sd,
                "answer_fdp_ci95_half": ci95,
                "fp_mean": float(group["fp"].mean()),
                "output_count_mean": float(group["output_count"].mean()),
            }
        )
    fdp_aggregated = pd.DataFrame(aggregate_rows)
    return fdp_raw, fdp_aggregated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Directory containing the authoritative revision outputs.",
    )
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(results_dir)

    planning = exact_audit_plan_grid(
        population_sizes=[600, 900, 1200],
        success_fractions=[0.31, 0.35, 0.40],
        epsilon=0.05,
        delta=0.05,
    )
    planning.to_csv(
        results_dir / "exact_audit_planning.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fdp_raw, fdp_aggregated = compute_answer_level_fdp(results_dir)
    fdp_raw.to_csv(
        results_dir / "answer_level_fdp_raw.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fdp_aggregated.to_csv(
        results_dir / "answer_level_fdp_aggregated.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(planning.to_string(index=False))
    pacer = fdp_aggregated[fdp_aggregated["policy"] == "pacer"]
    print("\nPACER empirical answer-level FDP:")
    print(
        pacer[
            [
                "budget",
                "answer_fdp_mean",
                "answer_fdp_sd",
                "answer_fdp_ci95_half",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
