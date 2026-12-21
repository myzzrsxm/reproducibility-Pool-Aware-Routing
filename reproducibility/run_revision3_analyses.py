"""Revision-3 analyses on frozen predictions, labels, and decision rules.

The script is deterministic and does not use an external model endpoint. It
adds:

* descriptive record-level one-sided bootstrap analyses for the main budget
  sweep;
* an accepted-set false-positive audit planning simulation and a four-population
  false-negative/false-positive count certificate;
* an offline comparison of SRS, score-stratified non-uniform sampling, and
  pure score-ordered selection on the unresolved false-negative pools.

The bootstrap and audit analyses are conditional on the fitted proxies and
decision masks. They are analyses of one frozen workload, not measurements
from independent datasets or real LLM endpoints.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, t as student_t

import pacer_optimizer as po


POLICIES = (
    "proxy",
    "uniform",
    "risk",
    "marginal_gain",
    "pacer_no_boundary",
    "pacer",
)
POLICY_LABELS = {
    "proxy": "Proxy only",
    "uniform": "Uniform verification",
    "risk": "Uncertainty first",
    "marginal_gain": "Marginal-gain (no audit)",
    "pacer_no_boundary": "Boundary-free policy",
    "pacer": "Fixed policy",
}
SHORT_LABELS = {
    "proxy": "Proxy",
    "uniform": "Uniform",
    "risk": "Uncertainty",
    "marginal_gain": "Marginal",
    "pacer_no_boundary": "No-boundary",
    "pacer": "Fixed",
}


def hypergeometric_upper_bounds(
    population_size: int,
    sample_size: int,
    observed_successes: int,
    delta: float,
) -> int:
    """Exact one-sided finite-population upper endpoint."""

    if population_size <= 0:
        return 0
    x = int(observed_successes)
    n = min(int(sample_size), int(population_size))
    if n >= population_size:
        return x
    alpha = max(float(delta), 1e-12)
    lower = x
    upper = population_size
    while lower < upper:
        mid = (lower + upper) // 2
        if hypergeom.cdf(x, population_size, mid, n) <= alpha:
            upper = mid
        else:
            lower = mid + 1
    return int(lower)


def _mean_ci(values: Iterable[float]) -> Tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    if len(array) == 0:
        return math.nan, math.nan, math.nan
    mean = float(array.mean())
    if len(array) < 2:
        return mean, mean, mean
    half = float(
        student_t.ppf(0.975, len(array) - 1)
        * array.std(ddof=1)
        / math.sqrt(len(array))
    )
    return mean, mean - half, mean + half


def _aggregate(
    frame: pd.DataFrame,
    keys: Sequence[str],
    metrics: Sequence[str],
) -> pd.DataFrame:
    rows: List[Dict[str, float | int | str]] = []
    grouped = frame.groupby(list(keys), sort=True, dropna=False)
    for key, part in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: Dict[str, float | int | str] = dict(zip(keys, key_tuple))
        row["n_repeats"] = int(len(part))
        for metric in metrics:
            mean, low, high = _mean_ci(part[metric].to_numpy(dtype=float))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_sweep(
    df: pd.DataFrame,
    cfg: po.PACERConfig,
    budgets: Sequence[int],
    n_bootstrap: int,
    bootstrap_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Record bootstrap conditional on fitted predictions and decisions."""

    exact_join = po.airline_reference(df)
    policies = POLICY_LABELS.keys()
    policy_rows: List[Dict[str, float | str]] = []
    comparison_rows: List[Dict[str, float | str]] = []
    policy_boot: Dict[Tuple[int, str], List[np.ndarray]] = {
        (budget, policy): []
        for budget in budgets
        for policy in policies
    }
    comparison_boot: Dict[Tuple[int, str], List[np.ndarray]] = {
        (budget, comparison): []
        for budget in budgets
        for comparison in ("uniform", "risk")
    }

    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = po.stratified_split(
            df, cfg.seed + 1009 * repeat
        )
        _, _, p1, p2 = po.fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = po.PipelineDecisions(
            keep1=p1 >= cfg.threshold,
            keep2=p2 >= cfg.threshold,
        )
        cal_mask = np.zeros(len(df), dtype=bool)
        cal_mask[cal_idx] = True
        gold_cal_mask = (
            cal_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold_cal = po.topk_query(
            df, gold_cal_mask, cfg.top_k, exact_join=exact_join
        )
        influence = po._influence_tables(
            df, cal_idx, p1, p2, proxy_decisions, gold_cal, cfg
        )
        test_mask = np.zeros(len(df), dtype=bool)
        test_mask[test_idx] = True
        gold_mask = (
            test_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold = po.topk_query(df, gold_mask, cfg.top_k, exact_join=exact_join)
        # The query returns a set of tweet identifiers. The source snapshot
        # contains a small number of duplicate identifiers, so resampling all
        # raw rows would count the same answer more than once and would shift
        # the point estimate away from the answer-set FNR reported by the main
        # experiment. Keep the first test record for each identifier and use
        # these unique identifiers as the descriptive bootstrap units.
        all_test_ids = df.iloc[test_idx]["tweet_id"].to_numpy(dtype=str)
        unique_positions = ~pd.Series(all_test_ids).duplicated().to_numpy()
        test_ids = all_test_ids[unique_positions]
        gold_indicator = np.asarray([tweet_id in gold for tweet_id in test_ids])

        stable_rng = np.random.default_rng(bootstrap_seed + repeat)
        weights = stable_rng.multinomial(
            len(test_ids),
            np.full(len(test_ids), 1.0 / len(test_ids), dtype=float),
            size=n_bootstrap,
        ).astype(np.float64)
        denominator = weights @ gold_indicator.astype(np.float64)
        if np.any(denominator <= 0):
            raise RuntimeError("Bootstrap draw contained no reference answers.")

        for budget in budgets:
            observed_by_policy: Dict[str, np.ndarray] = {}
            for policy in policies:
                local_cfg = po.PACERConfig(
                    **{
                        **asdict(cfg),
                        "budget": 0 if policy == "proxy" else int(budget),
                    }
                )
                decisions, _ = po.execute_policy(
                    policy,
                    df,
                    test_idx,
                    p1,
                    p2,
                    influence,
                    local_cfg,
                    seed_offset=repeat,
                )
                observed = po.topk_query(
                    df,
                    test_mask & decisions.keep1 & decisions.keep2,
                    cfg.top_k,
                    exact_join=exact_join,
                )
                observed_by_policy[policy] = np.asarray(
                    [tweet_id in observed for tweet_id in test_ids]
                )
                missing = gold.difference(observed)
                missing_indicator = np.asarray(
                    [tweet_id in missing for tweet_id in test_ids]
                )
                point_fnr = float(missing_indicator[gold_indicator].mean())
                boot = (weights @ missing_indicator.astype(np.float64)) / (
                    denominator
                )
                policy_boot[(budget, policy)].append(boot)
                policy_rows.append(
                    {
                        "budget": int(budget),
                        "policy": policy,
                        "repeat": repeat,
                        "fnr": point_fnr,
                        "missing_answers": float(missing_indicator.sum()),
                        "reference_answers": float(gold_indicator.sum()),
                        "bootstrap_sd": float(boot.std(ddof=1)),
                    }
                )

            for baseline in ("uniform", "risk"):
                left_missing = gold_indicator & ~observed_by_policy["pacer"]
                right_missing = gold_indicator & ~observed_by_policy[baseline]
                diff_boot = (
                    weights
                    @ (
                        left_missing.astype(np.float64)
                        - right_missing.astype(np.float64)
                    )
                ) / denominator
                comparison_boot[(budget, baseline)].append(diff_boot)
                point = float(
                    left_missing[gold_indicator].mean()
                    - right_missing[gold_indicator].mean()
                )
                comparison_rows.append(
                    {
                        "budget": int(budget),
                        "comparison": f"pacer_minus_{baseline}",
                        "repeat": repeat,
                        "mean_diff": point,
                    }
                )

    policy_summary: List[Dict[str, float | int | str]] = []
    for budget in budgets:
        for policy in policies:
            point_part = pd.DataFrame(policy_rows)
            point_part = point_part[
                (point_part["budget"] == budget)
                & (point_part["policy"] == policy)
            ]
            pooled_boot = np.mean(
                np.vstack(policy_boot[(budget, policy)]), axis=0
            )
            low, high = np.quantile(pooled_boot, [0.025, 0.975])
            policy_summary.append(
                {
                    "budget": int(budget),
                    "policy": policy,
                    "fnr_mean": float(point_part["fnr"].mean()),
                    "missing_answers_mean": float(
                        point_part["missing_answers"].mean()
                    ),
                    "reference_answers_mean": float(
                        point_part["reference_answers"].mean()
                    ),
                    "bootstrap_ci95_low": float(low),
                    "bootstrap_ci95_high": float(high),
                    "bootstrap_sd_mean": float(
                        point_part["bootstrap_sd"].mean()
                    ),
                }
            )

    comparison_summary: List[Dict[str, float | int | str]] = []
    raw_comparisons = pd.DataFrame(comparison_rows)
    for budget in budgets:
        for baseline in ("uniform", "risk"):
            pooled_boot = np.mean(
                np.vstack(comparison_boot[(budget, baseline)]), axis=0
            )
            low, high = np.quantile(pooled_boot, [0.025, 0.975])
            part = raw_comparisons[
                (raw_comparisons["budget"] == budget)
                & (
                    raw_comparisons["comparison"]
                    == f"pacer_minus_{baseline}"
                )
            ]
            comparison_summary.append(
                {
                    "budget": int(budget),
                    "comparison": f"pacer_minus_{baseline}",
                    "mean_diff": float(part["mean_diff"].mean()),
                    "bootstrap_ci95_low": float(low),
                    "bootstrap_ci95_high": float(high),
                    "bootstrap_probability_favorable": float(
                        np.mean(pooled_boot < 0.0)
                    ),
                }
            )

    return pd.DataFrame(policy_summary), pd.DataFrame(comparison_summary)


def _sample_without_replacement(
    population: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(population) == 0 or sample_size <= 0:
        return np.asarray([], dtype=int)
    size = min(int(sample_size), len(population))
    return rng.choice(population, size=size, replace=False)


def _accepted_audit_simulation(
    df: pd.DataFrame,
    cfg: po.PACERConfig,
    budgets: Sequence[int],
    audit_rates: Sequence[float],
    simulation_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate four SRS audits on frozen final policy decisions."""

    exact_join = po.airline_reference(df)
    rows: List[Dict[str, float | int]] = []
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = po.stratified_split(
            df, cfg.seed + 1009 * repeat
        )
        _, _, p1, p2 = po.fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = po.PipelineDecisions(
            keep1=p1 >= cfg.threshold,
            keep2=p2 >= cfg.threshold,
        )
        cal_mask = np.zeros(len(df), dtype=bool)
        cal_mask[cal_idx] = True
        gold_cal_mask = (
            cal_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold_cal = po.topk_query(
            df, gold_cal_mask, cfg.top_k, exact_join=exact_join
        )
        influence = po._influence_tables(
            df, cal_idx, p1, p2, proxy_decisions, gold_cal, cfg
        )
        for budget in budgets:
            local_cfg = po.PACERConfig(
                **{**asdict(cfg), "budget": int(budget)}
            )
            decisions, _ = po.execute_policy(
                "pacer",
                df,
                test_idx,
                p1,
                p2,
                influence,
                local_cfg,
                seed_offset=repeat,
            )
            keep1 = decisions.keep1
            keep2 = decisions.keep2
            y1 = df["y1"].to_numpy(dtype=int)
            y2 = df["y2"].to_numpy(dtype=int)

            populations = {
                "fn1": test_idx[np.asarray(~keep1[test_idx])],
                "fp1": test_idx[np.asarray(keep1[test_idx])],
                "fn2": test_idx[
                    np.asarray(keep1[test_idx] & ~keep2[test_idx])
                ],
                "fp2": test_idx[
                    np.asarray(keep1[test_idx] & keep2[test_idx])
                ],
            }
            error_labels = {
                "fn1": y1,
                "fp1": 1 - y1,
                "fn2": y2,
                "fp2": 1 - y2,
            }
            for rate_index, rate in enumerate(audit_rates):
                rng = np.random.default_rng(
                    simulation_seed
                    + 100000 * repeat
                    + 1000 * int(budget)
                    + rate_index
                )
                row: Dict[str, float | int] = {
                    "budget": int(budget),
                    "repeat": repeat,
                    "audit_rate": float(rate),
                }
                residuals: Dict[str, int] = {}
                for cell in ("fn1", "fn2", "fp1", "fp2"):
                    population = populations[cell]
                    labels = error_labels[cell]
                    n_population = len(population)
                    n_sample = min(
                        n_population, int(math.ceil(rate * n_population))
                    )
                    sampled = _sample_without_replacement(
                        population, n_sample, rng
                    )
                    x = int(labels[sampled].sum()) if len(sampled) else 0
                    upper = hypergeometric_upper_bounds(
                        n_population,
                        n_sample,
                        x,
                        cfg.delta / 4.0,
                    )
                    residual = max(0, upper - x)
                    residuals[cell] = residual
                    row[f"{cell}_n"] = n_population
                    row[f"{cell}_a"] = n_sample
                    row[f"{cell}_x"] = x
                    row[f"{cell}_u"] = upper
                    row[f"{cell}_r"] = residual

                single_fn_count = residuals["fn1"] + residuals["fn2"]
                dual_count = (
                    residuals["fn1"]
                    + residuals["fn2"]
                    + residuals["fp1"]
                    + residuals["fp2"]
                )
                row["single_fn_count_ucb"] = single_fn_count
                row["dual_count_ucb"] = dual_count
                row["dual_answer_loss_ucb_fraction"] = (
                    min(36.0, float(dual_count)) / 36.0
                )
                rows.append(row)

    raw = pd.DataFrame(rows)
    metrics = [
        "fn1_r",
        "fn2_r",
        "fp1_r",
        "fp2_r",
        "single_fn_count_ucb",
        "dual_count_ucb",
        "dual_answer_loss_ucb_fraction",
    ]
    aggregated = _aggregate(raw, ["budget", "audit_rate"], metrics)
    return raw, aggregated


def _stratified_allocation(
    population_size: int,
    strata_sizes: np.ndarray,
    proxy_variance: np.ndarray,
    total_sample: int,
) -> np.ndarray:
    """Neyman-type allocation clipped to stratum population sizes."""

    total_sample = min(int(total_sample), int(population_size))
    if total_sample <= 0 or population_size <= 0:
        return np.zeros_like(strata_sizes, dtype=int)
    weights = strata_sizes.astype(float) * np.sqrt(
        np.maximum(proxy_variance, 1e-12)
    )
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = strata_sizes.astype(float)
    raw = total_sample * weights / weights.sum()
    allocation = np.floor(raw).astype(int)
    allocation = np.minimum(allocation, strata_sizes.astype(int))
    remainder = total_sample - int(allocation.sum())
    fractional = raw - allocation
    fractional[allocation >= strata_sizes] = -1.0
    while remainder > 0:
        available = allocation < strata_sizes
        if not np.any(available):
            break
        candidates = np.flatnonzero(available)
        index = int(candidates[np.argmax(fractional[candidates])])
        allocation[index] += 1
        fractional[index] = -1.0
        remainder -= 1
    return allocation


def _stratified_certificate_residual(
    population: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    total_sample: int,
    delta: float,
    rng: np.random.Generator,
    n_strata: int = 4,
) -> Tuple[int, int]:
    """Return residual UCB and observed residual for four quantile strata."""

    if len(population) == 0:
        return 0, 0
    order = np.argsort(scores[population], kind="mergesort")
    partitions = np.array_split(order, n_strata)
    sizes = np.asarray([len(part) for part in partitions])
    means = np.asarray(
        [
            float(scores[population[part]].mean()) if len(part) else 0.0
            for part in partitions
        ]
    )
    allocation = _stratified_allocation(
        len(population),
        sizes,
        means * (1.0 - means),
        total_sample,
    )
    residual_upper = 0
    residual_observed = 0
    alpha = delta / float(n_strata)
    for part, n_population_stratum, n_sample in zip(
        partitions, sizes, allocation
    ):
        stratum_population = population[part]
        sampled = _sample_without_replacement(
            stratum_population, int(n_sample), rng
        )
        x = int(labels[sampled].sum()) if len(sampled) else 0
        upper = hypergeometric_upper_bounds(
            int(n_population_stratum),
            int(n_sample),
            x,
            alpha,
        )
        residual_upper += max(0, upper - x)
        sampled_set = set(sampled.tolist())
        residual_observed += int(
            sum(
                labels[index]
                for index in stratum_population
                if index not in sampled_set
            )
        )
    return int(residual_upper), int(residual_observed)


def _sampling_design_comparison(
    df: pd.DataFrame,
    cfg: po.PACERConfig,
    budgets: Sequence[int],
    audit_rates: Sequence[float],
    simulation_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare exact SRS, exact score-stratified, and adaptive selection."""

    exact_join = po.airline_reference(df)
    rows: List[Dict[str, float | int]] = []
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = po.stratified_split(
            df, cfg.seed + 1009 * repeat
        )
        _, _, p1, p2 = po.fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = po.PipelineDecisions(
            keep1=p1 >= cfg.threshold,
            keep2=p2 >= cfg.threshold,
        )
        cal_mask = np.zeros(len(df), dtype=bool)
        cal_mask[cal_idx] = True
        gold_cal_mask = (
            cal_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold_cal = po.topk_query(
            df, gold_cal_mask, cfg.top_k, exact_join=exact_join
        )
        influence = po._influence_tables(
            df, cal_idx, p1, p2, proxy_decisions, gold_cal, cfg
        )
        y1 = df["y1"].to_numpy(dtype=int)
        y2 = df["y2"].to_numpy(dtype=int)
        for budget in budgets:
            local_cfg = po.PACERConfig(
                **{**asdict(cfg), "budget": int(budget)}
            )
            decisions, _ = po.execute_policy(
                "pacer",
                df,
                test_idx,
                p1,
                p2,
                influence,
                local_cfg,
                seed_offset=repeat,
            )
            keep1 = decisions.keep1
            keep2 = decisions.keep2
            pools = {
                "stage1": (
                    test_idx[np.asarray(~keep1[test_idx])],
                    y1,
                    p1,
                ),
                "stage2": (
                    test_idx[
                        np.asarray(keep1[test_idx] & ~keep2[test_idx])
                    ],
                    y2,
                    p2,
                ),
            }
            for rate_index, rate in enumerate(audit_rates):
                rng = np.random.default_rng(
                    simulation_seed
                    + 1000000
                    + 100000 * repeat
                    + 1000 * int(budget)
                    + rate_index
                )
                row: Dict[str, float | int] = {
                    "budget": int(budget),
                    "repeat": repeat,
                    "audit_rate": float(rate),
                }
                srs_total = 0
                stratified_total = 0
                srs_observed_total = 0
                adaptive_observed_total = 0
                for stage, (population, labels, scores) in pools.items():
                    n_population = len(population)
                    n_sample = min(
                        n_population, int(math.ceil(rate * n_population))
                    )
                    sampled = _sample_without_replacement(
                        population, n_sample, rng
                    )
                    x = int(labels[sampled].sum()) if len(sampled) else 0
                    upper = hypergeometric_upper_bounds(
                        n_population,
                        n_sample,
                        x,
                        cfg.delta / 2.0,
                    )
                    srs_total += max(0, upper - x)
                    sampled_set = set(sampled.tolist())
                    srs_observed_total += int(
                        sum(
                            labels[index]
                            for index in population
                            if index not in sampled_set
                        )
                    )
                    stratified_upper, _ = (
                        _stratified_certificate_residual(
                            population,
                            labels,
                            scores,
                            n_sample,
                            cfg.delta / 2.0,
                            rng,
                        )
                    )
                    stratified_total += stratified_upper
                    ordered = population[
                        np.lexsort(
                            (
                                population,
                                -scores[population],
                            )
                        )
                    ]
                    adaptive_set = set(ordered[:n_sample].tolist())
                    adaptive_observed_total += int(
                        sum(
                            labels[index]
                            for index in population
                            if index not in adaptive_set
                        )
                    )
                    row[f"{stage}_n"] = n_population
                    row[f"{stage}_a"] = n_sample
                row["srs_exact_record_ucb"] = srs_total
                row["stratified_exact_record_ucb"] = stratified_total
                row["srs_observed_residual"] = srs_observed_total
                row["adaptive_observed_residual"] = adaptive_observed_total
                rows.append(row)

    raw = pd.DataFrame(rows)
    aggregated = _aggregate(
        raw,
        ["budget", "audit_rate"],
        [
            "srs_exact_record_ucb",
            "stratified_exact_record_ucb",
            "srs_observed_residual",
            "adaptive_observed_residual",
        ],
    )
    return raw, aggregated


def _plot_budget_sweep(
    metrics: pd.DataFrame,
    comparisons: pd.DataFrame,
    output: Path,
) -> None:
    """Draw the revised two-panel budget diagnostic."""

    colors = {
        "proxy": "#6b7280",
        "uniform": "#4c78a8",
        "risk": "#f58518",
        "marginal_gain": "#b279a2",
        "pacer_no_boundary": "#54a24b",
        "pacer": "#111827",
    }
    linestyles = {
        "proxy": ":",
        "uniform": "--",
        "risk": "-.",
        "marginal_gain": (0, (1, 2)),
        "pacer_no_boundary": (0, (4, 1, 1, 1)),
        "pacer": "-",
    }
    markers = {
        "proxy": "s",
        "uniform": "o",
        "risk": "^",
        "marginal_gain": "D",
        "pacer_no_boundary": "P",
        "pacer": "X",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    comma_axis = FuncFormatter(lambda value, _position: f"{int(value):,}")
    left = axes[0]
    for baseline, color, label in (
        ("uniform", "#4c78a8", "Fixed policy - Uniform"),
        ("risk", "#f58518", "Fixed policy - Uncertainty first"),
    ):
        part = comparisons[
            comparisons["comparison"] == f"pacer_minus_{baseline}"
        ].sort_values("budget")
        left.plot(
            part["budget"],
            part["mean_diff"],
            color=color,
            marker="o",
            linewidth=1.7,
            label=label,
        )
        left.fill_between(
            part["budget"],
            part["bootstrap_ci95_low"],
            part["bootstrap_ci95_high"],
            color=color,
            alpha=0.16,
            linewidth=0,
        )
    left.axhline(0.0, color="#374151", linewidth=0.9)
    left.set_xlabel("Reference-label calls")
    left.set_ylabel("Paired FNR difference")
    left.set_title("(a) Difference from baselines")
    left.grid(alpha=0.22)
    left.xaxis.set_major_formatter(comma_axis)
    left.legend(frameon=False, fontsize=8, loc="upper right")

    right = axes[1]
    for policy, label in POLICY_LABELS.items():
        part = metrics[metrics["policy"] == policy].sort_values("budget")
        line = right.plot(
            part["budget"],
            part["fnr_mean"],
            color=colors[policy],
            linestyle=linestyles[policy],
            marker=markers[policy],
            markersize=4.5,
            linewidth=1.6,
            label=label,
        )[0]
        right.fill_between(
            part["budget"],
            part["bootstrap_ci95_low"],
            part["bootstrap_ci95_high"],
            color=colors[policy],
            alpha=0.055,
            linewidth=0,
        )
    final = (
        metrics.sort_values("budget")
        .groupby("policy", as_index=False)
        .tail(1)
        .set_index("policy")
    )
    right.annotate(
        "Tie at 1,500: Uniform verification,\n"
        f"Marginal-gain, and Fixed policy ({final.loc['pacer', 'fnr_mean']:.4f})",
        xy=(1500, final.loc["pacer", "fnr_mean"]),
        xytext=(1575, 0.300),
        va="center",
        ha="left",
        fontsize=6.8,
        color="#111827",
        arrowprops={
            "arrowstyle": "-",
            "color": "#111827",
            "linewidth": 0.7,
        },
        annotation_clip=False,
    )
    right.annotate(
        "Boundary-free policy "
        f"({final.loc['pacer_no_boundary', 'fnr_mean']:.4f})",
        xy=(1500, final.loc["pacer_no_boundary", "fnr_mean"]),
        xytext=(1575, 0.350),
        va="center",
        ha="left",
        fontsize=6.8,
        color=colors["pacer_no_boundary"],
        arrowprops={
            "arrowstyle": "-",
            "color": colors["pacer_no_boundary"],
            "linewidth": 0.7,
        },
        annotation_clip=False,
    )
    right.annotate(
        f"Uncertainty first ({final.loc['risk', 'fnr_mean']:.4f})",
        xy=(1500, final.loc["risk", "fnr_mean"]),
        xytext=(1575, 0.375),
        va="center",
        ha="left",
        fontsize=6.8,
        color=colors["risk"],
        arrowprops={
            "arrowstyle": "-",
            "color": colors["risk"],
            "linewidth": 0.7,
        },
        annotation_clip=False,
    )
    right.set_xlim(250, 2350)
    right.set_ylim(0.285, 0.405)
    right.set_xlabel("Reference-label calls")
    right.set_ylabel("Mean end-to-end FNR")
    right.set_title("(b) Six budgeted policies")
    right.grid(alpha=0.22)
    right.xaxis.set_major_formatter(comma_axis)
    right.text(
        0.03,
        0.04,
        "0.05 target is below the plotted range\n"
        "Minimum fixed-policy FNR: 0.3129 at 1,200 calls\n"
        "Tie at 1,500 calls: Fixed policy / Uniform / Marginal",
        transform=right.transAxes,
        fontsize=7.0,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1"},
    )
    handles, labels = right.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=7.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=350, bbox_inches="tight")
    fig.savefig(
        output.with_suffix(".pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/Tweets.csv")
    parser.add_argument("--out-dir", default="results_revised")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--budgets", default="300,600,900,1200,1500"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    budgets = tuple(
        int(value) for value in args.budgets.split(",") if value.strip()
    )
    cfg = po.PACERConfig(
        dataset=args.dataset,
        budget=max(budgets),
        repeats=args.repeats,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = po.load_tweets(cfg.dataset)

    bootstrap_metrics, bootstrap_comparisons = _bootstrap_sweep(
        df,
        cfg,
        budgets,
        n_bootstrap=args.bootstrap,
        bootstrap_seed=args.seed + 900001,
    )
    bootstrap_metrics.to_csv(
        out_dir / "record_bootstrap_aggregated.csv", index=False
    )
    bootstrap_comparisons.to_csv(
        out_dir / "record_bootstrap_comparisons.csv", index=False
    )

    accepted_raw, accepted_aggregated = _accepted_audit_simulation(
        df,
        cfg,
        budgets=(600, 1200),
        audit_rates=(0.10, 0.25, 0.50, 0.75, 1.00),
        simulation_seed=args.seed + 1_100_001,
    )
    accepted_raw.to_csv(
        out_dir / "accepted_audit_simulation_raw.csv", index=False
    )
    accepted_aggregated.to_csv(
        out_dir / "accepted_audit_simulation_aggregated.csv", index=False
    )

    design_raw, design_aggregated = _sampling_design_comparison(
        df,
        cfg,
        budgets=(600, 1200),
        audit_rates=(0.10, 0.25, 0.50),
        simulation_seed=args.seed + 2_200_001,
    )
    design_raw.to_csv(
        out_dir / "sampling_design_comparison_raw.csv", index=False
    )
    design_aggregated.to_csv(
        out_dir / "sampling_design_comparison_aggregated.csv", index=False
    )

    _plot_budget_sweep(
        bootstrap_metrics,
        bootstrap_comparisons,
        out_dir / "budget_sweep_revised.png",
    )

    manifest = {
        "config": {**asdict(cfg), "band_edges": list(cfg.band_edges)},
        "bootstrap": {
            "n_bootstrap": args.bootstrap,
            "unit": (
                "unique test tweet identifiers (first record per identifier), "
                "conditional on fixed predictions and decisions"
            ),
            "interval": "percentile 95% interval of split-averaged FNR",
            "scope": "descriptive for one frozen workload; not a cross-dataset CI",
        },
        "accepted_audit_simulation": {
            "budgets": [600, 1200],
            "audit_rates": [0.10, 0.25, 0.50, 0.75, 1.00],
            "delta_per_cell": cfg.delta / 4.0,
            "populations": ["fn1", "fn2", "fp1", "fp2"],
            "scope": (
                "planning simulation of four record-count upper endpoints; "
                "not an answer-level rank-displacement certificate"
            ),
        },
        "sampling_design_comparison": {
            "budgets": [600, 1200],
            "audit_rates": [0.10, 0.25, 0.50],
            "srs_alpha_per_stage": cfg.delta / 2.0,
            "stratified_alpha_per_stage_stratum": cfg.delta / 8.0,
            "strata": 4,
            "allocation": "Neyman-type proxy-variance allocation",
            "adaptive_certificate": False,
            "adaptive_scope": (
                "observed residual only; score-ordered selection does not "
                "satisfy the finite-population probability design"
            ),
        },
    }
    (out_dir / "revision3_analysis_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(bootstrap_comparisons.to_string(index=False))
    print(accepted_aggregated.to_string(index=False))
    print(design_aggregated.to_string(index=False))


if __name__ == "__main__":
    main()
