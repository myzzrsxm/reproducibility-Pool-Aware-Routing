"""Reproduce the revised PACER analyses reported in the manuscript.

The script fixes the direction of uncertainty-first ordering, uses delta/2 for
each audited stage, reports all finite-population inputs, evaluates a discrete
allocation grid, and adds an order-stable nested-call diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, ttest_rel, wilcoxon

import pacer_optimizer as po

POLICY_OFFSETS = {"uniform": 0, "risk": 1, "pacer": 2}


def _ci_half(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    return float(student_t.ppf(0.975, n - 1) * np.std(values, ddof=1) / math.sqrt(n))


def _aggregate(raw: pd.DataFrame, keys: Sequence[str], metrics: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, float | str]] = []
    grouped = raw.groupby(list(keys), dropna=False)
    for key, part in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        row: Dict[str, float | str] = dict(zip(keys, key_tuple))
        row["n_repeats"] = len(part)
        for metric in metrics:
            values = part[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if len(finite):
                row[f"{metric}_mean"] = float(np.mean(finite))
                row[f"{metric}_ci95"] = _ci_half(finite)
            else:
                row[f"{metric}_mean"] = math.nan
                row[f"{metric}_ci95"] = math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _test_order(
    policy: str,
    positions: np.ndarray,
    probs: np.ndarray,
    df: pd.DataFrame,
    relevance: Dict[int, float],
    downstream: np.ndarray | None,
    cfg: po.PACERConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(positions) == 0:
        return positions
    if policy == "uniform":
        return rng.permutation(positions)
    if policy == "risk":
        score = -np.abs(probs[positions] - cfg.threshold)
    else:
        score = probs[positions].copy()
        if downstream is not None:
            score *= downstream[positions]
        score *= np.asarray(
            [
                0.25 + cfg.boundary_weight * float(relevance.get(int(index), 0.0))
                for index in positions
            ]
        )
    return positions[np.lexsort((positions, -score))]


def run_nested_sweep(
    cfg: po.PACERConfig, budgets: Sequence[int]
) -> pd.DataFrame:
    """Run policies as prefixes of one truth-blind call stream.

    This diagnostic separates the mechanical FNR rebound caused by resampling a
    different audit pool at each budget from comparisons among policies.  Audit
    slots use fixed random priorities; the experiment is not used to claim an
    additional finite-population certificate.
    """
    df = po.load_tweets(cfg.dataset)
    exact_join = po.airline_reference(df)
    budgets = sorted(int(value) for value in budgets)
    max_budget = max(budgets)
    policies = ("uniform", "risk", "pacer")
    rows: List[Dict[str, float | str]] = []
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = po.stratified_split(
            df, cfg.seed + 1009 * repeat
        )
        _, _, p1, p2 = po.fit_proxies(df, train_idx, cal_idx, cfg)
        for policy in policies:
            rng = np.random.default_rng(
                cfg.seed + 104729 * repeat + POLICY_OFFSETS[policy]
            )
            keep1 = (p1 >= cfg.threshold).copy()
            keep2 = (p2 >= cfg.threshold).copy()
            finals = keep1 & keep2
            stage1 = test_idx[p1[test_idx] < cfg.threshold]
            stage2 = test_idx[p2[test_idx] < cfg.threshold]
            rel1 = po._rank_relevant(df, stage1, finals, cfg.top_k)
            rel2 = po._rank_relevant(df, stage2, finals, cfg.top_k)
            order1 = _test_order(
                policy, stage1, p1, df, rel1, p2, cfg, rng
            )
            order2 = _test_order(
                policy, stage2, p2, df, rel2, None, cfg, rng
            )
            audit1 = rng.permutation(stage1)
            audit2 = rng.permutation(stage2)
            ptr1 = ptr2 = aptr1 = aptr2 = 0
            resolved1: set[int] = set()
            resolved2: set[int] = set()
            utility1 = float(
                np.sum(p1[stage1] * p2[stage1] * (1.0 - p1[stage1]))
            )
            utility2 = float(np.sum(p2[stage2] * (1.0 - p2[stage2])))
            share1 = utility1 / (utility1 + utility2) if utility1 + utility2 else 0.5

            def next_exploit(stage: int) -> int | None:
                nonlocal ptr1, ptr2
                if stage == 1:
                    while ptr1 < len(order1):
                        index = int(order1[ptr1])
                        ptr1 += 1
                        if index not in resolved1:
                            return index
                else:
                    while ptr2 < len(order2):
                        index = int(order2[ptr2])
                        ptr2 += 1
                        if index not in resolved2 and keep1[index]:
                            return index
                return None

            def next_audit(stage: int) -> int | None:
                nonlocal aptr1, aptr2
                order = audit1 if stage == 1 else audit2
                pointer = aptr1 if stage == 1 else aptr2
                resolved = resolved1 if stage == 1 else resolved2
                while pointer < len(order):
                    index = int(order[pointer])
                    pointer += 1
                    if index in resolved:
                        continue
                    if stage == 2 and not keep1[index]:
                        continue
                    if stage == 1:
                        aptr1 = pointer
                    else:
                        aptr2 = pointer
                    return index
                if stage == 1:
                    aptr1 = pointer
                else:
                    aptr2 = pointer
                return None

            for call in range(1, max_budget + 1):
                audit_slot = (call % 5) == 0
                stage = 1 if (call / 5.0) % 1.0 <= share1 else 2
                if audit_slot:
                    index = next_audit(stage) or next_audit(3 - stage)
                else:
                    index = next_exploit(stage) or next_exploit(3 - stage)
                    if index is not None and index in stage2:
                        stage = 2
                if index is None:
                    continue
                if stage == 1:
                    # A stage-2-only index becomes a stage-1 call after fallback.
                    if index not in resolved1:
                        keep1[index] = bool(df.iloc[index]["y1"] == 1)
                        resolved1.add(index)
                elif keep1[index] and index not in resolved2:
                    keep2[index] = bool(df.iloc[index]["y2"] == 1)
                    resolved2.add(index)

                if call not in budgets:
                    continue
                test_mask = np.zeros(len(df), dtype=bool)
                test_mask[test_idx] = True
                gold_mask = (
                    test_mask
                    & (df["y1"].to_numpy() == 1)
                    & (df["y2"].to_numpy() == 1)
                )
                gold = po.topk_query(
                    df, gold_mask, cfg.top_k, exact_join=exact_join
                )
                observed = po.topk_query(
                    df,
                    test_mask & keep1 & keep2,
                    cfg.top_k,
                    exact_join=exact_join,
                )
                metrics = po.query_metrics(observed, gold)
                rows.append(
                    {
                        "budget": call,
                        "policy": policy,
                        "repeat": repeat,
                        **{key: float(value) for key, value in metrics.items()},
                    }
                )
    raw = pd.DataFrame(rows)
    return raw


def run_allocation_grid(
    cfg: po.PACERConfig, budgets: Sequence[int]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Solve a restricted discrete relaxation of Eq. (4) on calibration."""
    df = po.load_tweets(cfg.dataset)
    exact_join = po.airline_reference(df)
    gammas = (0.0, 0.1, 0.2, 0.3)
    shares = (0.25, 0.50, 0.75)
    rows: List[Dict[str, float | str]] = []
    selected_rows: List[Dict[str, float | str]] = []
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = po.stratified_split(
            df, cfg.seed + 1009 * repeat
        )
        _, _, p1, p2 = po.fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = po.PipelineDecisions(
            keep1=p1 >= cfg.threshold, keep2=p2 >= cfg.threshold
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
            candidates: List[Tuple[float, float, float, po.PACERConfig]] = []
            for gamma in gammas:
                for share in shares:
                    local = po.PACERConfig(
                        **{
                            **asdict(cfg),
                            "budget": int(budget),
                            "audit_fraction": gamma,
                            "stage_share1": share,
                        }
                    )
                    cal_metrics = po.evaluate_policy(
                        "pacer",
                        df,
                        cal_idx,
                        p1,
                        p2,
                        influence,
                        exact_join,
                        local,
                        seed_offset=repeat,
                    )
                    # The objective is the maximum-statum plug-in estimate from
                    # Eq. (4); because no candidate reaches the target in most
                    # splits, ties are resolved by answer FNR.
                    objective = float(cal_metrics["risk_diagnostic_max_weight"])
                    if not math.isfinite(objective):
                        objective = float(cal_metrics["fnr"])
                    if gamma > 0.0:
                        # gamma=0 is retained as the requested no-audit
                        # control, but excluded from the feasible allocation
                        # set because it cannot support a certificate.
                        candidates.append(
                            (objective, float(cal_metrics["fnr"]), gamma, local)
                        )
                    rows.append(
                        {
                            "repeat": repeat,
                            "calibration_or_test": "test",
                            "budget": budget,
                            "gamma": gamma,
                            "stage_share1": share,
                            **{
                                key: float(cal_metrics[key])
                                for key in (
                                    "fnr", "f1", "risk_diagnostic_max_weight"
                                )
                            },
                        }
                    )
            _, _, selected_gamma, selected_cfg = min(
                candidates, key=lambda item: (item[0], item[1], item[2])
            )
            test_metrics = po.evaluate_policy(
                "pacer",
                df,
                test_idx,
                p1,
                p2,
                influence,
                exact_join,
                selected_cfg,
                seed_offset=repeat,
            )
            selected_rows.append(
                {
                    "repeat": repeat,
                    "budget": budget,
                    "selected_gamma": selected_gamma,
                    "selected_stage_share1": selected_cfg.stage_share1,
                    "fnr": test_metrics["fnr"],
                    "f1": test_metrics["f1"],
                    "risk_diagnostic_max_weight": test_metrics[
                        "risk_diagnostic_max_weight"
                    ],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(selected_rows)


def run_outputs(cfg: po.PACERConfig, outputs: Sequence[int]) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main 10-split budget sweep with the corrected policies.
    po.save_budget_sweep(cfg, outputs)
    for filename in (
        "budget_sweep_raw.csv",
        "budget_sweep_aggregated.csv",
        "budget_sweep_comparisons.csv",
        "budget_sweep.png",
    ):
        source = out_dir / filename
        # Files are already written to cfg.out_dir.
        if not source.exists():
            raise FileNotFoundError(source)

    # Order-stable nested-prefix diagnostic.
    nested = run_nested_sweep(cfg, outputs)
    nested.to_csv(out_dir / "nested_prefix_raw.csv", index=False)
    nested_agg = _aggregate(
        nested, ["budget", "policy"], ["fnr", "f1", "jaccard"]
    )
    nested_agg.to_csv(out_dir / "nested_prefix_aggregated.csv", index=False)

    # Restricted finite-grid allocation relaxation and gamma sensitivity.
    grid_raw, selected = run_allocation_grid(cfg, (600, 1200))
    grid_raw.to_csv(out_dir / "allocation_grid_raw.csv", index=False)
    selected.to_csv(out_dir / "allocation_selected_raw.csv", index=False)
    grid_agg = _aggregate(
        grid_raw,
        ["budget", "gamma", "stage_share1"],
        ["fnr", "f1", "risk_diagnostic_max_weight"],
    )
    grid_agg.to_csv(out_dir / "allocation_grid_aggregated.csv", index=False)
    selected_agg = _aggregate(
        selected,
        ["budget"],
        ["fnr", "f1", "risk_diagnostic_max_weight"],
    )
    selected_agg["selected_gamma_mean"] = [
        selected[selected["budget"] == budget]["selected_gamma"].mean()
        for budget in selected_agg["budget"]
    ]
    selected_agg["selected_stage_share1_mean"] = [
        selected[selected["budget"] == budget]["selected_stage_share1"].mean()
        for budget in selected_agg["budget"]
    ]
    selected_agg.to_csv(out_dir / "allocation_selected_aggregated.csv", index=False)

    summary = {
        "config": {**asdict(cfg), "band_edges": list(cfg.band_edges)},
        "budgets": list(outputs),
        "allocation_grid": {
            "gammas": [0.0, 0.1, 0.2, 0.3],
            "stage_shares": [0.25, 0.50, 0.75],
        },
    }
    (out_dir / "revision_run.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/Tweets.csv")
    parser.add_argument("--out-dir", default="results_revised")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--budgets", default="300,600,900,1200,1500"
    )
    args = parser.parse_args()
    budgets = tuple(
        int(value) for value in args.budgets.split(",") if value.strip()
    )
    cfg = po.PACERConfig(
        dataset=args.dataset,
        budget=max(budgets),
        repeats=args.repeats,
        out_dir=args.out_dir,
    )
    run_outputs(cfg, budgets)


if __name__ == "__main__":
    main()
