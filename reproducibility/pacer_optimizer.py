"""PACER: Pipeline-Aware Certified Error-budget Routing.

The module contains a reproducible research prototype for budget allocation
across a chain of semantic operators followed by exact relational operators.
It is intentionally self-contained except for NumPy, SciPy, pandas, and
matplotlib so that the reported experiments can be rerun from a clean Python
environment.

The statistical statement produced by this code is an operator-level,
finite-population risk bound relative to oracle/reference labels. The
end-to-end quantity is a plug-in diagnostic conditional on calibrated
counterfactual false-negative deletion weights, not an end-to-end certificate.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import hypergeom, t as student_t, ttest_rel, wilcoxon


OPERATIONAL_REASONS = {
    "Bad Flight",
    "Cancelled Flight",
    "Flight Attendant Complaints",
    "Flight Booking Problems",
    "Late Flight",
    "Lost Luggage",
    "Damaged Luggage",
}

POLICY_LABELS = {
    "proxy": "Proxy only",
    "uniform": "Uniform verification",
    "risk": "Uncertainty first",
    "pacer_no_boundary": "PACER without boundary score",
    "marginal_gain": "Marginal-gain heuristic",
    "pacer": "PACER",
    "oracle": "Oracle upper bound",
}


@dataclass(frozen=True)
class PACERConfig:
    dataset: str
    budget: int = 1200
    target_fnr: float = 0.05
    delta: float = 0.05
    audit_fraction: float = 0.20
    threshold: float = 0.50
    top_k: int = 6
    seed: int = 20261215
    repeats: int = 5
    out_dir: str = "results"
    alpha_text: float = 1.0
    max_vocab: int = 12000
    band_edges: Tuple[float, float] = (0.20, 0.40)
    boundary_weight: float = 0.75
    stage_share1: Optional[float] = None


@dataclass
class PipelineDecisions:
    keep1: np.ndarray
    keep2: np.ndarray
    oracle_calls: int = 0


@dataclass
class CalibrationInfluence:
    """Empirical counterfactual deletion weights estimated on calibration data."""

    weight1: Dict[Tuple[str, str], float]
    weight2: Dict[Tuple[str, str], float]
    pooled_weight1: float
    pooled_weight2: float
    max_weight1: float
    max_weight2: float
    stage_value1: float
    stage_value2: float


def load_tweets(path: str | Path) -> pd.DataFrame:
    """Load and normalise the Twitter US Airline Sentiment dataset."""
    df = pd.read_csv(path)
    required = {
        "tweet_id",
        "airline",
        "airline_sentiment",
        "negativereason",
        "retweet_count",
        "text",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["tweet_id"] = df["tweet_id"].astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["airline"] = df["airline"].fillna("Unknown").astype(str)
    df["retweet_count"] = pd.to_numeric(
        df["retweet_count"], errors="coerce"
    ).fillna(0).astype(int)
    df["y1"] = (df["airline_sentiment"] == "negative").astype(int)
    df["y2"] = df["negativereason"].isin(OPERATIONAL_REASONS).astype(int)
    # A second-stage label is only meaningful among negative tweets.
    df["y2_conditioned"] = df["y2"]
    df["id_num"] = pd.to_numeric(df["tweet_id"], errors="coerce").fillna(0).astype(np.int64)
    return df.reset_index(drop=True)


TOKEN_RE = re.compile(r"[a-z][a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class NaiveBayesTextProxy:
    """A compact multinomial NB proxy with one-dimensional probability calibration."""

    def __init__(self, alpha: float = 1.0, max_vocab: int = 12000):
        self.alpha = alpha
        self.max_vocab = max_vocab
        self.vocab: Dict[str, int] = {}
        self.log_prior_ratio = 0.0
        self.log_token_ratio = np.zeros(0, dtype=np.float64)
        self.slope = 1.0
        self.intercept = 0.0

    def _counts(self, texts: Sequence[str]) -> List[Dict[str, int]]:
        return [dict((t, row.count(t)) for t in set(row)) for row in map(tokenize, texts)]

    def fit(self, texts: Sequence[str], y: np.ndarray) -> "NaiveBayesTextProxy":
        token_rows = [tokenize(x) for x in texts]
        frequency: Dict[str, int] = {}
        for row in token_rows:
            for token in row:
                frequency[token] = frequency.get(token, 0) + 1
        top = sorted(frequency.items(), key=lambda x: (-x[1], x[0]))[: self.max_vocab]
        self.vocab = {token: i for i, (token, _) in enumerate(top)}
        self.log_token_ratio = np.zeros(len(self.vocab), dtype=np.float64)

        y = np.asarray(y, dtype=int)
        counts = np.zeros((2, len(self.vocab)), dtype=np.float64)
        doc_counts = np.zeros(2, dtype=np.float64)
        for row, label in zip(token_rows, y):
            doc_counts[label] += 1
            for token in row:
                idx = self.vocab.get(token)
                if idx is not None:
                    counts[label, idx] += 1
        if doc_counts.min() == 0:
            raise ValueError("Both classes must occur in the proxy training data")
        self.log_prior_ratio = math.log(doc_counts[1] / doc_counts[0])
        smoothed = counts + self.alpha
        totals = smoothed.sum(axis=1, keepdims=True)
        self.log_token_ratio = np.log(smoothed[1] / totals[1]) - np.log(
            smoothed[0] / totals[0]
        )
        return self

    def decision_function(self, texts: Sequence[str]) -> np.ndarray:
        if not self.vocab:
            raise RuntimeError("The proxy has not been fitted")
        n_tokens = len(self.vocab)
        out = np.empty(len(texts), dtype=np.float64)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                out[i] = self.log_prior_ratio
                continue
            score = self.log_prior_ratio
            hits = 0
            for token in tokens:
                idx = self.vocab.get(token)
                if idx is not None:
                    score += float(self.log_token_ratio[idx])
                    hits += 1
            # Length normalisation reduces the NB overconfidence bias.
            out[i] = score / max(1.0, math.sqrt(hits + 1.0))
        return out

    def calibrate(self, scores: np.ndarray, y: np.ndarray) -> "NaiveBayesTextProxy":
        scores = np.asarray(scores, dtype=float)

        def objective(params: np.ndarray) -> Tuple[float, np.ndarray]:
            a, b = params
            z = np.clip(a * scores + b, -35.0, 35.0)
            prob = expit(z)
            eps = 1e-9
            loss = -np.mean(
                y * np.log(prob + eps) + (1 - y) * np.log(1 - prob + eps)
            )
            diff = (prob - y) / len(y)
            grad = np.array([np.dot(diff, scores), diff.sum()])
            return float(loss + 1e-4 * (a * a + (a - 1) ** 2)), grad + np.array(
                [2e-4 * a + 2e-4 * (a - 1), 0.0]
            )

        result = minimize(
            objective,
            x0=np.array([1.0, 0.0]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.05, 5.0), (-8.0, 8.0)],
        )
        if not result.success:
            raise RuntimeError(f"Proxy calibration failed: {result.message}")
        self.slope, self.intercept = map(float, result.x)
        return self

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        raw = self.decision_function(texts)
        return expit(np.clip(self.slope * raw + self.intercept, -35.0, 35.0))


def stratified_split(
    df: pd.DataFrame, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return train, calibration, and test indices stratified by joint label."""
    rng = np.random.default_rng(seed)
    groups: Dict[int, List[int]] = {}
    joint = (df["y1"].to_numpy() * 2 + df["y2"].to_numpy()).astype(int)
    for idx, label in enumerate(joint):
        groups.setdefault(int(label), []).append(idx)
    train: List[int] = []
    calibration: List[int] = []
    test: List[int] = []
    for label in sorted(groups):
        indices = np.asarray(groups[label], dtype=int)
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(round(0.60 * n))
        n_cal = int(round(0.20 * n))
        train.extend(indices[:n_train])
        calibration.extend(indices[n_train : n_train + n_cal])
        test.extend(indices[n_train + n_cal :])
    return (
        np.asarray(train, dtype=int),
        np.asarray(calibration, dtype=int),
        np.asarray(test, dtype=int),
    )


def fit_proxies(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    cal_idx: np.ndarray,
    cfg: PACERConfig,
) -> Tuple[NaiveBayesTextProxy, NaiveBayesTextProxy, np.ndarray, np.ndarray]:
    train = df.iloc[train_idx]
    cal = df.iloc[cal_idx]
    texts_all = df["text"].tolist()

    model1 = NaiveBayesTextProxy(cfg.alpha_text, cfg.max_vocab)
    model1.fit(train["text"].tolist(), train["y1"].to_numpy())
    raw1 = model1.decision_function(texts_all)
    model1.calibrate(raw1[cal_idx], cal["y1"].to_numpy())
    p1 = model1.predict_proba(texts_all)

    train_neg = train[train["y1"] == 1]
    cal_neg = cal[cal["y1"] == 1]
    model2 = NaiveBayesTextProxy(cfg.alpha_text, cfg.max_vocab)
    model2.fit(train_neg["text"].tolist(), train_neg["y2"].to_numpy())
    raw2 = model2.decision_function(texts_all)
    model2.calibrate(raw2[cal_neg.index.to_numpy()], cal_neg["y2"].to_numpy())
    p2 = model2.predict_proba(texts_all)
    return model1, model2, p1, p2


def confidence_band(prob: np.ndarray, edges: Tuple[float, float]) -> np.ndarray:
    low, high = edges
    return np.where(prob < low, "low", np.where(prob < high, "medium", "high"))


def topk_query(
    df: pd.DataFrame,
    qualified: np.ndarray,
    top_k: int,
    group_col: str = "airline",
    score_col: str = "retweet_count",
    exact_join: Optional[pd.DataFrame] = None,
) -> set[str]:
    """Run exact join plus grouped top-k and return a set of tweet identifiers."""
    working = df.loc[qualified, ["tweet_id", group_col, score_col, "id_num"]].copy()
    if exact_join is not None:
        working = working.merge(exact_join, on=group_col, how="inner", validate="many_to_one")
    output: List[str] = []
    for _, group in working.groupby(group_col, sort=True):
        ordered = group.sort_values(
            [score_col, "id_num", "tweet_id"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        output.extend(ordered["tweet_id"].head(top_k).tolist())
    return set(output)


def query_metrics(observed: set[str], gold: set[str]) -> Dict[str, float]:
    tp = len(observed.intersection(gold))
    fp = len(observed.difference(gold))
    fn = len(gold.difference(observed))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    fnr = fn / (tp + fn) if tp + fn else 0.0
    fpr = fp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    jaccard = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "fnr": fnr,
        "fpr": fpr,
        "f1": f1,
        "jaccard": jaccard,
    }


def _influence_tables(
    df: pd.DataFrame,
    cal_idx: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    decisions: PipelineDecisions,
    gold: set[str],
    cfg: PACERConfig,
) -> CalibrationInfluence:
    """Estimate counterfactual false-negative deletion weights on calibration.

    For a stratum, ``w^-_{i,s}`` is the fraction of unresolved calibration
    false negatives whose deletion removes a reference answer. This quantity
    conditions on false negatives, as required by the composition lemma. It is
    deliberately different from true-positive retention.
    """
    cal = df.iloc[cal_idx].copy().reset_index(drop=True)
    cal["p1"] = p1[cal_idx]
    cal["p2"] = p2[cal_idx]
    cal["band1"] = confidence_band(cal["p1"].to_numpy(), cfg.band_edges)
    cal["band2"] = confidence_band(cal["p2"].to_numpy(), cfg.band_edges)
    cal["is_gold"] = cal["tweet_id"].isin(gold).astype(int)
    cal["d1"] = decisions.keep1[cal_idx].astype(int)
    cal["d2"] = decisions.keep2[cal_idx].astype(int)

    unresolved1 = (cal["d1"].to_numpy() == 0) & (cal["y1"].to_numpy() == 1)
    unresolved2 = (
        (cal["d1"].to_numpy() == 1)
        & (cal["d2"].to_numpy() == 0)
        & (cal["y2"].to_numpy() == 1)
    )
    is_gold = cal["is_gold"].to_numpy() == 1

    inf1 = np.full(len(cal), np.nan)
    for (airline, band), positions in cal.groupby(["airline", "band1"]).groups.items():
        pos = np.asarray(list(positions), dtype=int)
        failures = unresolved1[pos]
        denom = int(failures.sum())
        value = float((failures & is_gold[pos]).sum() / denom) if denom else 0.0
        inf1[pos] = value

    inf2 = np.full(len(cal), np.nan)
    for (airline, band), positions in cal.groupby(["airline", "band2"]).groups.items():
        pos = np.asarray(list(positions), dtype=int)
        failures = unresolved2[pos]
        denom = int(failures.sum())
        value = float((failures & is_gold[pos]).sum() / denom) if denom else 0.0
        inf2[pos] = value

    table1 = (
        pd.DataFrame(
            {
                "airline": cal["airline"],
                "band": cal["band1"],
                "influence": np.nan_to_num(inf1, nan=0.0),
            }
        )
        .groupby(["airline", "band"])["influence"]
        .mean()
        .to_dict()
    )
    table2 = (
        pd.DataFrame(
            {
                "airline": cal["airline"],
                "band": cal["band2"],
                "influence": np.nan_to_num(inf2, nan=0.0),
            }
        )
        .groupby(["airline", "band"])["influence"]
        .mean()
        .to_dict()
    )

    pooled_weight1 = float(
        (unresolved1 & is_gold).sum() / max(1, int(unresolved1.sum()))
    )
    pooled_weight2 = float(
        (unresolved2 & is_gold).sum() / max(1, int(unresolved2.sum()))
    )
    max_weight1 = max(table1.values(), default=0.0)
    max_weight2 = max(table2.values(), default=0.0)

    candidate1 = (cal["d1"].to_numpy() == 0) & (cal["p1"].to_numpy() < cfg.threshold)
    candidate2 = (cal["d1"].to_numpy() == 1) & (cal["d2"].to_numpy() == 0) & (
        cal["p2"].to_numpy() < cfg.threshold
    )
    score1 = cal["p1"].to_numpy()[candidate1] * np.nan_to_num(
        inf1[candidate1], nan=0.0
    )
    score2 = cal["p2"].to_numpy()[candidate2] * np.nan_to_num(
        inf2[candidate2], nan=0.0
    )
    return CalibrationInfluence(
        weight1={k: float(v) for k, v in table1.items()},
        weight2={k: float(v) for k, v in table2.items()},
        pooled_weight1=pooled_weight1,
        pooled_weight2=pooled_weight2,
        max_weight1=float(max_weight1),
        max_weight2=float(max_weight2),
        stage_value1=float(score1.sum()),
        stage_value2=float(score2.sum()),
    )


def hypergeometric_upper_bound(
    population_size: int, sample_size: int, observed_successes: int, delta: float
) -> int:
    """Exact one-sided finite-population upper bound for total successes.

    Under simple random sampling without replacement, K is the number of false
    negatives in the finite unresolved population.  The returned value is the
    smallest integer K such that P(X <= observed | K) <= delta.
    """
    n_pop = int(population_size)
    n_samp = int(sample_size)
    x = int(observed_successes)
    if n_pop <= 0:
        return 0
    if n_samp >= n_pop:
        return x
    x = max(0, min(x, n_samp))
    alpha = max(delta, 1e-12)
    lo, hi = x, n_pop
    # hypergeom.cdf is non-increasing in K. We seek the first K with tail <= delta.
    while lo < hi:
        mid = (lo + hi) // 2
        p_lower = float(hypergeom.cdf(x, n_pop, mid, n_samp))
        if p_lower <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return int(lo)


def _select_stage_budget(
    policy: str,
    budget: int,
    df: pd.DataFrame,
    test_idx: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    influence: CalibrationInfluence,
    cfg: PACERConfig,
) -> Tuple[int, int]:
    if policy in {"proxy", "oracle"} or budget <= 0:
        return 0, 0
    if policy == "uniform":
        return budget // 2, budget - budget // 2
    if cfg.stage_share1 is not None:
        b1 = int(round(budget * cfg.stage_share1))
        return min(budget, b1), budget - min(budget, b1)

    te = df.iloc[test_idx]
    cand1 = (d1[test_idx] == 0) & (p1[test_idx] < cfg.threshold)
    cand2 = (d1[test_idx] == 1) & (d2[test_idx] == 0) & (p2[test_idx] < cfg.threshold)
    active1 = test_idx[(d1[test_idx] == 0)]
    active2 = test_idx[(d1[test_idx] == 1) & (d2[test_idx] == 0)]
    final_proxy = d1 & d2
    rel1 = _rank_relevant(df, active1, final_proxy, cfg.top_k)
    rel2 = _rank_relevant(df, active2, final_proxy, cfg.top_k)
    if policy == "risk":
        s1 = float(p1[test_idx][cand1].sum())
        s2 = float(p2[test_idx][cand2].sum())
    elif policy in {"pacer_no_boundary", "marginal_gain"}:
        s1 = float((p1[test_idx] * (1.0 - p1[test_idx]))[cand1].sum())
        s2 = float((p2[test_idx] * (1.0 - p2[test_idx]))[cand2].sum())
    else:
        # The next semantic operator is a measurable survival factor: a
        # recovered stage-1 row is useful only if stage 2 is likely to accept
        # it. Stage 2 has no downstream semantic operator.
        weight1 = p2[test_idx]
        weight2 = np.ones(len(test_idx), dtype=float)
        weight1 *= np.asarray(
            [0.25 + 0.75 * rel1.get(int(idx), 0.0) for idx in test_idx],
            dtype=float,
        )
        weight2 *= np.asarray(
            [0.25 + 0.75 * rel2.get(int(idx), 0.0) for idx in test_idx],
            dtype=float,
        )
        s1 = float((p1[test_idx] * weight1)[cand1].sum())
        s2 = float((p2[test_idx] * weight2)[cand2].sum())
    if s1 + s2 <= 0:
        return budget // 2, budget - budget // 2
    b1 = int(round(budget * s1 / (s1 + s2)))
    return min(budget, b1), budget - min(budget, b1)


def _verification_order(
    policy: str,
    positions: np.ndarray,
    probs: np.ndarray,
    airlines: np.ndarray,
    influence: Dict[Tuple[str, str], float],
    cfg: PACERConfig,
    rng: np.random.Generator,
    relevance: Optional[Dict[int, float]] = None,
    downstream_probs: Optional[np.ndarray] = None,
) -> np.ndarray:
    if len(positions) == 0:
        return positions
    if policy == "uniform":
        return rng.permutation(positions)
    if policy == "risk":
        # Uncertainty-first checks the points closest to the decision
        # boundary, rather than the lowest-probability points.
        score = -np.abs(probs[positions] - cfg.threshold)
    elif policy == "marginal_gain":
        p = probs[positions]
        score = p * (1.0 - p)
        if relevance is not None:
            score *= np.asarray(
                [0.25 + cfg.boundary_weight * relevance.get(int(i), 0.0)
                 for i in positions],
                dtype=float,
            )
    else:
        score = probs[positions]
        if downstream_probs is not None:
            score = score * downstream_probs[positions]
        if relevance is not None and policy != "pacer_no_boundary":
            score = score * np.asarray(
                [0.25 + cfg.boundary_weight * relevance.get(int(i), 0.0)
                 for i in positions],
                dtype=float,
            )
    # Stable tie-break by identifier order makes repeated runs deterministic after
    # the random generator has fixed the split.
    order = np.lexsort((positions, -score))
    return positions[order]


def _rank_relevant(
    df: pd.DataFrame,
    candidate_indices: np.ndarray,
    final_mask: np.ndarray,
    top_k: int,
) -> Dict[int, float]:
    """Return exact structural top-k exposure for candidate corrections.

    A candidate receives exposure 1 only when its deterministic ranking key can
    enter the current top-k boundary in its airline group.  This is not an
    estimate: it follows directly from the exact ranking key.  False positives
    may still make the gain zero, which is why calibrated semantic exposure is
    multiplied on top of this structural factor.
    """
    if len(candidate_indices) == 0:
        return {}
    keys: Dict[str, List[Tuple[int, int]]] = {}
    accepted = df.loc[final_mask, ["airline", "retweet_count", "id_num"]]
    for airline, group in accepted.groupby("airline"):
        ordered = group.sort_values(
            ["retweet_count", "id_num"], ascending=[False, False], kind="mergesort"
        )
        keys[str(airline)] = [
            (int(r), int(i))
            for r, i in zip(ordered["retweet_count"], ordered["id_num"])
        ]
    out: Dict[int, float] = {}
    lookup = df[["airline", "retweet_count", "id_num"]]
    for idx in candidate_indices:
        idx_int = int(idx)
        airline = str(lookup.iloc[idx_int]["airline"])
        candidate_key = (
            int(lookup.iloc[idx_int]["retweet_count"]),
            int(lookup.iloc[idx_int]["id_num"]),
        )
        boundary = keys.get(airline, [])[:top_k]
        if len(boundary) < top_k:
            out[idx_int] = 1.0
        else:
            threshold = boundary[-1]
            # Add deterministic identifier as an ultimate tie-break.
            out[idx_int] = 1.0 if candidate_key >= threshold else 0.0
    return out


def execute_policy(
    policy: str,
    df: pd.DataFrame,
    test_idx: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    influence: CalibrationInfluence,
    cfg: PACERConfig,
    seed_offset: int = 0,
) -> Tuple[PipelineDecisions, Dict[str, float]]:
    """Execute a policy on the test split and return decisions plus audit stats."""
    decisions = PipelineDecisions(
        keep1=(p1 >= cfg.threshold).copy(),
        keep2=(p2 >= cfg.threshold).copy(),
    )
    if policy in {"proxy", "oracle"}:
        if policy == "oracle":
            decisions.keep1 = df["y1"].to_numpy().astype(bool).copy()
            decisions.keep2 = df["y2"].to_numpy().astype(bool).copy()
            decisions.oracle_calls = len(test_idx)
        return decisions, {
            "audit_n1": 0.0,
            "audit_a1": 0.0,
            "audit_s1": 0.0,
            "audit_x1": 0.0,
            "audit_ratio1": 0.0,
            "audit_n2": 0.0,
            "audit_a2": 0.0,
            "audit_s2": 0.0,
            "audit_x2": 0.0,
            "audit_ratio2": 0.0,
        }

    rng = np.random.default_rng(cfg.seed + 7919 * seed_offset)
    b1, b2 = _select_stage_budget(
        policy,
        cfg.budget,
        df,
        test_idx,
        p1,
        p2,
        decisions.keep1,
        decisions.keep2,
        influence,
        cfg,
    )
    airlines = df["airline"].to_numpy()
    active1 = test_idx[(~decisions.keep1[test_idx])]
    if b1 > len(active1):
        b2 += b1 - len(active1)
        b1 = len(active1)
    audit_fraction = 0.0 if policy == "marginal_gain" else cfg.audit_fraction
    exploitation1 = int(round(b1 * (1.0 - audit_fraction)))
    audit1 = b1 - exploitation1
    exploitation2 = int(round(b2 * (1.0 - audit_fraction)))
    audit2 = b2 - exploitation2

    # Stage 1 exploitation: choose proxy-negative rows to verify/correct.
    relevance1 = _rank_relevant(
        df, active1, decisions.keep1 & decisions.keep2, cfg.top_k
    )
    ordered1 = _verification_order(
        policy,
        active1,
        p1,
        airlines,
        influence.weight1,
        cfg,
        rng,
        relevance=relevance1,
        downstream_probs=p2,
    )
    calls = 0
    chosen1 = ordered1[:exploitation1]
    for idx in chosen1:
        decisions.keep1[idx] = bool(df.iloc[idx]["y1"] == 1)
        calls += 1

    # Audit stage 1 is sampled uniformly from the unresolved stage-1 population.
    chosen1_set = set(chosen1.tolist())
    remaining1 = np.asarray(
        [idx for idx in active1 if idx not in chosen1_set], dtype=int
    )
    audit_pool1 = remaining1
    audit_sample1 = rng.choice(
        audit_pool1, size=min(audit1, len(audit_pool1)), replace=False
    ) if len(audit_pool1) else np.asarray([], dtype=int)
    x1 = int(df.iloc[audit_sample1]["y1"].sum()) if len(audit_sample1) else 0
    for idx in audit_sample1:
        decisions.keep1[idx] = bool(df.iloc[idx]["y1"] == 1)
        calls += 1

    # Stage 2 pool is defined after all stage-1 decisions are final.
    active2_initial = test_idx[
        decisions.keep1[test_idx] & (~decisions.keep2[test_idx])
    ]
    if b2 > len(active2_initial):
        unused2 = b2 - len(active2_initial)
        b2 = len(active2_initial)
        # Use otherwise idle calls on still-unresolved stage-1 candidates.
        already1 = set(chosen1.tolist()).union(set(audit_sample1.tolist()))
        extra1 = np.asarray(
            [idx for idx in active1 if idx not in already1], dtype=int
        )
        extra_order = _verification_order(
            policy,
            extra1,
            p1,
            airlines,
            influence.weight1,
            cfg,
            rng,
            relevance=relevance1,
            downstream_probs=p2,
        )
        for idx in extra_order[:unused2]:
            decisions.keep1[idx] = bool(df.iloc[idx]["y1"] == 1)
            calls += 1
        exploitation2 = int(round(b2 * (1.0 - audit_fraction)))
        audit2 = b2 - exploitation2
    active2 = test_idx[
        decisions.keep1[test_idx] & (~decisions.keep2[test_idx])
    ]
    relevance2 = _rank_relevant(
        df, active2, decisions.keep1 & decisions.keep2, cfg.top_k
    )
    ordered2 = _verification_order(
        policy,
        active2,
        p2,
        airlines,
        influence.weight2,
        cfg,
        rng,
        relevance=relevance2,
    )
    chosen2 = ordered2[:exploitation2]
    for idx in chosen2:
        decisions.keep2[idx] = bool(df.iloc[idx]["y2"] == 1)
        calls += 1
    chosen2_set = set(chosen2.tolist())
    remaining2 = np.asarray(
        [idx for idx in active2 if idx not in chosen2_set], dtype=int
    )
    audit_pool2 = remaining2
    audit_sample2 = rng.choice(
        audit_pool2, size=min(audit2, len(audit_pool2)), replace=False
    ) if len(audit_pool2) else np.asarray([], dtype=int)
    x2 = int(df.iloc[audit_sample2]["y2"].sum()) if len(audit_sample2) else 0
    for idx in audit_sample2:
        decisions.keep2[idx] = bool(df.iloc[idx]["y2"] == 1)
        calls += 1
    decisions.oracle_calls = calls
    population1 = float(len(audit_pool1))
    population2 = float(len(audit_pool2))
    requested1 = float(audit1)
    requested2 = float(audit2)
    return decisions, {
        "audit_n1": population1,
        "audit_a1": requested1,
        "audit_s1": float(len(audit_sample1)),
        "audit_x1": float(x1),
        "audit_ratio1": requested1 / population1 if population1 else 0.0,
        "audit_n2": population2,
        "audit_a2": requested2,
        "audit_s2": float(len(audit_sample2)),
        "audit_x2": float(x2),
        "audit_ratio2": requested2 / population2 if population2 else 0.0,
    }


def evaluate_policy(
    policy: str,
    df: pd.DataFrame,
    test_idx: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    influence: CalibrationInfluence,
    exact_join: pd.DataFrame,
    cfg: PACERConfig,
    seed_offset: int = 0,
) -> Dict[str, float]:
    decisions, audit = execute_policy(
        policy, df, test_idx, p1, p2, influence, cfg, seed_offset
    )
    test_mask = np.zeros(len(df), dtype=bool)
    test_mask[test_idx] = True
    gold_mask = test_mask & (df["y1"].to_numpy() == 1) & (df["y2"].to_numpy() == 1)
    gold = topk_query(df, gold_mask, cfg.top_k, exact_join=exact_join)

    observed_mask = test_mask & decisions.keep1 & decisions.keep2
    observed = topk_query(df, observed_mask, cfg.top_k, exact_join=exact_join)
    metrics = query_metrics(observed, gold)
    metrics.update(
        {
            "policy": policy,
            "budget": float(cfg.budget),
            "oracle_calls": float(decisions.oracle_calls),
            "gold_outputs": float(len(gold)),
            "observed_outputs": float(len(observed)),
        }
    )

    # Conservative operator-level exact finite-population bounds, multiplied by
    # plug-in counterfactual deletion weights. This diagnostic is not an
    # end-to-end guarantee because the weights are estimated and the
    # false-positive displacement and interaction terms are omitted.
    n1_pop = int(audit["audit_n1"])
    n2_pop = int(audit["audit_n2"])
    a1 = int(audit["audit_s1"])
    a2 = int(audit["audit_s2"])
    # Each stage uses delta/2.  A union bound therefore gives simultaneous
    # coverage at least 1-delta across the two stages.
    u1 = hypergeometric_upper_bound(
        n1_pop, min(a1, n1_pop), int(audit["audit_x1"]), cfg.delta / 2.0
    ) if n1_pop and a1 else 0
    u2 = hypergeometric_upper_bound(
        n2_pop, min(a2, n2_pop), int(audit["audit_x2"]), cfg.delta / 2.0
    ) if n2_pop and a2 else 0
    # Remove observed audited failures because those rows are corrected.
    residual1 = max(0, u1 - int(audit["audit_x1"]))
    residual2 = max(0, u2 - int(audit["audit_x2"]))
    no_audit_information = (
        (n1_pop > 0 and a1 == 0) or (n2_pop > 0 and a2 == 0)
    )
    if policy in {"proxy", "marginal_gain"} or no_audit_information:
        # No verification or random audit was performed, so no finite-population
        # certificate exists. Missing is deliberately used instead of zero to
        # prevent an unmonitored proxy from being reported as zero risk.
        plug_in_bound = math.nan
        plug_in_max_weight = math.nan
    else:
        plug_in_bound = (
            residual1 * influence.pooled_weight1
            + residual2 * influence.pooled_weight2
        ) / max(1.0, float(len(gold)))
        plug_in_max_weight = (
            residual1 * influence.max_weight1
            + residual2 * influence.max_weight2
        ) / max(1.0, float(len(gold)))

    # Diagnostic decomposition of missing reference answers.  A missing item
    # is labelled "possibly displaced" when an observed false positive in its
    # group has at least its ranking key.  This is a descriptive statistic and
    # does not identify a unique causal source.
    missing = gold.difference(observed)
    observed_fp = observed.difference(gold)
    possible_displacement = 0
    for tweet_id in missing:
        row = df.loc[df["tweet_id"] == tweet_id]
        if row.empty:
            continue
        group = row.iloc[0]["airline"]
        missing_key = (
            int(row.iloc[0]["retweet_count"]),
            int(row.iloc[0]["id_num"]),
        )
        fp_rows = df[
            df["tweet_id"].isin(observed_fp) & (df["airline"] == group)
        ]
        if any(
            (int(r), int(i)) >= missing_key
            for r, i in zip(fp_rows["retweet_count"], fp_rows["id_num"])
        ):
            possible_displacement += 1
    metrics.update(
        {
            "risk_ucb_conditional": plug_in_bound,
            "risk_diagnostic_mean_weight": plug_in_bound,
            "risk_diagnostic_max_weight": plug_in_max_weight,
            "target_met_ucb": (
                math.nan
                if policy in {"proxy", "marginal_gain"} or no_audit_information
                else float(plug_in_bound <= cfg.target_fnr)
            ),
            "audit_n1": audit["audit_n1"],
            "audit_a1": audit["audit_a1"],
            "audit_s1": audit["audit_s1"],
            "audit_x1": audit["audit_x1"],
            "audit_ratio1": audit["audit_ratio1"],
            "audit_u1": float(u1),
            "audit_residual1": float(residual1),
            "audit_n2": audit["audit_n2"],
            "audit_a2": audit["audit_a2"],
            "audit_s2": audit["audit_s2"],
            "audit_x2": audit["audit_x2"],
            "audit_ratio2": audit["audit_ratio2"],
            "audit_u2": float(u2),
            "audit_residual2": float(residual2),
            "deletion_weight1_mean": influence.pooled_weight1,
            "deletion_weight1_max": influence.max_weight1,
            "deletion_weight2_mean": influence.pooled_weight2,
            "deletion_weight2_max": influence.max_weight2,
            "missing_answers": float(len(missing)),
            "possible_fp_displacement": float(possible_displacement),
        }
    )
    return metrics


def airline_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Build the exact dimension relation used by the relational join."""
    carriers = sorted(df["airline"].unique().tolist())
    low_cost = {"Southwest", "Virgin America"}
    return pd.DataFrame(
        {
            "airline": carriers,
            "carrier_class": [
                "low_cost" if airline in low_cost else "network" for airline in carriers
            ],
        }
    )


def run_repeated_experiment(cfg: PACERConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run repeated splits and return raw and aggregated result tables."""
    df = load_tweets(cfg.dataset)
    exact_join = airline_reference(df)
    raw_rows: List[Dict[str, float]] = []
    policies = [
        "proxy", "uniform", "risk", "marginal_gain",
        "pacer_no_boundary", "pacer", "oracle",
    ]
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = stratified_split(df, cfg.seed + 1009 * repeat)
        _, _, p1, p2 = fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = PipelineDecisions(
            keep1=p1 >= cfg.threshold, keep2=p2 >= cfg.threshold
        )
        cal_mask = np.zeros(len(df), dtype=bool)
        cal_mask[cal_idx] = True
        gold_cal_mask = (
            cal_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold_cal = topk_query(df, gold_cal_mask, cfg.top_k, exact_join=exact_join)
        influence = _influence_tables(
            df, cal_idx, p1, p2, proxy_decisions, gold_cal, cfg
        )
        for policy in policies:
            # Proxy is independent of the budget; still report it at zero calls.
            local_cfg = PACERConfig(**{**asdict(cfg), "budget": 0 if policy == "proxy" else cfg.budget})
            metrics = evaluate_policy(
                policy,
                df,
                test_idx,
                p1,
                p2,
                influence,
                exact_join,
                local_cfg,
                seed_offset=repeat,
            )
            metrics["repeat"] = float(repeat)
            metrics["dataset"] = cfg.dataset
            raw_rows.append(metrics)
    raw = pd.DataFrame(raw_rows)
    metrics_cols = [
        "oracle_calls",
        "fnr",
        "fpr",
        "f1",
        "jaccard",
        "risk_ucb_conditional",
        "target_met_ucb",
    ]
    agg_rows = []
    for policy in policies:
        subset = raw[raw["policy"] == policy]
        row: Dict[str, float | str] = {
            "policy": policy,
            "label": POLICY_LABELS[policy],
            "n_repeats": float(len(subset)),
        }
        for col in metrics_cols:
            values = subset[col].to_numpy(dtype=float)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            half = (
                student_t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))
                if len(values) > 1 else 0.0
            )
            row[f"{col}_mean"] = mean
            row[f"{col}_ci95"] = half
        agg_rows.append(row)
    return raw, pd.DataFrame(agg_rows)


def run_budget_sweep(
    cfg: PACERConfig, budgets: Sequence[int]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all budgets on shared splits to reduce noise and compute paired tests."""
    df = load_tweets(cfg.dataset)
    exact_join = airline_reference(df)
    raw_rows: List[Dict[str, float]] = []
    policies = [
        "proxy", "uniform", "risk", "marginal_gain",
        "pacer_no_boundary", "pacer", "oracle",
    ]
    budgets = sorted(set(int(x) for x in budgets))
    for repeat in range(cfg.repeats):
        train_idx, cal_idx, test_idx = stratified_split(df, cfg.seed + 1009 * repeat)
        _, _, p1, p2 = fit_proxies(df, train_idx, cal_idx, cfg)
        proxy_decisions = PipelineDecisions(
            keep1=p1 >= cfg.threshold, keep2=p2 >= cfg.threshold
        )
        cal_mask = np.zeros(len(df), dtype=bool)
        cal_mask[cal_idx] = True
        gold_cal_mask = (
            cal_mask
            & (df["y1"].to_numpy() == 1)
            & (df["y2"].to_numpy() == 1)
        )
        gold_cal = topk_query(df, gold_cal_mask, cfg.top_k, exact_join=exact_join)
        influence = _influence_tables(
            df, cal_idx, p1, p2, proxy_decisions, gold_cal, cfg
        )
        for current_budget in budgets:
            for policy in policies:
                if policy == "proxy":
                    budget_for_policy = 0
                elif policy == "oracle":
                    budget_for_policy = current_budget
                else:
                    budget_for_policy = current_budget
                local_cfg = PACERConfig(
                    **{**asdict(cfg), "budget": budget_for_policy}
                )
                metrics = evaluate_policy(
                    policy,
                    df,
                    test_idx,
                    p1,
                    p2,
                    influence,
                    exact_join,
                    local_cfg,
                    seed_offset=repeat,
                )
                metrics["repeat"] = float(repeat)
                metrics["budget_axis"] = float(current_budget)
                raw_rows.append(metrics)
    raw = pd.DataFrame(raw_rows)
    metrics_cols = [
        "oracle_calls",
        "fnr",
        "fpr",
        "f1",
        "jaccard",
        "risk_ucb_conditional",
        "target_met_ucb",
    ]
    aggregated_rows = []
    for (current_budget, policy), subset in raw.groupby(["budget_axis", "policy"]):
        row: Dict[str, float | str] = {
            "budget": float(current_budget),
            "policy": policy,
            "label": POLICY_LABELS[policy],
            "n_repeats": float(len(subset)),
        }
        for col in metrics_cols:
            values = subset[col].to_numpy(dtype=float)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            half = (
                student_t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))
                if len(values) > 1 else 0.0
            )
            row[f"{col}_mean"] = mean
            row[f"{col}_ci95"] = half
        aggregated_rows.append(row)
    aggregated = pd.DataFrame(aggregated_rows).sort_values(["budget", "policy"])

    comparisons = []
    for current_budget in sorted(raw["budget_axis"].unique()):
        for metric in ["fnr", "f1", "risk_ucb_conditional"]:
            for baseline in ["uniform", "risk"]:
                left = raw[
                    (raw["budget_axis"] == current_budget)
                    & (raw["policy"] == "pacer")
                ].sort_values("repeat")[metric].to_numpy()
                right = raw[
                    (raw["budget_axis"] == current_budget)
                    & (raw["policy"] == baseline)
                ].sort_values("repeat")[metric].to_numpy()
                diff = left - right
                n = len(diff)
                mean_diff = float(np.mean(diff))
                half = (
                    float(
                        student_t.ppf(0.975, n - 1)
                        * np.std(diff, ddof=1)
                        / math.sqrt(n)
                    )
                    if n > 1
                    else 0.0
                )
                if n > 1 and np.any(np.abs(diff) > 1e-12):
                    p_t = float(ttest_rel(left, right).pvalue)
                    try:
                        p_w = float(wilcoxon(diff).pvalue)
                    except ValueError:
                        p_w = 1.0
                else:
                    p_t, p_w = 1.0, 1.0
                comparisons.append(
                    {
                        "budget": float(current_budget),
                        "metric": metric,
                        "comparison": f"pacer_minus_{baseline}",
                        "mean_diff": mean_diff,
                        "ci95_half": half,
                        "paired_t_p": p_t,
                        "wilcoxon_p": p_w,
                        "n_pairs": float(n),
                    }
                )
    return raw, aggregated, pd.DataFrame(comparisons)


def plot_budget_sweep(
    aggregated: pd.DataFrame, output_path: str | Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    style = {
        "proxy": ("#777777", ":", "Proxy"),
        "uniform": ("#7fb3a0", "--", "Uniform"),
            "risk": ("#d69c2f", "-.", "Uncertainty first"),
            "marginal_gain": ("#9f1239", ":", "Marginal gain"),
            "pacer_no_boundary": ("#4b8b3b", (0, (3, 1, 1, 1)), "PACER no boundary"),
        "pacer": ("#1f6b4a", "-", "PACER"),
        "oracle": ("#111111", ":", "Oracle"),
    }
    for policy, (color, line, label) in style.items():
        data = aggregated[aggregated["policy"] == policy].sort_values("budget")
        if data.empty:
            continue
        axes[0].plot(
            data["budget"],
            data["fnr_mean"],
            marker="o",
            color=color,
            linestyle=line,
            label=label,
        )
        axes[0].fill_between(
            data["budget"],
            data["fnr_mean"] - data["fnr_ci95"],
            data["fnr_mean"] + data["fnr_ci95"],
            color=color,
            alpha=0.08,
        )
        axes[1].plot(
            data["budget"],
            data["f1_mean"],
            marker="o",
            color=color,
            linestyle=line,
            label=label,
        )
        axes[1].fill_between(
            data["budget"],
            data["f1_mean"] - data["f1_ci95"],
            data["f1_mean"] + data["f1_ci95"],
            color=color,
            alpha=0.08,
        )
    axes[0].set_ylabel("End-to-end FNR")
    axes[0].set_title("Error")
    axes[1].set_ylabel("End-to-end F1")
    axes[1].set_title("Quality")
    for ax in axes:
        ax.set_xlabel("Oracle/reference calls")
        ax.grid(alpha=0.25)
    fig.suptitle("Budget sweep on shared repeated splits")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=7,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_budget_sweep(
    cfg: PACERConfig, budgets: Sequence[int]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, aggregated, comparisons = run_budget_sweep(cfg, budgets)
    raw.to_csv(out_dir / "budget_sweep_raw.csv", index=False, encoding="utf-8-sig")
    aggregated.to_csv(
        out_dir / "budget_sweep_aggregated.csv", index=False, encoding="utf-8-sig"
    )
    comparisons.to_csv(
        out_dir / "budget_sweep_comparisons.csv", index=False, encoding="utf-8-sig"
    )
    plot_budget_sweep(aggregated, out_dir / "budget_sweep.png")
    focus = aggregated[
        (aggregated["budget"] == max(budgets))
        & aggregated["policy"].isin(["proxy", "uniform", "risk", "pacer", "oracle"])
    ]
    print_summary(focus.rename(columns={"budget": "budget_axis"}))
    print("\nPaired comparisons at selected budgets:")
    selected = comparisons[
        comparisons["budget"].isin([min(budgets), max(budgets)])
        & comparisons["metric"].isin(["fnr", "f1"])
    ]
    print(selected.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return raw, aggregated, comparisons


def plot_results(
    aggregated: pd.DataFrame, output_path: str | Path, title_suffix: str = ""
) -> None:
    ordered = aggregated.set_index("policy").loc[
        ["proxy", "uniform", "risk", "pacer", "oracle"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    colors = ["#7f7f7f", "#8fb9a8", "#d9a441", "#2f6b4f", "#222222"]
    labels = ["Proxy", "Uniform", "Risk-first", "PACER", "Oracle"]
    x = np.arange(len(labels))
    axes[0].bar(x, ordered["fnr_mean"], color=colors, width=0.68)
    axes[0].errorbar(x, ordered["fnr_mean"], yerr=ordered["fnr_ci95"], fmt="none", ecolor="black", capsize=3)
    axes[0].set_xticks(x, labels, rotation=20)
    axes[0].set_ylabel("End-to-end false-negative rate")
    axes[0].set_title("Risk")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, ordered["f1_mean"], color=colors, width=0.68)
    axes[1].errorbar(x, ordered["f1_mean"], yerr=ordered["f1_ci95"], fmt="none", ecolor="black", capsize=3)
    axes[1].set_xticks(x, labels, rotation=20)
    axes[1].set_ylabel("End-to-end F1")
    axes[1].set_title("Answer quality")
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle(f"PACER repeated-split evaluation {title_suffix}".strip())
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_experiment(cfg: PACERConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, aggregated = run_repeated_experiment(cfg)
    raw.to_csv(out_dir / "raw_results.csv", index=False, encoding="utf-8-sig")
    aggregated.to_csv(out_dir / "aggregated_results.csv", index=False, encoding="utf-8-sig")
    plot_results(aggregated, out_dir / "pacer_metrics.png")
    summary = {
        "config": {**asdict(cfg), "band_edges": list(cfg.band_edges)},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "results": aggregated.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return raw, aggregated


def print_summary(aggregated: pd.DataFrame) -> None:
    cols = ["label", "oracle_calls_mean", "fnr_mean", "f1_mean", "risk_ucb_conditional_mean"]
    printable = aggregated[cols].copy()
    printable.columns = ["Policy", "Calls", "FNR", "F1", "Conditional risk UCB"]
    print(printable.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Tweets.csv")
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--target-fnr", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--audit-fraction", type=float, default=0.20)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument(
        "--budgets",
        default="",
        help="Comma-separated budgets for a shared-split sweep, e.g. 300,600,900,1200",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PACERConfig(
        dataset=args.dataset,
        budget=args.budget,
        target_fnr=args.target_fnr,
        delta=args.delta,
        audit_fraction=args.audit_fraction,
        threshold=args.threshold,
        top_k=args.top_k,
        seed=args.seed,
        repeats=args.repeats,
        out_dir=args.out_dir,
    )
    started = time.perf_counter()
    if args.budgets:
        budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
        save_budget_sweep(cfg, budgets)
    else:
        _, aggregated = save_experiment(cfg)
        print_summary(aggregated)
    print(f"Elapsed: {time.perf_counter() - started:.2f}s")
    print(f"Outputs: {Path(cfg.out_dir).resolve()}")


if __name__ == "__main__":
    main()
