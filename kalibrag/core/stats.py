"""Lightweight statistical helpers for evaluation aggregate summaries and comparisons.

Purpose:
    Computes linear-interpolation percentiles, failure rates, Mann-Whitney ROC-AUC,
    Wilson confidence intervals, McNemar exact tests, Cohen's kappa, Pearson/Spearman
    correlations, and paired bootstrap tests without third-party math dependencies.
Inputs / Outputs:
    Accepts numeric score sequences and binary label sequences; returns scalar stats or dicts.
Architecture Fit:
    Zero-dependency statistical utility consumed by reporters, ``kalibrag.compare()``, and callers.
"""

from __future__ import annotations

import math
from numbers import Integral
import random
from statistics import NormalDist
from typing import Any, Optional, Sequence


def _validate_finite_sequence(values: Sequence[float], name: str = "values") -> list[float]:
    """Validate that a sequence contains finite real numbers."""
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Expected numeric value in {name}, got {v!r}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Expected finite number in {name}, got {v!r}.")
        out.append(fv)
    return out


def _validate_binary_labels(y_true: Sequence[int], name: str = "y_true") -> list[int]:
    """Validate binary labels strictly in {0, 1}."""
    labels: list[int] = []
    for y in y_true:
        if isinstance(y, bool) or not isinstance(y, Integral):
            raise ValueError(f"Expected binary integer label in {{0, 1}} for {name}, got {y!r}.")
        yi = int(y)
        if yi not in (0, 1):
            raise ValueError(f"Expected binary label in {{0, 1}} for {name}, got {y!r}.")
        labels.append(yi)
    return labels


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Assign 1-based average mid-ranks for Spearman/Mann-Whitney tie handling."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile — same convention as numpy's default
    'linear' method, implemented without a numpy dependency. p is 0-100
    (e.g. 95 for p95).
    """
    if not values:
        raise ValueError("cannot compute a percentile of an empty list")
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(float(p)) or not 0.0 <= float(p) <= 100.0:
        raise ValueError(f"percentile p must be a finite number in [0, 100]; got {p!r}")
    clean = _validate_finite_sequence(values, "values")
    sorted_values = sorted(clean)
    if len(sorted_values) == 1:
        return sorted_values[0]

    rank = (float(p) / 100.0) * (len(sorted_values) - 1)
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = rank - lower_index
    return sorted_values[lower_index] + fraction * (sorted_values[upper_index] - sorted_values[lower_index])


def failure_rate(values: list[float], failure_below: float) -> float:
    """Fraction of values strictly below `failure_below`. A value exactly
    equal to the bar counts as passing, not failing — consistent with
    typical 'score >= bar' pass semantics."""
    if not values:
        raise ValueError("cannot compute a failure rate of an empty list")
    clean = _validate_finite_sequence(values, "values")
    failures = sum(1 for v in clean if v < failure_below)
    return failures / len(clean)


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> Optional[float]:
    """Compute exact Mann-Whitney U ROC-AUC with mid-rank tie handling.

    Returns ``None`` when ``y_true`` contains only a single class so callers can
    omit undefined discrimination scores cleanly.
    """
    if len(y_true) != len(y_score):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} items, y_score has {len(y_score)}."
        )
    if not y_true:
        raise ValueError("y_true and y_score must be non-empty.")

    labels = _validate_binary_labels(y_true, "y_true")
    scores = _validate_finite_sequence(y_score, "y_score")

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    ranks = _average_ranks(scores)
    sum_pos_ranks = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return max(0.0, min(1.0, round(auc, 6)))


def wilson_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute the Wilson score confidence interval ``(low, high)`` in ``[0.0, 1.0]``."""
    if isinstance(total, bool) or not isinstance(total, Integral) or total < 0:
        raise ValueError(f"total must be a non-negative integer, got {total!r}.")
    if isinstance(successes, bool) or not isinstance(successes, Integral) or successes < 0 or successes > total:
        raise ValueError(f"successes must satisfy 0 <= successes <= total ({total}), got {successes!r}.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly inside (0, 1), got {confidence!r}.")
    if total == 0:
        return (0.0, 0.0)

    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    z2 = z * z
    n = float(total)
    p_hat = float(successes) / n
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, round(center - half, 6)), min(1.0, round(center + half, 6)))


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar test between paired correctness vectors."""
    if len(correct_a) != len(correct_b):
        raise ValueError(
            f"Length mismatch: correct_a has {len(correct_a)} items, correct_b has {len(correct_b)}."
        )
    if not correct_a:
        raise ValueError("correct_a and correct_b must be non-empty.")

    b = sum(1 for a, b_val in zip(correct_a, correct_b) if bool(a) and not bool(b_val))
    c = sum(1 for a, b_val in zip(correct_a, correct_b) if not bool(a) and bool(b_val))
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "discordant": 0, "p_value": 1.0}

    k_max = min(b, c)
    if n <= 1000:
        half_n = 0.5**n
        tail_prob = sum(math.comb(n, k) * half_n for k in range(k_max + 1))
    else:
        log_half_n = n * math.log(0.5)
        log_n_fact = math.lgamma(n + 1)
        tail_prob = sum(
            math.exp(log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n)
            for k in range(k_max + 1)
        )
    p_value = min(1.0, 2.0 * tail_prob)
    return {"b": b, "c": c, "discordant": n, "p_value": round(p_value, 6)}


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> dict[str, float]:
    """Compute raw agreement and Cohen's kappa for paired binary classifications."""
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"Length mismatch: labels_a has {len(labels_a)} items, labels_b has {len(labels_b)}."
        )
    if not labels_a:
        raise ValueError("labels_a and labels_b must be non-empty.")

    vec_a = _validate_binary_labels(labels_a, "labels_a")
    vec_b = _validate_binary_labels(labels_b, "labels_b")
    n = len(vec_a)
    po = sum(1 for a, b in zip(vec_a, vec_b) if a == b) / n
    p1_a = sum(vec_a) / n
    p1_b = sum(vec_b) / n
    pe = p1_a * p1_b + (1.0 - p1_a) * (1.0 - p1_b)

    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {"agreement": round(po, 6), "kappa": round(kappa, 6)}


def pearson_r(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Compute Pearson product-moment correlation coefficient ``r`` in ``[-1.0, 1.0]``."""
    if len(x) != len(y):
        raise ValueError(f"Length mismatch: x has {len(x)} items, y has {len(y)}.")
    xs = _validate_finite_sequence(x, "x")
    ys = _validate_finite_sequence(y, "y")
    n = len(xs)
    if n < 2:
        return None
    if min(xs) == max(xs) or min(ys) == max(ys):
        return None

    # Center and scale by max absolute deviation to avoid IEEE-754 overflow on large floats.
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [xi - mean_x for xi in xs]
    dy = [yi - mean_y for yi in ys]
    scale_x = max(abs(d) for d in dx)
    scale_y = max(abs(d) for d in dy)
    if math.isclose(scale_x, 0.0) or math.isclose(scale_y, 0.0):
        return None
    nx = [d / scale_x for d in dx]
    ny = [d / scale_y for d in dy]
    num = sum(a * b for a, b in zip(nx, ny))
    denom = math.sqrt(sum(a * a for a in nx)) * math.sqrt(sum(b * b for b in ny))
    if math.isclose(denom, 0.0) or not math.isfinite(denom):
        return None
    return max(-1.0, min(1.0, round(num / denom, 6)))


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Compute Spearman rank correlation coefficient ``rho`` in ``[-1.0, 1.0]``."""
    if len(x) != len(y):
        raise ValueError(f"Length mismatch: x has {len(x)} items, y has {len(y)}.")
    xs = _validate_finite_sequence(x, "x")
    ys = _validate_finite_sequence(y, "y")
    if len(xs) < 2:
        return None
    return pearson_r(_average_ranks(xs), _average_ranks(ys))


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    y_true: Optional[Sequence[int]] = None,
    metric: str = "mean",
    n_boot: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, Optional[float]]:
    """Run paired bootstrap resampling between ``scores_a`` and ``scores_b``.

    Supports ``metric="mean"`` (mean score delta) and ``metric="roc_auc"``
    (requires binary ``y_true``). Note: ``delta`` is ``observed_a - observed_b``
    (opposite sign of ``kalibrag diff run_a run_b``, which prints ``B - A``).
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Length mismatch: scores_a has {len(scores_a)} items, scores_b has {len(scores_b)}."
        )
    if not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty.")
    if metric not in ("mean", "roc_auc"):
        raise ValueError(f"Unsupported bootstrap metric={metric!r}; expected 'mean' or 'roc_auc'.")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly inside (0, 1), got {confidence!r}.")

    vals_a = _validate_finite_sequence(scores_a, "scores_a")
    vals_b = _validate_finite_sequence(scores_b, "scores_b")
    labels: Optional[list[int]] = None
    if metric == "roc_auc":
        if y_true is None:
            raise ValueError("y_true is required when metric='roc_auc'.")
        if len(y_true) != len(vals_a):
            raise ValueError(
                f"Length mismatch: y_true has {len(y_true)} items, scores have {len(vals_a)}."
            )
        labels = _validate_binary_labels(y_true, "y_true")
        obs_a = roc_auc_score(labels, vals_a)
        obs_b = roc_auc_score(labels, vals_b)
    else:
        obs_a = round(sum(vals_a) / len(vals_a), 6)
        obs_b = round(sum(vals_b) / len(vals_b), 6)

    if obs_a is None or obs_b is None:
        return {
            "observed_a": obs_a,
            "observed_b": obs_b,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
        }

    rng = random.Random(seed)
    n = len(vals_a)
    deltas: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        if metric == "roc_auc" and labels is not None:
            auc_a = roc_auc_score([labels[i] for i in idxs], [vals_a[i] for i in idxs])
            auc_b = roc_auc_score([labels[i] for i in idxs], [vals_b[i] for i in idxs])
            if auc_a is None or auc_b is None:
                continue
            deltas.append(auc_a - auc_b)
        else:
            mean_a = sum(vals_a[i] for i in idxs) / n
            mean_b = sum(vals_b[i] for i in idxs) / n
            deltas.append(mean_a - mean_b)

    if not deltas:
        return {
            "observed_a": obs_a,
            "observed_b": obs_b,
            "delta": round(obs_a - obs_b, 6),
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
        }

    alpha_pct = (1.0 - confidence) * 50.0
    ci_low = percentile(deltas, alpha_pct)
    ci_high = percentile(deltas, 100.0 - alpha_pct)
    p_left = sum(1 for d in deltas if d <= 0.0) / len(deltas)
    p_right = sum(1 for d in deltas if d >= 0.0) / len(deltas)
    p_value = min(1.0, 2.0 * min(p_left, p_right))

    return {
        "observed_a": obs_a,
        "observed_b": obs_b,
        "delta": round(obs_a - obs_b, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "p_value": round(p_value, 6),
    }


def classify_baseline_error(error_msg: Optional[str]) -> str:
    """Categorize a baseline failure message into a structured taxonomy bucket."""
    if not error_msg:
        return "other_error"
    low = str(error_msg).lower()
    if "reasoning block truncated" in low or "</think>" in low or "reasoning tokens" in low:
        return "thinking_truncation"
    if "rate limit" in low or "429" in low or "too many requests" in low or "ratelimit" in low:
        return "rate_limit"
    if (
        "json" in low
        or "unterminated string" in low
        or "expecting value" in low
        or "truncated payload" in low
        or "truncated deepeval" in low
    ):
        return "json_truncation"
    if "empty" in low or "no choices" in low or "returned none" in low:
        return "empty_output"
    return "other_error"
