"""Calibration metrics, isotonic regression (PAVA), and split conformal prediction.

Purpose:
    Provides dependency-free probability calibration and distribution-free
    uncertainty quantification primitives for LLM-as-a-Judge faithfulness scores.
Inputs:
    Continuous judge confidence/faithfulness scores in [0.0, 1.0] and binary
    ground-truth labels in {0, 1}.
Outputs:
    Brier score, Expected Calibration Error (ECE), monotonically calibrated
    probabilities via Pool Adjacent Violators Algorithm (PAVA), and split
    conformal prediction sets with finite-sample coverage guarantees.
Architecture fit:
    Core statistical/calibration utility under `kalibrag.core`, complementing
    `kalibrag.core.stats` without introducing external scientific dependencies.
"""

from __future__ import annotations

import math
from numbers import Integral
from statistics import NormalDist
from typing import Any, Sequence


def _validate_binary_inputs(
    y_true: Sequence[int],
    y_prob: Sequence[float],
) -> tuple[list[int], list[float]]:
    """Validate paired binary label and probability sequences."""
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} items, y_prob has {len(y_prob)}."
        )
    if not y_true:
        raise ValueError("Input sequences must be non-empty.")

    labels: list[int] = []
    probs: list[float] = []
    for y, p in zip(y_true, y_prob):
        if isinstance(y, bool) or isinstance(y, Integral):
            y_int = int(y)
        else:
            raise ValueError(
                f"Expected binary integer label in {{0, 1}}, got {y!r} "
                "(expected binary labels in {0, 1} and scores in [0.0, 1.0])."
            )
        if y_int not in (0, 1):
            raise ValueError(f"Expected binary label in {{0, 1}}, got {y!r}.")
        p_float = float(p)
        if math.isnan(p_float) or p_float < 0.0 or p_float > 1.0:
            raise ValueError(f"Probability/score must be in [0.0, 1.0], got {p!r}.")
        labels.append(y_int)
        probs.append(p_float)
    return labels, probs


def _finite_sample_quantile(values: Sequence[float], q: float) -> float:
    """Compute conservative finite-sample conformal quantile (ceil((n+1)*q)).

    When ``ceil((n + 1) * q) > n`` (sample size too small for the requested
    coverage level ``q = 1 - alpha``), returns ``1.0`` so split conformal sets
    preserve finite-sample coverage by abstaining with ``{0, 1}``.
    """
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence.")
    sorted_vals = sorted(float(v) for v in values)
    rank = math.ceil((n + 1) * q)
    if rank > n:
        return 1.0
    idx = max(rank - 1, 0)
    return sorted_vals[idx]


def compute_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Compute the mean squared probability error (Brier score) for binary labels.

    Lower values indicate better calibration and discrimination (0.0 is perfect).
    """
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    total = sum((p - y) ** 2 for y, p in zip(labels, probs))
    return round(total / len(labels), 6)


def compute_ece(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform bins in [0, 1].

    Args:
        y_true: Binary labels in {0, 1}.
        y_prob: Predicted positive-class probabilities in [0.0, 1.0].
        n_bins: Number of equal-width bins across [0.0, 1.0] (must be >= 1).

    Returns:
        Weighted average |accuracy - confidence| across non-empty bins.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    labels, probs = _validate_binary_inputs(y_true, y_prob)

    n = len(labels)
    bin_counts = [0] * n_bins
    bin_prob_sums = [0.0] * n_bins
    bin_label_sums = [0] * n_bins

    for y, p in zip(labels, probs):
        # Clamp p == 1.0 into the final bin [ (n_bins-1)/n_bins, 1.0 ].
        bin_idx = min(int(p * n_bins), n_bins - 1)
        bin_counts[bin_idx] += 1
        bin_prob_sums[bin_idx] += p
        bin_label_sums[bin_idx] += y

    ece = 0.0
    for count, prob_sum, label_sum in zip(bin_counts, bin_prob_sums, bin_label_sums):
        if count == 0:
            continue
        avg_conf = prob_sum / count
        avg_acc = label_sum / count
        ece += (count / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


class IsotonicCalibrator:
    """Non-parametric monotonic score calibrator using Pool Adjacent Violators (PAVA).

    Maps uncalibrated scalar scores in [0.0, 1.0] to monotonically non-decreasing
    calibrated probabilities using exact 1D PAVA with weighted block pooling and
    piecewise-linear interpolation between block midpoints at inference time.
    """

    def __init__(self, out_of_bounds: str = "clip") -> None:
        if out_of_bounds not in ("clip",):
            raise ValueError(f"Unsupported out_of_bounds mode: {out_of_bounds!r}.")
        self.out_of_bounds = out_of_bounds
        self._anchors_x: list[float] = []
        self._anchors_y: list[float] = []
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Whether `fit()` has been called successfully."""
        return self._is_fitted

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "IsotonicCalibrator":
        """Fit monotonic isotonic mapping from raw `scores` to binary `labels`."""
        y_list, x_list = _validate_binary_inputs(labels, scores)

        # Group identical x values before PAVA so ties receive pooled weights cleanly.
        grouped: dict[float, list[int]] = {}
        for x, y in zip(x_list, y_list):
            if x not in grouped:
                grouped[x] = [0, 0]
            grouped[x][0] += y
            grouped[x][1] += 1

        # Each PAVA block tracks [sum_y, total_weight, min_x, max_x].
        blocks: list[list[float]] = []
        for x in sorted(grouped.keys()):
            sum_y, weight = grouped[x]
            blocks.append([float(sum_y), float(weight), x, x])
            while len(blocks) >= 2:
                prev_mean = blocks[-2][0] / blocks[-2][1]
                curr_mean = blocks[-1][0] / blocks[-1][1]
                if prev_mean <= curr_mean:
                    break
                last = blocks.pop()
                blocks[-1][0] += last[0]
                blocks[-1][1] += last[1]
                blocks[-1][3] = last[3]

        anchors_x: list[float] = []
        anchors_y: list[float] = []
        for sum_y, weight, min_x, max_x in blocks:
            val = min(max(sum_y / weight, 0.0), 1.0)
            if min_x == max_x:
                anchors_x.append(min_x)
                anchors_y.append(val)
            else:
                anchors_x.append(min_x)
                anchors_y.append(val)
                anchors_x.append(max_x)
                anchors_y.append(val)

        self._anchors_x = anchors_x
        self._anchors_y = anchors_y
        self._is_fitted = True
        return self

    def predict(self, score: float) -> float:
        """Transform a single score into a calibrated probability in [0.0, 1.0]."""
        if not self._is_fitted:
            raise RuntimeError("IsotonicCalibrator must be fitted before calling predict().")
        x = float(score)
        if math.isnan(x):
            raise ValueError("Input score cannot be NaN.")

        xs = self._anchors_x
        ys = self._anchors_y
        if x <= xs[0]:
            return round(ys[0], 6)
        if x >= xs[-1]:
            return round(ys[-1], 6)

        # Binary search for interval [xs[lo], xs[lo + 1]] containing x.
        lo = 0
        hi = len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid

        x0, x1 = xs[lo], xs[hi]
        y0, y1 = ys[lo], ys[hi]
        if x1 == x0:
            return round(y1, 6)
        t = (x - x0) / (x1 - x0)
        return round(y0 + t * (y1 - y0), 6)

    def predict_batch(self, scores: Sequence[float]) -> list[float]:
        """Calibrate a sequence of scores."""
        return [self.predict(s) for s in scores]


class ConformalCalibrator:
    """Split conformal prediction calibrator for binary classification decisions.

    Constructs prediction sets C(x) subset of {0, 1} guaranteeing:
        P(Y in C(X)) >= 1 - alpha
    under exchangeability, supporting both Mondrian (class-conditional) quantiles
    and marginal split conformal quantiles.
    """

    def __init__(self, alpha: float = 0.1, class_conditional: bool = True) -> None:
        if alpha <= 0.0 or alpha >= 1.0:
            raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.class_conditional = bool(class_conditional)
        self._q_pos: float | None = None
        self._q_neg: float | None = None
        self._q_marginal: float | None = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Whether `fit()` has been called successfully."""
        return self._is_fitted

    @property
    def quantiles(self) -> dict[str, float | None]:
        """Fitted nonconformity quantile cutoffs."""
        return {
            "marginal": self._q_marginal,
            "positive": self._q_pos,
            "negative": self._q_neg,
        }

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "ConformalCalibrator":
        """Fit split conformal nonconformity quantiles on a held-out calibration split."""
        y_list, p_list = _validate_binary_inputs(labels, scores)
        q_level = 1.0 - self.alpha

        marginal_residuals = [1.0 - p if y == 1 else p for y, p in zip(y_list, p_list)]
        self._q_marginal = _finite_sample_quantile(marginal_residuals, q_level)

        if self.class_conditional:
            pos_residuals = [1.0 - p for y, p in zip(y_list, p_list) if y == 1]
            neg_residuals = [p for y, p in zip(y_list, p_list) if y == 0]
            # Absent calibration class has zero observations, so use conservative quantile 1.0
            # (always include that class) to preserve finite-sample class-conditional coverage.
            self._q_pos = (
                _finite_sample_quantile(pos_residuals, q_level)
                if pos_residuals
                else 1.0
            )
            self._q_neg = (
                _finite_sample_quantile(neg_residuals, q_level)
                if neg_residuals
                else 1.0
            )
        else:
            self._q_pos = self._q_marginal
            self._q_neg = self._q_marginal

        self._is_fitted = True
        return self

    def predict_set(self, score: float) -> set[int]:
        """Return conformal prediction set subset of {0, 1} for a positive-class score."""
        if not self._is_fitted or self._q_pos is None or self._q_neg is None:
            raise RuntimeError("ConformalCalibrator must be fitted before predict_set().")
        p = float(score)
        if math.isnan(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Score must be in [0.0, 1.0], got {score!r}.")

        pred_set: set[int] = set()
        # Include class 1 iff its nonconformity (1 - p) <= q_pos.
        if (1.0 - p) <= self._q_pos + 1e-12:
            pred_set.add(1)
        # Include class 0 iff its nonconformity p <= q_neg.
        if p <= self._q_neg + 1e-12:
            pred_set.add(0)
        return pred_set

    def predict_with_uncertainty(self, score: float) -> dict[str, Any]:
        """Return prediction set, certainty indicator, and forced point label."""
        pred_set = self.predict_set(score)
        is_certain = len(pred_set) == 1
        if is_certain:
            predicted_label: int | None = next(iter(pred_set))
        elif len(pred_set) == 2:
            predicted_label = 1 if float(score) >= 0.5 else 0
        else:
            predicted_label = None
        return {
            "prediction_set": sorted(pred_set),
            "is_certain": is_certain,
            "is_ambiguous": len(pred_set) == 2,
            "is_empty": len(pred_set) == 0,
            "predicted_label": predicted_label,
        }

    def evaluate_coverage(
        self,
        scores: Sequence[float],
        labels: Sequence[int],
    ) -> dict[str, float]:
        """Evaluate empirical coverage, singleton rate, and ambiguous rate on test data."""
        y_list, p_list = _validate_binary_inputs(labels, scores)
        n = len(y_list)
        covered = 0
        singletons = 0
        ambiguous = 0
        empty = 0

        for y, p in zip(y_list, p_list):
            pred_set = self.predict_set(p)
            if y in pred_set:
                covered += 1
            if len(pred_set) == 1:
                singletons += 1
            elif len(pred_set) == 2:
                ambiguous += 1
            else:
                empty += 1

        return {
            "target_coverage": round(1.0 - self.alpha, 4),
            "empirical_coverage": round(covered / n, 4),
            "singleton_rate": round(singletons / n, 4),
            "ambiguous_rate": round(ambiguous / n, 4),
            "empty_rate": round(empty / n, 4),
        }


def ppi_confidence_interval(
    y_cal_true: Sequence[int],
    y_cal_pred: Sequence[float],
    y_unlabeled_pred: Sequence[float],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute ARES-style Prediction-Powered Inference (PPI) mean CI.

    Implements the Angelopoulos et al. (2023) / Saad-Falcon et al. (ARES, NAACL 2024)
    PPI estimator combining a small human-labeled calibration slice ``(y_cal_true, y_cal_pred)``
    with a larger unlabeled judge-scored pool ``y_unlabeled_pred``:
        theta_PPI = mean(y_unlabeled_pred) - mean(y_cal_pred - y_cal_true)
    with asymptotic confidence interval using Student/normal quantile ``z_{1 - alpha/2}``.
    """
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must lie strictly inside (0, 1), got {alpha}.")

    cal_true, cal_pred = _validate_binary_inputs(y_cal_true, y_cal_pred)
    if not y_unlabeled_pred:
        raise ValueError("y_unlabeled_pred must be non-empty.")

    unlabeled_pred: list[float] = []
    for p in y_unlabeled_pred:
        pf = float(p)
        if math.isnan(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"Unlabeled prediction must be in [0.0, 1.0], got {p!r}.")
        unlabeled_pred.append(pf)

    n_cal = len(cal_true)
    if n_cal < 2:
        raise ValueError(f"ppi_confidence_interval requires at least 2 calibration examples; got {n_cal}.")
    n_unlabeled = len(unlabeled_pred)

    unlabeled_mean = sum(unlabeled_pred) / n_unlabeled
    residuals = [p - y for y, p in zip(cal_true, cal_pred)]
    rectifier_bias = sum(residuals) / n_cal

    raw_ppi = unlabeled_mean - rectifier_bias
    ppi_estimate = min(max(raw_ppi, 0.0), 1.0)

    # Sample variances of f(X_unlabeled) and rectifier residuals (f(X_cal) - Y_cal)
    var_f = sum((p - unlabeled_mean) ** 2 for p in unlabeled_pred) / max(n_unlabeled - 1, 1)
    var_rect = sum((r - rectifier_bias) ** 2 for r in residuals) / (n_cal - 1)
    se_ppi = math.sqrt((var_f / n_unlabeled) + (var_rect / n_cal))

    z_val = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    ci_half_width = z_val * se_ppi
    # Center CI on unclipped raw_ppi before clamping endpoints to [0, 1].
    ci_low = max(0.0, raw_ppi - ci_half_width)
    ci_high = min(1.0, raw_ppi + ci_half_width)

    classical_mean = sum(cal_true) / n_cal
    var_classical = sum((y - classical_mean) ** 2 for y in cal_true) / (n_cal - 1)
    classical_half_width = z_val * math.sqrt(var_classical / n_cal)

    return {
        "ppi_estimate": round(ppi_estimate, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "ci_half_width": round(ci_half_width, 6),
        "rectifier_bias": round(rectifier_bias, 6),
        "unlabeled_mean": round(unlabeled_mean, 6),
        "classical_estimate": round(classical_mean, 6),
        "classical_ci_half_width": round(classical_half_width, 6),
        "n_cal": float(n_cal),
        "n_unlabeled": float(n_unlabeled),
    }
