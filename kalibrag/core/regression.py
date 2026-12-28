"""Polarity-aware regression detector between baseline and candidate evaluation runs.

Purpose:
    Detects metric degradations across runs while respecting higher-is-worse error, cost, and latency metrics.
Inputs / Outputs:
    Compares baseline and candidate summary/item score dicts; returns regression findings sorted by severity.
Architecture Fit:
    Pure comparison utility consumed by ``kalibrag diff`` and ``kalibrag compare``.
"""

from __future__ import annotations

import math
from typing import Any

# Metrics where an INCREASE is the regression, not a decrease.
# Kept separate from report.py so regression detection has no reporting dependency.
_HIGHER_IS_WORSE_RELATIVE = {"latency_ms", "cost"}
_HIGHER_IS_WORSE_UNIT = {"hallucination_rate", "contradiction_rate", "ungrounded_rate", "example_error"}
_HIGHER_IS_WORSE_METRICS = _HIGHER_IS_WORSE_RELATIVE | _HIGHER_IS_WORSE_UNIT
_NEUTRAL_METRICS = {"abstained"}


def _bare_metric(metric: str) -> str:
    """Strip optional multi-track prefix (e.g. 'rag.hallucination_rate' -> 'hallucination_rate')."""
    return metric.rsplit(".", 1)[-1]


def _validate_non_negative_band(name: str, value: float) -> float:
    """Validate that a noise-band parameter is a finite, non-boolean number >= 0."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return num


def _row_key(row: dict[str, Any]) -> Any:
    raw_id = row.get("id")
    if raw_id is not None and raw_id != "":
        return raw_id
    return row["input"]


def _index_rows(rows: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
    indexed: dict[Any, dict[str, Any]] = {}
    for row in rows:
        key = _row_key(row)
        if key in indexed:
            raise ValueError("Duplicate comparison key. Supply unique example IDs in each run.")
        indexed[key] = row
    return indexed


def _repeat_std(row: dict[str, Any], metric: str) -> float | None:
    meta = row.get("metadata")
    if not isinstance(meta, dict):
        return None
    repeat_stats = meta.get("repeat_stats")
    if not isinstance(repeat_stats, dict):
        return None
    entry = repeat_stats.get(metric)
    if not isinstance(entry, dict):
        return None
    raw_std = entry.get("std")
    if isinstance(raw_std, bool) or not isinstance(raw_std, (int, float)):
        return None
    std_val = float(raw_std)
    if not math.isfinite(std_val) or std_val < 0.0:
        return None
    return std_val


def classify_regressions(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    threshold: float = 0.1,
    latency_relative_threshold: float = 0.2,
    latency_min_absolute_delta_ms: float = 5.0,
    cost_min_absolute_delta: float = 0.001,
    *,
    noise_tolerance: float | None = None,
    use_repeat_variance: bool = True,
    variance_multiplier: float = 2.0,
) -> dict[str, list[dict[str, Any]]]:
    """Classify per-example metric degradations into real regressions vs. ``within_noise``.

    New ``example_error`` transitions and finite-to-non-finite score changes are
    never suppressed as noise regardless of ``noise_tolerance`` or repeat variance.
    """
    explicit_band = (
        _validate_non_negative_band("noise_tolerance", noise_tolerance)
        if noise_tolerance is not None
        else None
    )
    mult = _validate_non_negative_band("variance_multiplier", variance_multiplier)

    by_key_a, by_key_b = _index_rows(rows_a), _index_rows(rows_b)

    regressions: list[dict[str, Any]] = []
    within_noise: list[dict[str, Any]] = []
    for key, row_a in by_key_a.items():
        row_b = by_key_b.get(key)
        if row_b is None:
            continue
        if row_b.get("error") and not row_a.get("error"):
            regressions.append({
                "id": row_a.get("id"),
                "input": row_a["input"],
                "metric": "example_error",
                "before": 0.0,
                "after": 1.0,
                "delta": 1.0,
            })
            continue
        for metric, before in row_a["scores"].items():
            after = row_b["scores"].get(metric)
            if after is None:
                continue

            bare = _bare_metric(metric)
            if bare in _NEUTRAL_METRICS:
                continue
            if isinstance(before, bool) or isinstance(after, bool):
                continue
            if math.isfinite(float(before)) and not math.isfinite(float(after)):
                regressions.append(
                    {
                        "id": row_a.get("id"),
                        "input": row_a["input"],
                        "metric": metric,
                        "before": before,
                        "after": after,
                        "delta": float("nan"),
                    }
                )
                continue
            if bare in _HIGHER_IS_WORSE_RELATIVE:
                if before <= 0:
                    continue  # can't compute a meaningful percentage against a ~0 baseline
                absolute_delta = after - before
                relative_delta = absolute_delta / before
                floor = (
                    latency_min_absolute_delta_ms
                    if bare == "latency_ms"
                    else cost_min_absolute_delta
                )
                is_regression = (
                    relative_delta > latency_relative_threshold
                    and absolute_delta > floor
                )
            elif bare in _HIGHER_IS_WORSE_UNIT:
                is_regression = (after - before) > threshold
            else:
                is_regression = (after - before) < -threshold

            if is_regression:
                entry: dict[str, Any] = {
                    "id": row_a.get("id"),
                    "input": row_a["input"],
                    "metric": metric,
                    "before": before,
                    "after": after,
                    "delta": after - before,
                }
                if bare not in _HIGHER_IS_WORSE_RELATIVE:
                    effective_band = explicit_band if explicit_band is not None else 0.0
                    if use_repeat_variance:
                        std_a = _repeat_std(row_a, metric)
                        std_b = _repeat_std(row_b, metric)
                        if std_a is not None or std_b is not None:
                            pooled_std = math.hypot(std_a or 0.0, std_b or 0.0)
                            effective_band = max(effective_band, mult * pooled_std)
                    if effective_band > 0.0 and abs(float(after) - float(before)) <= effective_band:
                        entry["status"] = "within_noise"
                        entry["noise_band"] = round(effective_band, 6)
                        within_noise.append(entry)
                        continue
                regressions.append(entry)

    def _severity(r: dict[str, Any]) -> tuple[int, float]:
        # Tier 0: unit-scale quality/error metrics sorted ahead of raw relative metrics
        # (latency_ms, cost) so latency noise never hides quality drops past display limits.
        delta = r["delta"]
        if isinstance(delta, (int, float)) and not math.isfinite(float(delta)):
            return (0, float("-inf"))
        bare = _bare_metric(r["metric"])
        if bare in _HIGHER_IS_WORSE_RELATIVE:
            rel = ((r["after"] - r["before"]) / r["before"]) if r["before"] > 0 else delta
            return (1, -rel)
        unit_severity = -delta if bare in _HIGHER_IS_WORSE_UNIT else delta
        return (0, unit_severity)

    regressions.sort(key=_severity)
    within_noise.sort(key=_severity)
    return {"regressions": regressions, "within_noise": within_noise}


def detect_regressions(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    threshold: float = 0.1,
    latency_relative_threshold: float = 0.2,
    latency_min_absolute_delta_ms: float = 5.0,
    cost_min_absolute_delta: float = 0.001,
    *,
    noise_tolerance: float | None = None,
    use_repeat_variance: bool = True,
    variance_multiplier: float = 2.0,
) -> list[dict[str, Any]]:
    """Match examples between two runs by their `id` or `input` text and flag
    per-metric regressions — this is what catches "one example completely
    broke" that an aggregate-average diff hides.

    Delegates to :func:`classify_regressions` and returns only regressions
    exceeding any configured ``noise_tolerance`` or empirical repeat-variance band.
    """
    return classify_regressions(
        rows_a,
        rows_b,
        threshold=threshold,
        latency_relative_threshold=latency_relative_threshold,
        latency_min_absolute_delta_ms=latency_min_absolute_delta_ms,
        cost_min_absolute_delta=cost_min_absolute_delta,
        noise_tolerance=noise_tolerance,
        use_repeat_variance=use_repeat_variance,
        variance_multiplier=variance_multiplier,
    )["regressions"]


def summarize_metric_significance(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    confidence: float = 0.95,
    n_boot: int = 1000,
    seed: int = 42,
    noise_tolerance: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Run paired bootstrap CIs across matched non-errored rows for ``B - A`` per metric."""
    from kalibrag.core.stats import paired_bootstrap_test

    explicit_band = (
        _validate_non_negative_band("noise_tolerance", noise_tolerance)
        if noise_tolerance is not None
        else None
    )
    by_key_a, by_key_b = _index_rows(rows_a), _index_rows(rows_b)
    paired_by_metric: dict[str, tuple[list[float], list[float]]] = {}
    for key, row_a in by_key_a.items():
        row_b = by_key_b.get(key)
        if row_b is None or row_a.get("error") or row_b.get("error"):
            continue
        scores_a = row_a.get("scores") or {}
        scores_b = row_b.get("scores") or {}
        for metric, val_a in scores_a.items():
            if _bare_metric(metric) in _NEUTRAL_METRICS:
                continue
            val_b = scores_b.get(metric)
            if (
                val_b is None
                or isinstance(val_a, bool)
                or isinstance(val_b, bool)
                or not isinstance(val_a, (int, float))
                or not isinstance(val_b, (int, float))
            ):
                continue
            fa, fb = float(val_a), float(val_b)
            if not (math.isfinite(fa) and math.isfinite(fb)):
                continue
            bucket = paired_by_metric.setdefault(metric, ([], []))
            bucket[0].append(fa)
            bucket[1].append(fb)

    summary: dict[str, dict[str, Any]] = {}
    for metric in sorted(paired_by_metric):
        vals_a, vals_b = paired_by_metric[metric]
        res = paired_bootstrap_test(
            vals_b,
            vals_a,
            metric="mean",
            n_boot=n_boot,
            confidence=confidence,
            seed=seed,
        )
        ci_low = res.get("ci_low")
        ci_high = res.get("ci_high")
        delta = res.get("delta")
        ci_excludes_zero = (
            ci_low is not None and ci_high is not None and (ci_low > 0.0 or ci_high < 0.0)
        )
        exceeds_band = (
            explicit_band is None
            or (delta is not None and abs(float(delta)) > explicit_band)
        )
        status = "significant" if (ci_excludes_zero and exceeds_band) else "within_noise"
        summary[metric] = {
            **res,
            "n": len(vals_a),
            "status": status,
        }
    return summary
