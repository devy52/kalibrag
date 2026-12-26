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


def detect_regressions(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    threshold: float = 0.1,
    latency_relative_threshold: float = 0.2,
    latency_min_absolute_delta_ms: float = 5.0,
    cost_min_absolute_delta: float = 0.001,
) -> list[dict[str, Any]]:
    """Match examples between two runs by their `id` or `input` text and flag
    per-metric regressions — this is what catches "one example completely
    broke" that an aggregate-average diff hides.

    For ordinary 0.0-1.0 higher-is-better metrics: a regression is a drop
    beyond `threshold` (`(after - before) < -threshold`).
    For unit-scale error/hallucination rates (`hallucination_rate`,
    `contradiction_rate`, `ungrounded_rate`): a regression is an increase
    beyond `threshold` (`(after - before) > threshold`).
    For relative raw metrics (`latency_ms`, `cost`): a regression needs
    BOTH a relative increase over `latency_relative_threshold` AND an
    absolute increase over its noise floor (`latency_min_absolute_delta_ms`
    for `latency_ms`, `cost_min_absolute_delta` for `cost`). Multi-track
    prefixed names (e.g. `rag.hallucination_rate`) are normalized before
    direction lookup.

    New example errors always count as a regression, regardless of threshold.
    Examples present in only one run are skipped (nothing to compare).
    Returns a flat list of regressions, each with input/metric/before/
    after/delta, most severe first.
    """
    def _key(row: dict[str, Any]) -> Any:
        raw_id = row.get("id")
        if raw_id is not None and raw_id != "":
            return raw_id
        return row["input"]

    def index(rows: list[dict[str, Any]]) -> dict[Any, dict[str, Any]]:
        indexed = {}
        for row in rows:
            key = _key(row)
            if key in indexed:
                raise ValueError("Duplicate comparison key. Supply unique example IDs in each run.")
            indexed[key] = row
        return indexed

    by_key_a, by_key_b = index(rows_a), index(rows_b)

    regressions: list[dict[str, Any]] = []
    for key, row_a in by_key_a.items():
        row_b = by_key_b.get(key)
        if row_b is None:
            continue
        if row_b.get("error") and not row_a.get("error"):
            regressions.append({
                "input": row_a["input"], "metric": "example_error",
                "before": 0.0, "after": 1.0, "delta": 1.0,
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
                regressions.append(
                    {
                        "id": row_a.get("id"),
                        "input": row_a["input"],
                        "metric": metric,
                        "before": before,
                        "after": after,
                        "delta": after - before,
                    }
                )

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
    return regressions
