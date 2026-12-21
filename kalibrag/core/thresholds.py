"""Shared run-level metric decisions for execution and reporting."""

import math
from typing import Any

from kalibrag.core.config import ThresholdConfig
from kalibrag.core.stats import failure_rate, percentile


def threshold_failures(
    t: ThresholdConfig, raw_values: list[Any], row_count: int
) -> list[str]:
    failures: list[str] = []
    if not raw_values:
        failures.append(f"{t.metric}: no scores reported (check track/metrics config)")
        return failures

    values: list[float] = []
    invalid_count = 0
    for raw_val in raw_values:
        if isinstance(raw_val, bool):
            invalid_count += 1
            continue
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if not math.isfinite(num):
            invalid_count += 1
            continue
        values.append(num)
    if invalid_count:
        failures.append(
            f"{t.metric}: {invalid_count} non-finite or non-numeric score(s)"
        )

    if (t.worst_case_min is not None or t.worst_case_max is not None) and (
        len(raw_values) < row_count
    ):
        missing_count = row_count - len(raw_values)
        failures.append(
            f"{t.metric}: missing score on {missing_count}/{row_count} "
            f"example(s) (required by worst_case bound)"
        )

    if not values:
        return failures

    mean = sum(values) / len(values)
    if t.min is not None and mean < t.min:
        failures.append(f"{t.metric}: mean {mean:.3f} < {t.min} (min)")
    if t.max is not None and mean > t.max:
        failures.append(f"{t.metric}: mean {mean:.3f} > {t.max} (max)")

    if t.worst_case_min is not None:
        worst = min(values)
        if worst < t.worst_case_min:
            failures.append(
                f"{t.metric}: worst-case {worst:.3f} < {t.worst_case_min} (worst_case_min)"
            )
    if t.worst_case_max is not None:
        worst = max(values)
        if worst > t.worst_case_max:
            failures.append(
                f"{t.metric}: worst-case {worst:.3f} > {t.worst_case_max} (worst_case_max)"
            )

    if t.tail_min is not None:
        worst_tail = percentile(values, t.tail_percentile)
        if worst_tail < t.tail_min:
            failures.append(
                f"{t.metric}: worst {t.tail_percentile:g}% (p{t.tail_percentile:g}) "
                f"{worst_tail:.3f} < {t.tail_min} (tail_min)"
            )
    if t.tail_max is not None:
        worst_tail = percentile(values, 100 - t.tail_percentile)
        if worst_tail > t.tail_max:
            failures.append(
                f"{t.metric}: worst {t.tail_percentile:g}% (p{100 - t.tail_percentile:g}) "
                f"{worst_tail:.3f} > {t.tail_max} (tail_max)"
            )

    if t.max_failure_rate is not None:
        fail_thresh = t.failure_below if t.failure_below is not None else 0.5
        rate = failure_rate(values, fail_thresh)
        if rate > t.max_failure_rate:
            failures.append(
                f"{t.metric}: failure rate {rate:.1%} > {t.max_failure_rate:.1%} "
                f"(examples scoring below {fail_thresh})"
            )

    return failures
