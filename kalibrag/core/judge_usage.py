"""Concurrency-safe, per-example accounting for live LLM judge calls.

Purpose:
    Records provider-reported token usage and best-effort USD cost without
    conflating judge spend with the system-under-test ``cost`` metric.
Inputs / Outputs:
    ``LiteLLMJudge`` records successful provider responses; ``Runner`` captures
    those records in per-example metadata and aggregates them for reports.
Architecture Fit:
    Internal context-local accounting shared by sync, threaded, and asyncio runs.
    Cache hits record nothing because they do not incur new provider spend.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
import threading
from typing import Any, Iterator, Optional


# Fallback per-token USD rates for common models when LiteLLM pricing is
# unavailable. Unknown models deliberately return None rather than cost 0.0.
_FALLBACK_MODEL_RATES_PER_TOKEN: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15e-6, 0.60e-6),
    "gpt-4o": (2.5e-6, 10.0e-6),
    "claude-3-5-sonnet": (3.0e-6, 15.0e-6),
    "claude-3-5-haiku": (0.8e-6, 4.0e-6),
}


def estimate_fallback_token_cost(
    model: str, prompt_tokens: int, completion_tokens: int
) -> Optional[float]:
    """Estimate USD token cost for standard models when LiteLLM pricing is unavailable."""
    normalized = model.strip().lower().rsplit("/", 1)[-1]
    for prefix, (prompt_rate, completion_rate) in sorted(
        _FALLBACK_MODEL_RATES_PER_TOKEN.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if normalized == prefix or normalized.startswith(prefix):
            return float(prompt_tokens * prompt_rate + completion_tokens * completion_rate)
    return None


class JudgeUsageCollector:
    """Mutable collector shared by child tasks/threads within one example.

    A lock makes record/summary safe for threaded ensembles and parallel judge
    calls. Each runner example owns a distinct collector, preventing concurrent
    examples from charging one another for provider calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []

    def record(
        self,
        *,
        model: str,
        usage_reported: bool,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        total_tokens: Optional[int],
        cost_usd: Optional[float],
    ) -> None:
        record = {
            "model": model,
            "usage_reported": usage_reported,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        }
        with self._lock:
            self._records.append(record)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = [dict(record) for record in self._records]
        return summarize_judge_usage(records)


_CURRENT_COLLECTOR: ContextVar[Optional[JudgeUsageCollector]] = ContextVar(
    "kalibrag_judge_usage_collector", default=None
)


@contextmanager
def capture_judge_usage() -> Iterator[JudgeUsageCollector]:
    """Capture live judge responses in the current sync/async example context."""
    collector = JudgeUsageCollector()
    token = _CURRENT_COLLECTOR.set(collector)
    try:
        yield collector
    finally:
        _CURRENT_COLLECTOR.reset(token)


def record_judge_usage(
    *,
    model: str,
    usage_reported: bool,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    cost_usd: Optional[float] = None,
) -> None:
    """Record one provider response when a runner capture context is active."""
    collector = _CURRENT_COLLECTOR.get()
    if collector is None:
        return
    if cost_usd is not None and (not math.isfinite(cost_usd) or cost_usd < 0.0):
        cost_usd = None
    collector.record(
        model=model,
        usage_reported=usage_reported,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
    )


def summarize_judge_usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize response records without presenting missing usage as zero spend."""
    priced_costs = [
        float(record["cost_usd"])
        for record in records
        if isinstance(record.get("cost_usd"), (int, float))
        and not isinstance(record.get("cost_usd"), bool)
        and math.isfinite(float(record["cost_usd"]))
    ]
    return {
        "calls": len(records),
        "responses_with_usage": sum(bool(record.get("usage_reported")) for record in records),
        "prompt_tokens": sum(int(record.get("prompt_tokens") or 0) for record in records),
        "completion_tokens": sum(int(record.get("completion_tokens") or 0) for record in records),
        "total_tokens": sum(int(record.get("total_tokens") or 0) for record in records),
        "cost_usd": sum(priced_costs) if priced_costs else None,
        "unpriced_calls": sum(record.get("cost_usd") is None for record in records),
        "models": sorted({str(record.get("model") or "unknown") for record in records}),
    }


def combine_judge_usage(summaries: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Combine per-example summaries; return None when no live judge call occurred."""
    active = [summary for summary in summaries if int(summary.get("calls", 0)) > 0]
    if not active:
        return None
    costs = [
        float(summary["cost_usd"])
        for summary in active
        if isinstance(summary.get("cost_usd"), (int, float))
        and not isinstance(summary.get("cost_usd"), bool)
        and math.isfinite(float(summary["cost_usd"]))
    ]
    return {
        "calls": sum(int(summary.get("calls", 0)) for summary in active),
        "responses_with_usage": sum(
            int(summary.get("responses_with_usage", 0)) for summary in active
        ),
        "prompt_tokens": sum(int(summary.get("prompt_tokens", 0)) for summary in active),
        "completion_tokens": sum(int(summary.get("completion_tokens", 0)) for summary in active),
        "total_tokens": sum(int(summary.get("total_tokens", 0)) for summary in active),
        "cost_usd": sum(costs) if costs else None,
        "unpriced_calls": sum(int(summary.get("unpriced_calls", 0)) for summary in active),
        "models": sorted(
            {
                model
                for summary in active
                for model in summary.get("models", [])
                if isinstance(model, str)
            }
        ),
    }
