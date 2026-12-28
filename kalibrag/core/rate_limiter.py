"""Token-bucket rate limiter supporting both synchronous threads and asyncio coroutines.

Purpose:
    Prevents burst HTTP 429 errors against LLM judge providers (OpenRouter, OpenAI,
    Anthropic, Azure) by pacing requests-per-minute (RPM) and tokens-per-minute (TPM).
Inputs:
    - requests_per_minute: Maximum allowed requests per 60-second window (None = unlimited).
    - tokens_per_minute: Maximum allowed estimated tokens per 60-second window (None = unlimited).
Outputs:
    - Paced execution via `acquire(tokens)` (sync) or `await aacquire(tokens)` (async).
"""

from __future__ import annotations

import asyncio
import math
import threading
import time
from typing import Callable, Optional


def _validate_positive_finite(name: str, value: float) -> float:
    """Validate that `value` is a finite, non-boolean number strictly greater than zero."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be > 0 and finite; got {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be > 0 and finite; got {value!r}") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite; got {value!r}")
    return num


def _validate_non_negative_finite(name: str, value: float) -> float:
    """Validate that `value` is a finite, non-boolean number greater than or equal to zero."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be >= 0 and finite; got {value!r}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be >= 0 and finite; got {value!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite; got {value!r}")
    return num


class _Bucket:
    """Continuous-refill token bucket state."""

    def __init__(self, capacity: float, refill_rate_per_sec: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = _validate_positive_finite("capacity", capacity)
        self.tokens = self.capacity
        self.refill_rate = _validate_positive_finite("refill_rate_per_sec", refill_rate_per_sec)
        self.clock = clock
        self.last_refill = self.clock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_refill)
        if elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now

    def peek_wait(self, amount: float, now: float) -> float:
        """Compute required wait time at `now` without mutating bucket state."""
        req = _validate_non_negative_finite("amount", amount)
        if req <= 0.0:
            return 0.0
        elapsed = max(0.0, now - self.last_refill)
        available = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        if available >= req:
            return 0.0
        deficit = req - available
        base_time = max(now, self.last_refill)
        return (base_time + deficit / self.refill_rate) - now

    def commit(self, amount: float, now: float, dispatch_time: float) -> None:
        """Deduct `amount` relative to `now` without double-counting scheduled wait time."""
        req = _validate_non_negative_finite("amount", amount)
        if req <= 0.0:
            return
        self._refill(now)
        if self.tokens >= req:
            self.tokens -= req
            if dispatch_time > self.last_refill:
                self.last_refill = dispatch_time
        else:
            deficit = req - self.tokens
            base_time = max(now, self.last_refill)
            scheduled_at = base_time + deficit / self.refill_rate
            self.tokens = 0.0
            self.last_refill = max(dispatch_time, scheduled_at)

    def reserve(self, amount: float) -> float:
        """Reserve `amount` tokens and return required wait time in seconds (0.0 if immediate)."""
        now = self.clock()
        wait = self.peek_wait(amount, now)
        self.commit(amount, now, now + wait)
        return wait


class TokenBucketRateLimiter:
    """Thread-safe and coroutine-safe dual token bucket (RPM + TPM)."""

    def __init__(
        self,
        requests_per_minute: Optional[float] = None,
        tokens_per_minute: Optional[float] = None,
        burst_capacity: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        rpm_val = _validate_positive_finite("requests_per_minute", requests_per_minute) if requests_per_minute is not None else None
        tpm_val = _validate_positive_finite("tokens_per_minute", tokens_per_minute) if tokens_per_minute is not None else None
        burst_val = _validate_positive_finite("burst_capacity", burst_capacity) if burst_capacity is not None else None

        self.requests_per_minute = rpm_val
        self.tokens_per_minute = tpm_val
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()

        rpm_cap = (
            burst_val
            if burst_val is not None
            else (max(1.0, rpm_val) if rpm_val is not None else 1.0)
        )
        self._rpm_bucket: Optional[_Bucket] = (
            _Bucket(capacity=rpm_cap, refill_rate_per_sec=rpm_val / 60.0, clock=clock)
            if rpm_val is not None
            else None
        )
        self._tpm_bucket: Optional[_Bucket] = (
            _Bucket(capacity=max(1.0, tpm_val), refill_rate_per_sec=tpm_val / 60.0, clock=clock)
            if tpm_val is not None
            else None
        )
        self.total_wait_seconds: float = 0.0
        self.total_requests: int = 0

    @staticmethod
    def estimate_tokens(prompt: str, default_completion_tokens: int = 256) -> int:
        """Heuristic token estimate (~4 chars/token + expected response overhead)."""
        return max(1, len(prompt) // 4 + default_completion_tokens)

    def _reserve_wait(self, estimated_tokens: int = 1) -> float:
        req_tokens = _validate_non_negative_finite("estimated_tokens", estimated_tokens)
        with self._lock:
            now = self._clock()
            wait_rpm = self._rpm_bucket.peek_wait(1.0, now) if self._rpm_bucket is not None else 0.0
            wait_tpm = (
                self._tpm_bucket.peek_wait(req_tokens, now)
                if self._tpm_bucket is not None
                else 0.0
            )
            wait_sec = max(wait_rpm, wait_tpm)
            dispatch_time = now + wait_sec
            if self._rpm_bucket is not None:
                self._rpm_bucket.commit(1.0, now, dispatch_time)
            if self._tpm_bucket is not None:
                self._tpm_bucket.commit(req_tokens, now, dispatch_time)
            self.total_wait_seconds += wait_sec
            self.total_requests += 1
            return wait_sec

    def acquire(self, estimated_tokens: int = 1) -> float:
        """Synchronously acquire permission for 1 request and `estimated_tokens` tokens."""
        wait_sec = self._reserve_wait(estimated_tokens=estimated_tokens)
        if wait_sec > 0:
            self._sleep(wait_sec)
        return wait_sec

    async def aacquire(self, estimated_tokens: int = 1) -> float:
        """Asynchronously acquire permission for 1 request and `estimated_tokens` tokens."""
        wait_sec = self._reserve_wait(estimated_tokens=estimated_tokens)
        if wait_sec > 0:
            await asyncio.sleep(wait_sec)
        return wait_sec
