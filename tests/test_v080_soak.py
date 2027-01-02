"""Scale and cancellation soak tests for v0.8.0 Phase B.

Purpose:
    Verifies bounded memory (``tracemalloc``), zero errors, and 100% warm-cache
    hit rate across ``N = 2,000`` examples in both sync (``Runner.run``) and
    async (``Runner.arun``, concurrency 24) modes, plus clean task cancellation
    and atomic cache integrity.
Inputs / Outputs:
    Uses an in-process stub judge backend and ``tmp_path``; zero network or
    LLM calls.
Architecture Fit:
    Offline operational hardening suite extending ``test_operational_resilience.py``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
import tracemalloc
from typing import Any

import pytest

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.registry import registry
from kalibrag.core.runner import Runner

_SOAK_N = 2000
_PEAK_MEM_LIMIT_BYTES = 120 * 1024 * 1024


class _SoakCountingJudge(BaseJudgeBackend):
    """Fast thread-safe counting judge backend for sync/async soak tests."""

    lock = threading.Lock()
    calls = 0

    def __init__(self, model: str = "soak-stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        with _SoakCountingJudge.lock:
            _SoakCountingJudge.calls += 1
        return 0.8

    async def ascore(self, prompt: str) -> float:
        with _SoakCountingJudge.lock:
            _SoakCountingJudge.calls += 1
        await asyncio.sleep(0)
        return 0.8


class _CancellableAsyncJudge(BaseJudgeBackend):
    """Async judge that signals entry and waits long enough to be cancelled."""

    started: asyncio.Event | None = None
    in_flight = 0

    def __init__(self, model: str = "cancel-stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        return 0.9

    async def ascore(self, prompt: str) -> float:
        _CancellableAsyncJudge.in_flight += 1
        if _CancellableAsyncJudge.started is not None:
            _CancellableAsyncJudge.started.set()
        try:
            await asyncio.sleep(0.05)
            return 0.9
        finally:
            _CancellableAsyncJudge.in_flight -= 1


registry.register_judge_backend("test_v080_soak_counting", _SoakCountingJudge)
registry.register_judge_backend("test_v080_soak_cancel", _CancellableAsyncJudge)


def _build_soak_rows(count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"soak-{i}",
            "input": f"Question {i}: what is the policy retention window?",
            "output": f"The retention window for item {i} is {30 + (i % 7)} days.",
            "context": [f"Policy item {i} specifies a retention window of {30 + (i % 7)} days."],
        }
        for i in range(count)
    ]


def test_sync_soak_2000_examples_bounded_memory_and_cache_hits(tmp_path: Path) -> None:
    """N=2,000 sync run stays under 120 MB peak and achieves 100% warm-cache hit rate."""
    _SoakCountingJudge.calls = 0
    rows = _build_soak_rows(_SOAK_N)
    cache_dir = str(tmp_path / "sync_cache")
    cfg = EvalConfig(
        track="rag",
        dataset=rows,
        adapter="static",
        metrics=["answer_relevancy"],
        judge_backend="test_v080_soak_counting",
        judge_model="soak-stub",
        cache=True,
        cache_dir=cache_dir,
        max_concurrency=8,
        save_run=False,
    )

    tracemalloc.start()
    try:
        cold = Runner(cfg).run()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(cold.per_example) == _SOAK_N
    assert cold.error_count == 0
    assert _SoakCountingJudge.calls == _SOAK_N
    assert peak_bytes < _PEAK_MEM_LIMIT_BYTES

    warm = Runner(cfg).run()
    assert len(warm.per_example) == _SOAK_N
    assert warm.error_count == 0
    assert _SoakCountingJudge.calls == _SOAK_N
    assert warm.aggregate()["answer_relevancy"] == cold.aggregate()["answer_relevancy"]


def test_async_soak_2000_examples_concurrency_and_cache_hits(tmp_path: Path) -> None:
    """N=2,000 async run (concurrency=24) stays under 120 MB peak and hits warm cache 100%."""
    _SoakCountingJudge.calls = 0
    rows = _build_soak_rows(_SOAK_N)
    cache_dir = str(tmp_path / "async_cache")
    cfg = EvalConfig(
        track="rag",
        dataset=rows,
        adapter="static",
        metrics=["answer_relevancy"],
        judge_backend="test_v080_soak_counting",
        judge_model="soak-stub",
        cache=True,
        cache_dir=cache_dir,
        max_concurrency=24,
        save_run=False,
    )

    async def _run_both() -> tuple[Any, Any, int]:
        tracemalloc.start()
        try:
            cold_res = await Runner(cfg).arun()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        warm_res = await Runner(cfg).arun()
        return cold_res, warm_res, peak

    cold, warm, peak_bytes = asyncio.run(_run_both())
    assert len(cold.per_example) == _SOAK_N
    assert cold.error_count == 0
    assert _SoakCountingJudge.calls == _SOAK_N
    assert peak_bytes < _PEAK_MEM_LIMIT_BYTES
    assert len(warm.per_example) == _SOAK_N
    assert warm.error_count == 0
    assert _SoakCountingJudge.calls == _SOAK_N
    assert warm.aggregate()["answer_relevancy"] == cold.aggregate()["answer_relevancy"]


def test_async_cancellation_clean_teardown_and_cache_integrity(tmp_path: Path) -> None:
    """Mid-flight cancellation propagates cleanly with zero .tmp or corrupt cache files."""
    rows = _build_soak_rows(40)
    cache_dir = tmp_path / "cancel_cache"
    cfg = EvalConfig(
        track="rag",
        dataset=rows,
        adapter="static",
        metrics=["answer_relevancy"],
        judge_backend="test_v080_soak_cancel",
        judge_model="cancel-stub",
        cache=True,
        cache_dir=str(cache_dir),
        max_concurrency=8,
        save_run=False,
    )

    async def _run_and_cancel() -> None:
        _CancellableAsyncJudge.in_flight = 0
        _CancellableAsyncJudge.started = asyncio.Event()
        task = asyncio.create_task(Runner(cfg).arun())
        await asyncio.wait_for(_CancellableAsyncJudge.started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Allow any finally blocks on cancelled sibling tasks to settle.
        await asyncio.sleep(0.01)
        assert _CancellableAsyncJudge.in_flight == 0

    asyncio.run(_run_and_cancel())
    assert list(cache_dir.glob("*.tmp")) == []
    for entry_file in cache_dir.glob("*.json"):
        data = json.loads(entry_file.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
