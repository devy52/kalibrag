"""Operational resilience tests: concurrent FileCache runs, rate-limit recovery,
provider outages/retries, partial-run recovery, cost accounting, and large-dataset memory.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from typing import Any
import tracemalloc
from unittest.mock import patch

import pytest

from kalibrag.api import evaluate
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.rate_limiter import TokenBucketRateLimiter
from kalibrag.core.registry import registry
from kalibrag.core.runner import Runner
from kalibrag.judges.litellm_judge import LiteLLMJudge


class _PartialFailJudge(BaseJudgeBackend):
    calls: list[str] = []

    def __init__(self, model: str = "stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        _PartialFailJudge.calls.append(prompt)
        if "FAIL_ONCE_Q8" in prompt or "FAIL_ONCE_Q9" in prompt:
            if sum(1 for p in _PartialFailJudge.calls if "FAIL_ONCE_Q8" in p or "FAIL_ONCE_Q9" in p) <= 2:
                raise RuntimeError("Upstream 503 outage")
        return 1.0

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        val = self.score(prompt)
        return val, {
            "claims": [{"claim": "Claim", "verdict": "SUPPORTED", "evidence_quote": "Ctx"}],
            "supported_claims": 1,
            "ungrounded_claims": 0,
            "contradicted_claims": 0,
        }


registry.register_judge_backend("test_v036_partial_fail", _PartialFailJudge)


def test_concurrent_runs_maintain_file_cache_consistency(tmp_path) -> None:
    cache_dir = str(tmp_path / "shared_cache")
    dataset = [
        {
            "input": f"Concurrent Q{i}",
            "output": f"Answer {i}",
            "context": [f"Context {i}"],
        }
        for i in range(6)
    ]

    def _worker(worker_id: int) -> Any:
        cfg = EvalConfig(
            track="rag",
            dataset=dataset,
            adapter="static",
            metrics=["faithfulness"],
            judge_backend="dummy",
            judge_model="dummy",
            cache=True,
            cache_dir=cache_dir,
            max_concurrency=3,
            save_run=False,
        )
        return Runner(cfg).run()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert all(r.error_count == 0 for r in results)
    cache_files = list((tmp_path / "shared_cache").glob("*.json"))
    assert len(cache_files) == 6
    for f in cache_files:
        parsed = json.loads(f.read_text(encoding="utf-8"))
        assert "score" in parsed and "prompt_sha256" in parsed

    # Subsequent sequential run MUST observe 100% cache hits across all 6 items
    followup = evaluate(
        data=dataset,
        track="rag",
        metrics=["faithfulness"],
        judge_backend="dummy",
        judge_model="dummy",
        no_cache=False,
        cache_dir=cache_dir,
    )
    assert followup.cache_stats == {"hits": 6, "misses": 0}


def test_rate_limiter_burst_exhaustion_and_window_recovery() -> None:
    now_box = [100.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now_box[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        now_box[0] += sec

    limiter = TokenBucketRateLimiter(
        requests_per_minute=60.0,  # 1 req/sec refill
        tokens_per_minute=600.0,   # 10 tokens/sec refill
        burst_capacity=2.0,
        clock=_clock,
        sleep_fn=_sleep,
    )
    # 2 immediate burst requests allowed with 0 wait
    assert limiter.acquire(estimated_tokens=10) == 0.0
    assert limiter.acquire(estimated_tokens=10) == 0.0
    # 3rd request exhausts burst and schedules recovery wait > 0
    wait_3 = limiter.acquire(estimated_tokens=10)
    assert wait_3 == pytest.approx(1.0, abs=1e-6)
    assert sleeps == [pytest.approx(1.0, abs=1e-6)]

    # Advance virtual clock past full window recovery -> immediate burst capacity restored
    now_box[0] += 60.0
    assert limiter.acquire(estimated_tokens=10) == 0.0

    # Async acquisition path
    async def _run_async_acquire() -> list[float]:
        async_limiter = TokenBucketRateLimiter(requests_per_minute=6000.0, burst_capacity=1.0)
        return list(
            await asyncio.gather(async_limiter.aacquire(1), async_limiter.aacquire(1))
        )

    waits = asyncio.run(_run_async_acquire())
    assert waits[0] == 0.0
    assert waits[1] > 0.0


def test_litellm_judge_retries_transient_outages_and_accounts_usage_under_failures(tmp_path) -> None:
    import litellm

    def _make_resp(content: str, prompt_tok: int, comp_tok: int) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            },
        }

    # 1. Transient RateLimitError + ServiceUnavailableError + Timeout recover within max_retries=3
    attempt_counter = {"n": 0}

    def _flaky_completion(**kwargs: Any) -> Any:
        attempt_counter["n"] += 1
        if attempt_counter["n"] == 1:
            raise litellm.exceptions.RateLimitError(
                message="429 too many requests", llm_provider="openai", model="gpt-4o-mini"
            )
        if attempt_counter["n"] == 2:
            raise litellm.exceptions.ServiceUnavailableError(
                message="503 unavailable", llm_provider="openai", model="gpt-4o-mini"
            )
        if attempt_counter["n"] == 3:
            raise litellm.exceptions.Timeout(
                message="request timed out", llm_provider="openai", model="gpt-4o-mini"
            )
        return _make_resp('{"score": 0.9, "reasoning": "ok"}', 100, 20)

    judge = LiteLLMJudge(model="gpt-4o-mini", max_retries=3, retry_base_delay=0.001)
    with patch("litellm.completion", side_effect=_flaky_completion), patch("time.sleep"):
        score = judge.score("Score this")
    assert score == 0.9
    assert attempt_counter["n"] == 4

    # 2. Cost accounting + partial outage isolation across 3 examples (1 fails permanently, 2 succeed, rerun uses cache)
    def _partial_outage_completion(**kwargs: Any) -> Any:
        user_msg = kwargs["messages"][0]["content"]
        if "BAD_ROW" in user_msg:
            raise litellm.exceptions.ServiceUnavailableError(
                message="503 permanent", llm_provider="openai", model="gpt-4o-mini"
            )
        return _make_resp(
            json.dumps(
                {
                    "claims": [{"claim": "Good fact", "verdict": "SUPPORTED", "evidence_quote": "Good fact"}],
                    "score": 1.0,
                }
            ),
            prompt_tok=50,
            comp_tok=25,
        )

    cache_dir = str(tmp_path / "usage_cache")
    rows = [
        {"input": "GOOD_1", "output": "Good fact", "context": ["Good fact"]},
        {"input": "BAD_ROW", "output": "Bad", "context": ["Ctx"]},
        {"input": "GOOD_2", "output": "Good fact", "context": ["Good fact"]},
    ]
    cfg = EvalConfig(
        track="rag",
        dataset=rows,
        adapter="static",
        metrics=["faithfulness"],
        judge_backend="litellm",
        judge_model="gpt-4o-mini",
        judge_config={"max_retries": 0, "retry_base_delay": 0.001},
        cache=True,
        cache_dir=cache_dir,
        save_run=False,
    )
    with (
        patch("litellm.completion", side_effect=_partial_outage_completion),
        patch("litellm.cost_per_token", return_value=(0.0005, 0.0005)),
    ):
        first_res = Runner(cfg).run()

    assert first_res.error_count == 1
    assert first_res.error_rate == pytest.approx(1 / 3, abs=1e-4)
    assert first_res.judge_usage is not None
    # Only the 2 succeeded calls contribute usage/cost; the failed BAD_ROW does not fabricate spend
    assert first_res.judge_usage["calls"] == 2
    assert first_res.judge_usage["prompt_tokens"] == 100
    assert first_res.judge_usage["completion_tokens"] == 50
    assert first_res.judge_usage["cost_usd"] == pytest.approx(0.002, abs=1e-9)

    # Cached rerun when outage heals: 2 cache hits (0 extra cost), only BAD_ROW invokes provider
    def _healed_completion(**kwargs: Any) -> Any:
        return _make_resp(
            json.dumps(
                {
                    "claims": [{"claim": "Bad", "verdict": "UNGROUNDED"}],
                    "score": 0.0,
                }
            ),
            prompt_tok=40,
            comp_tok=10,
        )

    with (
        patch("litellm.completion", side_effect=_healed_completion),
        patch("litellm.cost_per_token", return_value=(0.0002, 0.0002)),
    ):
        healed_res = Runner(cfg).run()

    assert healed_res.error_count == 0
    assert healed_res.cache_stats == {"hits": 2, "misses": 1}
    assert healed_res.judge_usage is not None
    assert healed_res.judge_usage["calls"] == 1
    assert healed_res.judge_usage["cost_usd"] == pytest.approx(0.0004, abs=1e-9)


def test_partial_run_recovery_and_error_rate_gate(tmp_path) -> None:
    _PartialFailJudge.calls = []
    cache_dir = str(tmp_path / "partial_cache")
    rows = [
        {"input": f"Q{i}" if i < 8 else f"FAIL_ONCE_Q{i}", "output": "Answer", "context": ["Ctx"]}
        for i in range(10)
    ]

    # Run 1: 2 of 10 fail -> fails default max_error_rate (0.0), passes explicit 0.25
    res_1 = evaluate(
        data=rows,
        track="rag",
        metrics=["faithfulness"],
        judge_backend="test_v036_partial_fail",
        no_cache=False,
        cache_dir=cache_dir,
        on_error="record",
    )
    assert res_1.error_count == 2
    assert res_1.error_rate == 0.2
    assert res_1.passed is False
    assert len(_PartialFailJudge.calls) == 10

    res_budget = evaluate(
        data=rows,
        track="rag",
        metrics=["faithfulness"],
        judge_backend="test_v036_partial_fail",
        no_cache=False,
        cache_dir=cache_dir,
        on_error="record",
        max_error_rate=0.25,
    )
    # 8 cached hits + 2 recovered misses
    assert res_budget.error_count == 0
    assert res_budget.passed is True
    assert res_budget.cache_stats == {"hits": 8, "misses": 2}
    assert len(_PartialFailJudge.calls) == 12


def test_large_dataset_memory_bounded() -> None:
    rows = [
        {
            "input": f"Question {i}: what is the refund window?",
            "output": f"The refund window is {30 + (i % 5)} days.",
            "reference": f"The refund window is {30 + (i % 5)} days.",
        }
        for i in range(500)
    ]
    tracemalloc.start()
    try:
        res = Runner(
            EvalConfig(
                track="text_similarity",
                dataset=rows,
                adapter="static",
                metrics=["exact_match", "f1"],
                cache=False,
                save_run=False,
            )
        ).run()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(res.per_example) == 500
    assert res.error_count == 0
    assert res.aggregate()["exact_match"] == 1.0
    assert peak_bytes < 50 * 1024 * 1024
