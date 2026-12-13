"""Release 0.3.1 regression tests for error gates and judge usage accounting."""

from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import kalibrag  # noqa: F401 — register built-ins
from kalibrag.cli import _build_run_info, cmd_assert, cmd_run
from kalibrag.core.config import EvalConfig
from kalibrag.core.report import HTMLReporter, JSONReporter, MarkdownReporter
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import EvalResult, Runner


def _config(tmp_path, **overrides: Any) -> EvalConfig:
    values: dict[str, Any] = {
        "track": "generic",
        "dataset": [
            {"id": "first", "input": "first", "metadata": {"precomputed_output": "answer"}},
            {"id": "second", "input": "second", "metadata": {"precomputed_output": "answer"}},
        ],
        "adapter": "static",
        "metrics": ["quality"],
        "judge_backend": "litellm",
        "judge_model": "gpt-4o-mini",
        "cache": False,
        "save_run": False,
        "max_concurrency": 2,
        "reporter": "json",
        "output": str(tmp_path / "report.json"),
    }
    values.update(overrides)
    return EvalConfig(**values)


def _response(prompt_tokens: int, content: str = '{"score": 0.9}') -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 5,
            "total_tokens": prompt_tokens + 5,
        },
    }


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_judge_usage_isolated_per_example_and_aggregated(tmp_path, use_async: bool) -> None:
    def completion(**kwargs: Any) -> dict[str, Any]:
        prompt = kwargs["messages"][0]["content"]
        return _response(11 if "first" in prompt else 23)

    async def acompletion(**kwargs: Any) -> dict[str, Any]:
        return completion(**kwargs)

    def cost_per_token(*, model: str, prompt_tokens: int, completion_tokens: int):
        return prompt_tokens * 0.001, completion_tokens * 0.002

    fake_litellm = SimpleNamespace(
        completion=completion,
        acompletion=acompletion,
        cost_per_token=cost_per_token,
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        runner = Runner(_config(tmp_path))
        result = asyncio.run(runner.arun()) if use_async else runner.run()

    by_id = {row["id"]: row for row in result.per_example}
    first_usage = by_id["first"]["metadata"]["judge_usage"]
    second_usage = by_id["second"]["metadata"]["judge_usage"]
    assert first_usage["prompt_tokens"] == 11
    assert second_usage["prompt_tokens"] == 23
    assert first_usage["cost_usd"] == pytest.approx(0.021)
    assert second_usage["cost_usd"] == pytest.approx(0.033)
    assert result.judge_usage == {
        "calls": 2,
        "responses_with_usage": 2,
        "prompt_tokens": 34,
        "completion_tokens": 10,
        "total_tokens": 44,
        "cost_usd": pytest.approx(0.054),
        "unpriced_calls": 0,
        "models": ["gpt-4o-mini"],
    }
    assert "judge_usage" not in result.aggregate()

    run_info = _build_run_info(result.config, result)
    md_path = tmp_path / "usage.md"
    html_path = tmp_path / "usage.html"
    json_path = tmp_path / "usage.json"
    MarkdownReporter().render(result.per_example, str(md_path), run_info=run_info)
    HTMLReporter().render(result.per_example, str(html_path), run_info=run_info)
    JSONReporter().render(result.per_example, str(json_path), run_info=run_info)
    assert "44 token(s)" in md_path.read_text(encoding="utf-8")
    assert "$0.054000" in html_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["metadata"]["judge_usage"]

    run_id = RunStore(str(tmp_path / "runs")).save(result, run_id="usage")
    stored = RunStore(str(tmp_path / "runs")).load(run_id)
    assert stored["judge_usage"]["total_tokens"] == 44


def test_cache_hit_does_not_charge_judge_tokens_again(tmp_path) -> None:
    calls = 0

    def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _response(10)

    fake_litellm = SimpleNamespace(completion=completion)
    config = _config(
        tmp_path,
        dataset=[{"input": "only", "metadata": {"precomputed_output": "answer"}}],
        cache=True,
        cache_dir=str(tmp_path / "cache"),
        max_concurrency=1,
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        first = Runner(config).run()
        second = Runner(config).run()

    assert calls == 1
    assert first.judge_usage is not None
    assert first.judge_usage["total_tokens"] == 15
    assert second.judge_usage is None
    assert second.cache_stats == {"hits": 1, "misses": 0}
    assert "judge_usage" not in second.per_example[0]["metadata"]


def test_usage_is_kept_when_judge_payload_fails_parsing(tmp_path) -> None:
    fake_litellm = SimpleNamespace(
        completion=lambda **kwargs: _response(7, content="not a score"),
        cost_per_token=lambda **kwargs: (_ for _ in ()).throw(ValueError("unknown model")),
    )
    config = _config(
        tmp_path,
        dataset=[{"input": "broken", "metadata": {"precomputed_output": "answer"}}],
        judge_model="unknown-model",
        max_concurrency=1,
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        result = Runner(config).run()

    row = result.per_example[0]
    assert "could not be parsed" in row["error"]
    usage = row["metadata"]["judge_usage"]
    assert usage["calls"] == 1
    assert usage["total_tokens"] == 12
    assert usage["cost_usd"] is None
    assert usage["unpriced_calls"] == 1
    assert result.error_gate_failure() is not None


def test_zero_cost_from_unknown_provider_pricing_is_not_reported_as_free(tmp_path) -> None:
    """LiteLLM returns (0, 0) for catalog entries with no pricing data."""
    model = "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b"
    fake_litellm = SimpleNamespace(
        completion=lambda **kwargs: _response(10),
        cost_per_token=lambda **kwargs: (0.0, 0.0),
        model_cost={model: {"litellm_provider": "nvidia_nim"}},
    )
    config = _config(
        tmp_path,
        dataset=[{"input": "unpriced", "metadata": {"precomputed_output": "answer"}}],
        judge_model=model,
        max_concurrency=1,
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        result = Runner(config).run()

    usage = result.judge_usage
    assert usage is not None
    assert usage["cost_usd"] is None
    assert usage["unpriced_calls"] == 1


def _error_result(config: EvalConfig) -> EvalResult:
    return EvalResult(
        config,
        [
            {"id": "ok", "input": "ok", "output": "a", "scores": {"quality": 1.0}, "metadata": {}},
            {
                "id": "bad",
                "input": "bad",
                "output": "",
                "scores": {},
                "metadata": {},
                "error": "RuntimeError: provider failed",
            },
        ],
    )


def test_example_errors_fail_closed_unless_error_rate_is_explicitly_allowed(tmp_path) -> None:
    strict_config = _config(tmp_path, dataset=[], save_run=False)
    strict_result = _error_result(strict_config)
    failure = strict_result.error_gate_failure()
    assert failure is not None and "default max_error_rate" in failure
    assert strict_result.failed_thresholds() == [failure]

    tolerant_config = strict_config.model_copy(update={"max_error_rate": 0.5})
    tolerant_result = _error_result(tolerant_config)
    assert tolerant_result.error_gate_failure() is None
    assert tolerant_result.failed_thresholds() == []

    with patch("kalibrag.cli._run_from_config", return_value=(strict_config, strict_result)):
        assert cmd_assert(argparse.Namespace(config="unused")) == 1
        assert cmd_run(
            argparse.Namespace(config="unused", no_save_run=True, run_id=None)
        ) == 3
    assert (tmp_path / "report.json").exists()

    with patch("kalibrag.cli._run_from_config", return_value=(tolerant_config, tolerant_result)):
        assert cmd_assert(argparse.Namespace(config="unused")) == 0
        assert cmd_run(
            argparse.Namespace(config="unused", no_save_run=True, run_id=None)
        ) == 0
