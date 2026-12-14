"""Regression tests for v0.3.4 security, validation, and edge-case hardening."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.api import compare, evaluate
from kalibrag.cli import main as cli_main
from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import EvalExample, to_eval_examples
from kalibrag.core.registry import registry
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import EvalResult, Runner
from kalibrag.evaluators.graph import GraphEvaluator, is_refusal_response
from kalibrag.evaluators.rag import RagEvaluator
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_run_store_blocks_path_traversal_and_unsafe_run_ids(tmp_path) -> None:
    store = RunStore(str(tmp_path / "runs"))
    cfg = EvalConfig(track="text_similarity", dataset="d.jsonl", adapter="static")
    res = EvalResult(cfg, [])

    for bad_id in ("", ".", "..", "../evil", "sub/run", r"sub\run", "bad id", "a..b"):
        with pytest.raises(ValueError, match="run_id"):
            store.save(res, run_id=bad_id)
        with pytest.raises(ValueError, match="run_id"):
            store.load(bad_id)
        with pytest.raises(ValueError, match="run_id"):
            store.delete(bad_id)


def test_eval_config_validates_modes_and_rate_limits() -> None:
    with pytest.raises(ValueError, match="faithfulness_mode"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", faithfulness_mode="invalid")

    with pytest.raises(ValueError, match="ensemble_aggregation"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", ensemble_aggregation="mode")

    with pytest.raises(ValueError, match="requests_per_minute"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", requests_per_minute=0.0)

    with pytest.raises(ValueError, match="tokens_per_minute"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", tokens_per_minute=-5.0)


def test_metric_validation_across_runner_validate_multitrack_and_custom(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds_path = tmp_path / "data.jsonl"
    ds_path.write_text(
        json.dumps({"input": "Q?", "reference": "A", "output": "A"}) + "\n",
        encoding="utf-8",
    )

    bad_cfg = EvalConfig(
        track="rag",
        dataset=str(ds_path),
        adapter="static",
        judge_backend="dummy",
        metrics=["faithfullness"],
    )
    with pytest.raises(ValueError, match="Unknown metric"):
        Runner(bad_cfg).run()

    # Multi-track subset and 'rouge' alias are accepted cleanly
    multi_cfg = EvalConfig(
        track=["rag", "text_similarity"],
        dataset=str(ds_path),
        adapter="static",
        judge_backend="dummy",
        metrics=["faithfulness", "exact_match", "rouge"],
    )
    Runner(multi_cfg)._prepare_components()

    # Custom evaluator without ALL_METRICS is never rejected
    class _CustomEval(BaseEvaluator):
        def __init__(self, judge=None, metrics=None) -> None:
            self.metrics = metrics or ["custom_metric"]

        def evaluate(self, example_input, output, reference, context, metadata=None) -> dict[str, float]:
            return {"custom_metric": 1.0}

    registry.register_evaluator("test_v034:CustomEval", _CustomEval)
    custom_cfg = EvalConfig(
        track="test_v034:CustomEval",
        dataset=str(ds_path),
        adapter="static",
        judge_backend="dummy",
        metrics=["anything_goes"],
    )
    Runner(custom_cfg)._prepare_components()

    # CLI validate rejects unknown metric typos
    yaml_path = tmp_path / "bad_metric.yaml"
    yaml_path.write_text(
        f"track: rag\ndataset: {ds_path}\nadapter: static\njudge_backend: dummy\nmetrics: [faithfullness]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["kalibrag", "validate", "--config", str(yaml_path)])
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 2
    assert "Unknown metric" in capsys.readouterr().err


def test_cli_compare_rejects_contradictory_cache_flags(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds_path = tmp_path / "data.jsonl"
    ds_path.write_text(
        json.dumps({"input": "Q?", "output": "A", "context": ["A"]}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["kalibrag", "compare", "--dataset", str(ds_path), "--cache", "--no-cache"],
    )
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 2
    assert "both --cache and --no-cache" in capsys.readouterr().err


def test_dataset_loader_edge_cases_metadata_null_labels_missing_file_and_scalars() -> None:
    # 1. metadata: null with output / extra fields must not crash
    ex_null = EvalExample.model_validate(
        {"input": "Q", "output": "A", "metadata": None, "source": "faq"}
    )
    assert ex_null.metadata["precomputed_output"] == "A"
    assert ex_null.metadata["source"] == "faq"

    # 2. Categorical 'label' stays in metadata['label'] without fabricating ground_truth_label
    ex_cat = EvalExample.model_validate({"input": "Q", "label": "billing"})
    assert ex_cat.metadata["label"] == "billing"
    assert "ground_truth_label" not in ex_cat.metadata

    # 3. Recognized faithfulness strings coerce accurately
    assert EvalExample.model_validate({"input": "Q", "is_faithful": "yes"}).metadata["ground_truth_label"] == 1
    assert EvalExample.model_validate({"input": "Q", "is_faithful": "no"}).metadata["ground_truth_label"] == 0
    assert EvalExample.model_validate({"input": "Q", "gold_label": "faithful"}).metadata["ground_truth_label"] == 1
    assert EvalExample.model_validate({"input": "Q", "gold_label": "hallucinated"}).metadata["ground_truth_label"] == 0
    with pytest.raises(ValueError, match="Invalid 'gold_label'"):
        EvalExample.model_validate({"input": "Q", "gold_label": "maybe"})

    # 4. Column-oriented dict with scalar column broadcasts without character slicing
    examples = to_eval_examples({"input": ["Q1", "Q2"], "reference": "shared"})
    assert [e.reference for e in examples] == ["shared", "shared"]

    # 5. Missing dataset path raises FileNotFoundError via evaluate()
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        evaluate("does_not_exist.jsonl", track="text_similarity")


def test_adapters_preserve_explicit_empty_output_and_context() -> None:
    http = HttpAdapter("https://example.com/api")
    parsed = http._parse_response(
        json.dumps({"answer": "", "output": "fallback", "context": []}).encode("utf-8"),
        latency_ms=1.0,
    )
    assert parsed.output == ""
    assert parsed.context == []

    callable_adapter = PythonCallableAdapter(
        lambda q: {"output": "", "answer": "fallback", "context": []}
    )
    res = callable_adapter.run("hello")
    assert res.output == ""
    assert res.context == []


def test_rag_evaluator_empty_output_and_empty_context_fail_closed_with_zero_judge_calls() -> None:
    class _FailIfCalledJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            raise AssertionError(f"Judge should not be called: {prompt[:60]}")

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            raise AssertionError(f"Judge should not be called: {prompt[:60]}")

    ev = RagEvaluator(
        judge=_FailIfCalledJudge(),
        metrics=[
            "faithfulness",
            "hallucination_rate",
            "claim_support_ratio",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ],
    )
    for bad_out in ("", "   \n  "):
        sync_scores = ev.evaluate("Q?", bad_out, reference="Ref", context=[], metadata={})
        async_scores = asyncio.run(ev.aevaluate("Q?", bad_out, reference="Ref", context=[], metadata={}))
        for scores in (sync_scores, async_scores):
            assert scores["faithfulness"] == 0.0
            assert scores["hallucination_rate"] == 1.0
            assert scores["claim_support_ratio"] == 0.0
            assert scores["answer_relevancy"] == 0.0
            assert scores["context_precision"] == 0.0
            assert scores["context_recall"] == 0.0


def test_is_refusal_response_rejects_mixed_refusal_and_substantive_claims() -> None:
    assert is_refusal_response("I don't know; the provided context does not contain this information.") is True
    assert is_refusal_response("I don't know why, but Paris is the capital of Germany.") is False
    assert is_refusal_response("I cannot answer. Paris is the capital of Germany.") is False

    graph = GraphEvaluator(judge=None, metrics=["abstained"])
    assert graph.evaluate("Where?", "I don't know why, but Paris is in Germany.", None, [], {})["abstained"] == 0.0


def test_ragas_evaluator_does_not_instantiate_async_openai_in_init() -> None:
    pytest.importorskip("ragas")
    from kalibrag.evaluators.ragas_backed import RagasEvaluator

    with patch("openai.AsyncOpenAI", side_effect=AssertionError("Should not create client in __init__")):
        ev = RagasEvaluator(metrics=["faithfulness"])
        assert ev._init_client is None


def test_litellm_judge_defaults_temperature_zero_and_strips_on_rejection() -> None:
    sync_calls: list[dict[str, Any]] = []

    def sync_completion(**kwargs: Any) -> dict[str, Any]:
        sync_calls.append(dict(kwargs))
        if "temperature" in kwargs:
            raise RuntimeError("temperature=0.0 is unsupported; only the default value 1 is supported")
        return {"choices": [{"message": {"content": '{"score": 0.85, "reasoning": "ok"}'}}]}

    async_calls: list[dict[str, Any]] = []

    async def async_completion(**kwargs: Any) -> dict[str, Any]:
        async_calls.append(dict(kwargs))
        if "temperature" in kwargs:
            raise RuntimeError("temperature is not supported for this model")
        return {"choices": [{"message": {"content": '{"score": 0.9, "reasoning": "ok"}'}}]}

    fake_litellm = SimpleNamespace(completion=sync_completion, acompletion=async_completion)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        judge = LiteLLMJudge(model="o3-mini")
        assert judge.cache_fingerprint == {}
        assert judge.score("Prompt") == 0.85
        assert asyncio.run(judge.ascore("Prompt")) == 0.9

    assert sync_calls[0]["temperature"] == 0.0
    assert "temperature" not in sync_calls[1]
    assert async_calls[0]["temperature"] == 0.0
    assert "temperature" not in async_calls[1]


def test_compare_validation_logging_and_non_openai_baseline_guard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = [{"id": "1", "input": "Q?", "output": "A.", "context": ["A."], "ground_truth_label": 1}]

    with pytest.raises(ValueError, match="Unknown comparison framework"):
        compare(ds, frameworks=["kalibrag", "raga"])

    class _PropJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = str(kwargs.get("model", ""))
            self.faithfulness_mode = str(kwargs.get("faithfulness_mode", "strict"))
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return (
                LiteLLMJudge.compute_calibrated_score(3, 1, 0, mode=self.faithfulness_mode),
                {
                    "supported_claims": 3,
                    "ungrounded_claims": 1,
                    "contradicted_claims": 0,
                    "claims": [
                        {"claim": "c1", "verdict": "SUPPORTED"},
                        {"claim": "c2", "verdict": "SUPPORTED"},
                        {"claim": "c3", "verdict": "SUPPORTED"},
                        {"claim": "c4", "verdict": "UNGROUNDED"},
                    ],
                },
            )

    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "deepeval" else object())

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _PropJudge):
        comp = compare(
            ds,
            frameworks=["kalibrag", "deepeval", "ragas"],
            judge_model="anthropic/claude-3-5-sonnet",
            faithfulness_mode="proportional",
            no_cache=True,
        )

    assert capsys.readouterr().out == ""
    assert comp.records[0]["kalibrag"]["faithfulness"] == 0.75
    assert "deepeval" not in comp.metrics
    assert "requires an OpenAI-compatible model" in comp.records[0]["ragas"]["error"]


def test_litellm_judge_default_max_tokens_and_thinking_escalation() -> None:
    from kalibrag.judges.litellm_judge import (
        DEFAULT_MAX_TOKENS,
        THINKING_ESCALATION_MAX_TOKENS,
        LiteLLMJudge,
    )

    sync_calls: list[dict[str, Any]] = []
    async_calls: list[dict[str, Any]] = []

    def sync_completion(**kwargs: Any) -> dict[str, Any]:
        sync_calls.append(dict(kwargs))
        if len(sync_calls) == 1:
            return {
                "choices": [
                    {
                        "message": {"content": None, "reasoning_content": "thinking..."},
                        "finish_reason": "length",
                    }
                ]
            }
        return {"choices": [{"message": {"content": '{"score": 0.9}'}, "finish_reason": "stop"}]}

    async def async_completion(**kwargs: Any) -> dict[str, Any]:
        async_calls.append(dict(kwargs))
        if len(async_calls) == 1:
            return {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "thinking..."},
                        "finish_reason": "length",
                    }
                ]
            }
        return {"choices": [{"message": {"content": '{"score": 0.8}'}, "finish_reason": "stop"}]}

    fake_litellm = SimpleNamespace(completion=sync_completion, acompletion=async_completion)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        judge = LiteLLMJudge(model="accounts/fireworks/models/deepseek-v4p1-flash")
        assert judge.cache_fingerprint == {}
        assert judge.score("Prompt") == 0.9
        assert asyncio.run(judge.ascore("Prompt")) == 0.8

    assert [c["max_tokens"] for c in sync_calls] == [
        DEFAULT_MAX_TOKENS,
        THINKING_ESCALATION_MAX_TOKENS,
    ]
    assert [c["max_tokens"] for c in async_calls] == [
        DEFAULT_MAX_TOKENS,
        THINKING_ESCALATION_MAX_TOKENS,
    ]


def test_litellm_judge_explicit_max_tokens_does_not_escalate() -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    calls: list[dict[str, Any]] = []

    def sync_completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(dict(kwargs))
        return {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": "still thinking..."},
                    "finish_reason": "length",
                }
            ]
        }

    fake_litellm = SimpleNamespace(completion=sync_completion)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        judge = LiteLLMJudge(model="thinking-model", max_tokens=2048, max_retries=1)
        assert judge.cache_fingerprint == {"max_tokens": 2048}
        with pytest.raises(ValueError, match="Judge response content was empty"):
            judge.score("Prompt")

    assert [c["max_tokens"] for c in calls] == [2048]


def test_litellm_judge_max_tokens_step_down_on_legacy_limit_error() -> None:
    from kalibrag.judges.litellm_judge import (
        COMPAT_FALLBACK_MAX_TOKENS,
        DEFAULT_MAX_TOKENS,
        LiteLLMJudge,
    )

    sync_calls: list[dict[str, Any]] = []
    async_calls: list[dict[str, Any]] = []

    def sync_completion(**kwargs: Any) -> dict[str, Any]:
        sync_calls.append(dict(kwargs))
        if kwargs.get("max_tokens", 0) > COMPAT_FALLBACK_MAX_TOKENS:
            raise ValueError("max_tokens must be <= 4096 for this legacy model")
        return {"choices": [{"message": {"content": '{"score": 0.75}'}, "finish_reason": "stop"}]}

    async def async_completion(**kwargs: Any) -> dict[str, Any]:
        async_calls.append(dict(kwargs))
        if kwargs.get("max_tokens", 0) > COMPAT_FALLBACK_MAX_TOKENS:
            raise ValueError("max_completion_tokens exceeds maximum limit of 4096")
        return {"choices": [{"message": {"content": '{"score": 0.65}'}, "finish_reason": "stop"}]}

    fake_litellm = SimpleNamespace(completion=sync_completion, acompletion=async_completion)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        judge = LiteLLMJudge(model="legacy-4k-model", max_retries=1)
        assert judge.score("Prompt") == 0.75
        assert asyncio.run(judge.ascore("Prompt")) == 0.65

    assert [c["max_tokens"] for c in sync_calls] == [DEFAULT_MAX_TOKENS, COMPAT_FALLBACK_MAX_TOKENS]
    assert [c["max_tokens"] for c in async_calls] == [DEFAULT_MAX_TOKENS, COMPAT_FALLBACK_MAX_TOKENS]


def test_compare_forwards_optional_max_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    ds = [{"id": "1", "input": "Q?", "output": "A.", "context": ["A."], "ground_truth_label": 1}]
    captured_kwargs: list[dict[str, Any]] = []

    class _CapturingJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_kwargs.append(dict(kwargs))
            self.model = str(kwargs.get("model", ""))
            self.faithfulness_mode = str(kwargs.get("faithfulness_mode", "strict"))
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return (1.0, {"supported_claims": 1, "ungrounded_claims": 0, "contradicted_claims": 0, "claims": []})

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _CapturingJudge):
        compare(ds, frameworks=["kalibrag"], no_cache=True)
        compare(ds, frameworks=["kalibrag"], no_cache=True, max_tokens=12000)

    assert "max_tokens" not in captured_kwargs[0]
    assert captured_kwargs[1]["max_tokens"] == 12000
