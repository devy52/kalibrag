"""Critical edge-case tests for RAG/GraphRAG evaluators:
1. Empty or None retrieved contexts across evaluators and compare().
2. Mid-batch transient 429 rate limits, malformed JSON failures, and fail-closed gates.
3. Deterministic temperature=0.0 reproducibility and FileCache replay across repeated runs.
4. Out-of-scope abstention ("I don't know") on empty/unanswerable contexts.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import patch

import litellm
import pytest

from kalibrag.api import compare, evaluate
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.cache import CachingJudgeBackend, FileCache
from kalibrag.evaluators.graph import GraphEvaluator
from kalibrag.evaluators.rag import RagEvaluator
from kalibrag.evaluators.retrieval import RetrievalEvaluator
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_empty_and_none_contexts_do_not_crash_across_evaluators() -> None:
    class _UngroundedJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            return 0.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            assert "(no context retrieved)" in prompt
            return 0.0, {
                "score": 0.0,
                "supported_claims": 0,
                "ungrounded_claims": 1,
                "contradicted_claims": 0,
                "claims": [{"claim": "Widget-X costs $99.", "verdict": "UNGROUNDED"}],
            }

    rag = RagEvaluator(
        judge=_UngroundedJudge(),
        metrics=["faithfulness", "context_precision", "answer_relevancy", "hallucination_rate"],
    )
    for empty_ctx in (None, []):
        scores = rag.evaluate("Price?", "Widget-X costs $99.", reference=None, context=empty_ctx, metadata={})
        assert scores["faithfulness"] == 0.0
        assert scores["hallucination_rate"] == 1.0
        assert scores["context_precision"] == 0.0

    graph = GraphEvaluator(
        judge=_UngroundedJudge(),
        metrics=["graph_utilization_rate", "global_diversity", "abstained"],
    )
    g_scores = graph.evaluate("Price?", "Widget-X costs $99.", reference=None, context=None, metadata={})
    assert g_scores["abstained"] == 0.0
    assert "global_diversity" in g_scores

    ret = RetrievalEvaluator(metrics=["precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"])
    r_scores = ret.evaluate("Price?", "", reference=None, context=[], metadata={})
    assert isinstance(r_scores, dict)

    class _FakeCompareJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = "fake"
            self.faithfulness_mode = "strict"
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 0.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return 0.0, {
                "score": 0.0,
                "supported_claims": 0,
                "ungrounded_claims": 1,
                "contradicted_claims": 0,
                "claims": [{"claim": "unsupported", "verdict": "UNGROUNDED"}],
            }

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _FakeCompareJudge):
        comp = compare(
            [{"id": "e1", "input": "Q?", "output": "Fabricated fact.", "context": [], "ground_truth_label": 0}],
            frameworks=["kalibrag"],
            no_cache=True,
        )
    assert comp.metrics["kalibrag"]["evaluated"] == 1
    assert comp.metrics["kalibrag"]["accuracy"] == 1.0


def test_rate_limit_retries_and_mid_batch_malformed_json_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Transient 429 RateLimitError retries and recovers inside LiteLLMJudge
    attempts = 0

    def _flaky_completion(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise litellm.exceptions.RateLimitError(
                message="429 rate limit exceeded", llm_provider="openai", model="gpt-4o-mini"
            )
        payload = json.dumps(
            {
                "claims": [{"claim": "Water boils at 100C.", "verdict": "SUPPORTED", "evidence_quote": "100C"}],
                "score": 1.0,
                "reasoning": "Supported.",
            }
        )
        return {
            "choices": [{"message": {"content": payload}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }

    monkeypatch.setattr(litellm, "completion", _flaky_completion)
    judge = LiteLLMJudge(model="gpt-4o-mini", max_retries=2, retry_base_delay=0.0)
    score, _ = judge.score_with_proof("Prompt")
    assert attempts == 2
    assert score == 1.0

    # 2. Malformed JSON mid-batch under on_error='record' preserves completed rows while failing error gate
    def _bad_on_row_2(**kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        if "BAD_ROW" in prompt:
            return {
                "choices": [{"message": {"content": "{broken json without closing"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            }
        payload = json.dumps(
            {
                "claims": [{"claim": "OK fact.", "verdict": "SUPPORTED"}],
                "score": 1.0,
            }
        )
        return {
            "choices": [{"message": {"content": payload}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        }

    monkeypatch.setattr(litellm, "completion", _bad_on_row_2)
    rows = [
        {"id": "1", "input": "Q1", "output": "OK fact.", "context": ["OK fact."]},
        {"id": "2", "input": "Q2 BAD_ROW", "output": "Broken.", "context": ["Context."]},
    ]
    res = evaluate(
        rows,
        track="rag",
        metrics=["faithfulness"],
        judge_model="gpt-4o-mini",
        no_cache=True,
        on_error="record",
    )
    assert res.error_count == 1
    assert res.per_example[0]["scores"]["faithfulness"] == 1.0
    assert res.per_example[1]["error"] is not None
    assert res.passed is False


def test_deterministic_reproducibility_with_cache_and_zero_temperature(tmp_path) -> None:
    calls = 0

    class _CountingDeterministicJudge(BaseJudgeBackend):
        cache_fingerprint = {"temperature": 0.0}

        def score(self, prompt: str) -> float:
            nonlocal calls
            calls += 1
            return 0.9

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            nonlocal calls
            calls += 1
            return 1.0, {
                "score": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": "Paris is in France.", "verdict": "SUPPORTED"}],
            }

    cache = FileCache(str(tmp_path / "cache"))
    backend_1 = CachingJudgeBackend(_CountingDeterministicJudge(), cache, model="det-model")
    backend_2 = CachingJudgeBackend(_CountingDeterministicJudge(), cache, model="det-model")

    ev_1 = RagEvaluator(judge=backend_1, metrics=["faithfulness", "answer_relevancy"])
    ev_2 = RagEvaluator(judge=backend_2, metrics=["faithfulness", "answer_relevancy"])

    s1 = ev_1.evaluate("Where is Paris?", "Paris is in France.", None, ["Paris is in France."], {})
    s2 = ev_2.evaluate("Where is Paris?", "Paris is in France.", None, ["Paris is in France."], {})
    assert s1 == s2
    assert calls == 2  # First run evaluated 2 metrics; second run hit FileCache cleanly.


def test_out_of_scope_abstention_not_penalized_for_answer_relevancy() -> None:
    seen_prompts: list[str] = []

    class _RefusalAwareJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            seen_prompts.append(prompt)
            return 0.1  # Should not penalize empty-context abstention

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            seen_prompts.append(prompt)
            return 1.0, {
                "score": 1.0,
                "claims": [],
                "reasoning": "Explicit abstention without fabricated facts.",
            }

    rag = RagEvaluator(judge=_RefusalAwareJudge(), metrics=["faithfulness", "answer_relevancy"])
    graph = GraphEvaluator(judge=_RefusalAwareJudge(), metrics=["abstained"])

    sync_scores = rag.evaluate(
        example_input="What was the secret acquisition price?",
        output="I don't know; the provided context does not contain this information.",
        reference=None,
        context=[],
        metadata={},
    )
    async_scores = asyncio.run(
        rag.aevaluate(
            example_input="What was the secret acquisition price?",
            output="I don't know; the provided context does not contain this information.",
            reference=None,
            context=None,
            metadata={},
        )
    )
    g_scores = graph.evaluate(
        example_input="What was the secret acquisition price?",
        output="I don't know; I cannot answer from the context.",
        reference=None,
        context=[],
        metadata={},
    )

    assert sync_scores["faithfulness"] == 1.0
    assert sync_scores["answer_relevancy"] == 1.0
    assert async_scores["faithfulness"] == 1.0
    assert async_scores["answer_relevancy"] == 1.0
    assert g_scores["abstained"] == 1.0


def test_http_adapter_rejects_non_http_schemes() -> None:
    from kalibrag.adapters.http import HttpAdapter

    with pytest.raises(ValueError, match="http:// or https://"):
        HttpAdapter("file:///etc/passwd")
