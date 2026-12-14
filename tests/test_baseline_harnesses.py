"""Offline unit tests for thinking-safe baseline harnesses in ``kalibrag.evaluators.baseline_harnesses``."""

from __future__ import annotations

import concurrent.futures
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, List

import pytest

import kalibrag.evaluators.baseline_harnesses as bh
from kalibrag.evaluators.baseline_harnesses import (
    DEEPEVAL_EXTENDED_MAX_TOKENS,
    OfficialRAGCheckerAdapter,
    ThinkingSafeDeepEvalLLM,
    ZeroShotFaithfulnessAdapter,
    classify_baseline_error,
    evaluate_deepeval_thinking_safe,
    salvage_truncated_json_object,
    strip_thinking_and_fences,
)


def _fake_client_factory(handler: Callable[[str], str]) -> Callable[[], Any]:
    """Return a zero-arg OpenAI-like client factory invoking ``handler(prompt_text)``."""

    class _Completions:
        @staticmethod
        def create(**kwargs: Any) -> Any:
            messages = kwargs.get("messages") or []
            prompt = str(messages[-1].get("content", "")) if messages else ""
            reply = handler(prompt)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
            )

    class _Client:
        chat = SimpleNamespace(completions=_Completions())

        @staticmethod
        def close() -> None:
            return None

    return _Client


def _install_stub_deepeval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub DeepEval metric/test-case classes so tests run without optional deepeval installed."""

    class _StubSchema:
        def __init__(self, key: str) -> None:
            self._key = key

        def model_validate(self, data: dict[str, Any]) -> Any:
            return SimpleNamespace(**data)

    class _StubTestCase:
        def __init__(self, input: str, actual_output: str, retrieval_context: list[str]) -> None:
            self.input = input
            self.actual_output = actual_output
            self.retrieval_context = retrieval_context

    class _StubFaithfulnessMetric:
        def __init__(self, threshold: float, model: Any, include_reason: bool = False, async_mode: bool = False) -> None:
            self.threshold = threshold
            self.model = model
            self.score: float | None = None
            self.claims: list[str] = []
            self.truths: list[str] = []

        def measure(self, tc: _StubTestCase) -> float:
            truths_obj = self.model.generate(
                f'Extract list of truths from context: {tc.retrieval_context}',
                schema=_StubSchema("truths"),
            )
            claims_obj = self.model.generate(
                f'Extract claims from answer: {tc.actual_output}',
                schema=_StubSchema("claims"),
            )
            verdicts_obj = self.model.generate(
                f'Compare claims against truths for verdicts',
                schema=_StubSchema("verdicts"),
            )
            self.truths = list(getattr(truths_obj, "truths", []))
            self.claims = list(getattr(claims_obj, "claims", []))
            verdicts = list(getattr(verdicts_obj, "verdicts", []))
            if not verdicts:
                self.score = 1.0
            else:
                no_cnt = sum(1 for v in verdicts if str(v.get("verdict", "")).lower() == "no")
                self.score = (len(verdicts) - no_cnt) / len(verdicts)
            return self.score

    monkeypatch.setattr(bh, "_DEEPEVAL_AVAILABLE", True)
    monkeypatch.setattr(bh, "FaithfulnessMetric", _StubFaithfulnessMetric)
    monkeypatch.setattr(bh, "LLMTestCase", _StubTestCase)


def test_strip_thinking_and_fences_and_error_classification() -> None:
    cleaned = strip_thinking_and_fences(
        '<think>Analyzing claims.</think>\n```json\n{"ok": true}\n```'
    )
    assert cleaned == '{"ok": true}'

    with pytest.raises(ValueError, match="truncated"):
        strip_thinking_and_fences("<think>cut off mid thought")

    with pytest.raises(ValueError, match="empty"):
        strip_thinking_and_fences("   ")

    assert classify_baseline_error("Reasoning block truncated before closing </think> tag.") == "thinking_truncation"
    assert classify_baseline_error("RateLimitError: 429 too many requests") == "rate_limit"
    assert classify_baseline_error("Truncated DeepEval `claims` JSON yielded 0 complete elements") == "json_truncation"
    assert classify_baseline_error("Assistant content was empty") == "empty_output"
    assert classify_baseline_error("Connection reset by peer") == "other_error"


def test_salvage_truncated_json_object_and_fail_closed() -> None:
    salvaged_truths = salvage_truncated_json_object(
        '{"truths": ["Fact A.", "Fact B.", "Truncated fact mid string'
    )
    assert salvaged_truths == {"truths": ["Fact A.", "Fact B."]}

    salvaged_verdicts = salvage_truncated_json_object(
        '{"verdicts": [{"verdict": "yes", "reason": ""}, {"verdict": "no", "reason": "Cut off'
    )
    assert salvaged_verdicts == {"verdicts": [{"verdict": "yes", "reason": ""}]}

    with pytest.raises(ValueError, match="0 complete elements"):
        salvage_truncated_json_object('{"claims": ["Cut off on item 1')

    with pytest.raises(ValueError, match="DeepEval schema keys"):
        salvage_truncated_json_object('{"foo": ["a", "b')


def test_thinking_safe_deepeval_v1_v2_and_thread_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub_deepeval(monkeypatch)

    seen_kwargs: List[dict[str, Any]] = []

    class _Completions:
        @staticmethod
        def create(**kwargs: Any) -> Any:
            seen_kwargs.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                raise RuntimeError("Unsupported parameter: reasoning_effort")
            messages = kwargs.get("messages") or []
            prompt = str(messages[-1].get("content", "")) if messages else ""
            low = prompt.lower()
            if "list of truths" in low:
                reply = '<think>t</think>{"truths": ["Paris is in France.", "Cut off mid string'
            elif "claims" in low and "verdicts" not in low:
                reply = '<think>c</think>{"claims": ["Paris is in France."]}'
            else:
                reply = '<think>v</think>{"verdicts": [{"verdict": "yes", "reason": ""}]}'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
            )

    class _Client:
        chat = SimpleNamespace(completions=_Completions())

        @staticmethod
        def close() -> None:
            return None

    llm_v1 = ThinkingSafeDeepEvalLLM(
        model="mock-model",
        client_factory=_fake_client_factory(lambda _p: '<think>ok</think>{"truths": ["A"]}'),
    )
    assert llm_v1.adapter_version == "deepeval_thinking_safe_v1"

    llm_v2 = ThinkingSafeDeepEvalLLM(
        model="mock-thinking-model",
        max_tokens=DEEPEVAL_EXTENDED_MAX_TOKENS,
        reasoning_effort="low",
        allow_truncated_array_salvage=True,
        client_factory=_Client,
    )
    assert llm_v2.adapter_version == "deepeval_thinking_safe_v2"

    res = evaluate_deepeval_thinking_safe(
        model=llm_v2,
        question="Where is Paris?",
        output="Paris is in France.",
        retrieval_context=["Paris is in France."],
    )
    assert res["faithfulness"] == 1.0
    assert res["adapter_version"] == "deepeval_thinking_safe_v2"
    assert res["salvaged_truncated_json_calls"] == 1
    assert any("reasoning_effort" in kw for kw in seen_kwargs)
    assert any("reasoning_effort" not in kw and kw.get("max_tokens") == 16384 for kw in seen_kwargs)

    # Concurrent threads get isolated per-item call counters
    def _mock_staggered(prompt: str) -> str:
        time.sleep(0.01)
        low = prompt.lower()
        if "truths" in low:
            return '<think>t</think>{"truths": ["Rome is in Italy."]}'
        if "claims" in low and "verdicts" not in low:
            return '<think>c</think>{"claims": ["Rome is in Italy."]}'
        return '<think>v</think>{"verdicts": [{"verdict": "yes", "reason": ""}]}'

    shared_llm = ThinkingSafeDeepEvalLLM(
        model="mock-thinking-model",
        client_factory=_fake_client_factory(_mock_staggered),
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda i: evaluate_deepeval_thinking_safe(
                    model=shared_llm,
                    question=f"Q{i}?",
                    output="Rome is in Italy.",
                    retrieval_context=["Rome is in Italy."],
                ),
                range(4),
            )
        )
    assert all(r["faithfulness"] == 1.0 and r["llm_call_count"] == 3 for r in results)
    assert shared_llm.call_count == 12


def test_zeroshot_faithfulness_adapter_client_and_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    ok_adapter = ZeroShotFaithfulnessAdapter(
        raw_model="mock-thinking-model",
        client_factory=_fake_client_factory(
            lambda _p: '<think>reasoning</think>\n```json\n{"score": 0.95, "verdict": "FAITHFUL", "reason": "Grounded."}\n```'
        ),
    )
    res_ok = ok_adapter.evaluate_item("What is capital?", "Tokyo is capital.", ["Tokyo is capital."])
    assert res_ok["faithfulness"] == 0.95
    assert res_ok["verdict"] == "FAITHFUL"
    assert res_ok["llm_call_count"] == 1

    # Verify default litellm routing path when api_base and client_factory are None
    import litellm

    def _fake_litellm_completion(**kwargs: Any) -> Any:
        assert kwargs["model"] == "gpt-4o-mini"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='<think>ok</think>{"score": 0.2, "verdict": "HALLUCINATED", "reason": "Nope"}'
                    )
                )
            ]
        )

    monkeypatch.setattr(litellm, "completion", _fake_litellm_completion)
    litellm_adapter = ZeroShotFaithfulnessAdapter(raw_model="gpt-4o-mini")
    res_litellm = litellm_adapter.evaluate_item("Q?", "Bad answer.", ["Context."])
    assert res_litellm["faithfulness"] == 0.2
    assert res_litellm["verdict"] == "HALLUCINATED"

    out_of_range = ZeroShotFaithfulnessAdapter(
        raw_model="mock-thinking-model",
        client_factory=_fake_client_factory(lambda _p: '{"score": 1.5}'),
    )
    with pytest.raises(ValueError, match="bounds"):
        out_of_range.evaluate_item("Q?", "A.", ["C."])


def test_official_ragchecker_adapter_with_stub_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OfficialRAGCheckerAdapter routes prompts through `<think>` stripping."""
    seen_prompts: list[str] = []

    class _StubRetrievedDoc:
        def __init__(self, doc_id: str, text: str) -> None:
            self.doc_id = doc_id
            self.text = text

    class _StubRAGResult:
        def __init__(self, query_id: str, query: str, gt_answer: str, response: str, retrieved_context: Any) -> None:
            self.query_id = query_id
            self.query = query
            self.gt_answer = gt_answer
            self.response = response
            self.retrieved_context = retrieved_context
            self.metrics: dict[str, float] = {}
            self.response_claims: list[Any] = []

    class _StubRAGResults(list):
        pass

    class _StubRAGChecker:
        def __init__(self, custom_llm_api_func: Any, **kwargs: Any) -> None:
            self._fn = custom_llm_api_func

        def evaluate(self, rag_results: _StubRAGResults, metrics: str = "faithfulness") -> None:
            for item in rag_results:
                replies = self._fn(["### KG: extract", "Check entailment"])
                seen_prompts.extend(replies)
                item.response_claims = [replies[0]]
                item.metrics["faithfulness"] = 1.0 if "Entailment" in replies[1] else 0.0

    rc_mod = ModuleType("ragchecker")
    rc_mod.RAGChecker = _StubRAGChecker  # type: ignore[attr-defined]
    rc_mod.RAGResult = _StubRAGResult  # type: ignore[attr-defined]
    rc_mod.RAGResults = _StubRAGResults  # type: ignore[attr-defined]
    rc_container = ModuleType("ragchecker.container")
    rc_container.RetrievedDoc = _StubRetrievedDoc  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ragchecker", rc_mod)
    monkeypatch.setitem(sys.modules, "ragchecker.container", rc_container)

    def _handler(prompt: str) -> str:
        if "### KG:" in prompt:
            return '<think>t</think>("Paris", "IN", "France")'
        return "<think>c</think>1. Entailment"

    adapter = OfficialRAGCheckerAdapter(
        raw_model="mock-model",
        client_factory=_fake_client_factory(_handler),
    )
    res = adapter.evaluate_item("rc_1", "Where is Paris?", "Paris is in France.", ["Paris is in France."])
    assert res["faithfulness"] == 1.0
    assert res["claim_count"] == 1
    assert res["llm_call_count"] == 2
    assert len(seen_prompts) == 2
