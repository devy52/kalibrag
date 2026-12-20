from __future__ import annotations

import asyncio
import json
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.adapters.static import StaticAdapter
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.registry import registry
from kalibrag.evaluators.generic import GenericEvaluator
from kalibrag.evaluators.rag import RagEvaluator
from kalibrag.judges.dummy_judge import DummyJudgeBackend


def test_static_adapter_returns_precomputed_output():
    adapter = StaticAdapter()
    result = adapter.run("input", metadata={"precomputed_output": "the answer"})
    assert result == "the answer"


def test_static_adapter_raises_without_precomputed_output():
    adapter = StaticAdapter()
    with pytest.raises(ValueError, match="precomputed_output"):
        adapter.run("input", metadata={})


def test_static_adapter_raises_with_no_metadata():
    adapter = StaticAdapter()
    with pytest.raises(ValueError, match="precomputed_output"):
        adapter.run("input", metadata=None)


def test_http_adapter_sync_and_async_and_registry() -> None:
    assert registry.resolve_adapter("http") is HttpAdapter
    with pytest.raises(ValueError, match="requires a non-empty `url`"):
        HttpAdapter(url="")

    adapter = HttpAdapter(
        url="http://localhost:8000/rag",
        include_metadata=True,
        extra_payload={"top_k": 3},
    )

    fake_body = json.dumps(
        {
            "answer": "Paris is the capital of France.",
            "context": ["Paris is in France."],
            "model": "gpt-4o-mini",
        }
    ).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.__enter__.return_value.read.return_value = fake_body

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        res = adapter.run("What is the capital of France?", metadata={"session_id": "s1"})
        assert res.output == "Paris is the capital of France."
        assert res.context == ["Paris is in France."]
        assert res.metadata == {"model": "gpt-4o-mini"}
        assert res.latency_ms is not None and res.latency_ms >= 0.0
        req_arg = mock_open.call_args[0][0]
        sent_json = json.loads(req_arg.data.decode("utf-8"))
        assert sent_json["query"] == "What is the capital of France?"
        assert sent_json["top_k"] == 3
        assert sent_json["metadata"] == {"session_id": "s1"}

        async_res = asyncio.run(adapter.arun("What is the capital of France?"))
        assert async_res.output == "Paris is the capital of France."


def sample_sync_rag_callable(query: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "answer": f"Answered: {query}",
        "context": ["retrieved chunk 1"],
        "custom_tag": (metadata or {}).get("tag", "none"),
    }


def test_python_callable_adapter_sync_async_and_import_string() -> None:
    assert registry.resolve_adapter("callable") is PythonCallableAdapter
    with pytest.raises(ValueError, match="PythonCallableAdapter requires"):
        PythonCallableAdapter(fn="invalid_not_a_module_path")

    # 1. Resolve via module:func import string
    str_adapter = PythonCallableAdapter(
        fn="tests.test_evaluators_and_adapters:sample_sync_rag_callable"
    )
    res1 = str_adapter.run("Hello?", metadata={"tag": "v1"})
    assert res1.output == "Answered: Hello?"
    assert res1.context == ["retrieved chunk 1"]
    assert res1.metadata == {"custom_tag": "v1"}

    # 2. Async coroutine callable
    async def async_pipeline(query: str) -> str:
        return f"Async: {query}"

    async_adapter = PythonCallableAdapter(fn=async_pipeline)
    res2 = async_adapter.run("ping")
    assert res2.output == "Async: ping"
    res3 = asyncio.run(async_adapter.arun("pong"))
    assert res3.output == "Async: pong"


def test_rag_evaluator_only_computes_requested_metrics():
    judge = DummyJudgeBackend()
    evaluator = RagEvaluator(judge=judge, metrics=["faithfulness"])
    scores = evaluator.evaluate(
        example_input="q", output="a", reference=None, context=["ctx"], metadata=None
    )
    assert set(scores.keys()) == {"faithfulness"}


def test_rag_evaluator_defaults_to_all_metrics():
    judge = DummyJudgeBackend()
    evaluator = RagEvaluator(judge=judge, metrics=None)
    scores = evaluator.evaluate(
        example_input="q", output="a", reference=None, context=["ctx"], metadata=None
    )
    assert set(scores.keys()) == {"faithfulness", "context_precision", "answer_relevancy", "hallucination_rate"}


def test_rag_evaluator_handles_missing_context():
    judge = DummyJudgeBackend()
    evaluator = RagEvaluator(judge=judge, metrics=["faithfulness"])
    scores = evaluator.evaluate(
        example_input="q", output="a", reference=None, context=None, metadata=None
    )
    assert "faithfulness" in scores


def test_generic_evaluator_uses_reference_when_present():
    captured_prompts = []

    class RecordingJudge(DummyJudgeBackend):
        def score(self, prompt: str) -> float:
            captured_prompts.append(prompt)
            return super().score(prompt)

    evaluator = GenericEvaluator(judge=RecordingJudge(), metrics=["quality"])
    evaluator.evaluate(
        example_input="q", output="a", reference="the reference answer", context=None, metadata=None
    )
    assert "the reference answer" in captured_prompts[0]


def test_generic_evaluator_returns_empty_when_metric_not_requested():
    evaluator = GenericEvaluator(judge=DummyJudgeBackend(), metrics=["something_else"])
    scores = evaluator.evaluate(
        example_input="q", output="a", reference=None, context=None, metadata=None
    )
    assert scores == {}


def test_rag_evaluator_last_proof_is_thread_safe():
    class _ThreadProofJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str):
            marker = prompt.split("Question:\n", 1)[1].splitlines()[0].strip()
            return 1.0, {"question_marker": marker}

    evaluator = RagEvaluator(judge=_ThreadProofJudge(), metrics=["faithfulness"])
    observed: dict[int, str] = {}

    def worker(idx: int) -> None:
        evaluator.evaluate(
            example_input=f"q_{idx}",
            output="ans",
            reference=None,
            context=["ctx"],
            metadata={},
        )
        assert evaluator.last_proof is not None
        observed[idx] = evaluator.last_proof["question_marker"]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert observed == {i: f"q_{i}" for i in range(10)}
    # Calling thread never invoked evaluate(), so thread-local last_proof must remain None (no cross-thread bleed).
    assert evaluator.last_proof is None


def test_kalibrag_package_alias_and_dataframe_latency():
    import kalibrag
    from kalibrag.api import evaluate

    res = evaluate(
        [{"input": "What is 2+2?", "output": "4", "reference": "4"}],
        track="text_similarity",
        metrics=["exact_match"],
    )
    import pathlib
    import re

    pyproject_text = (pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    assert match is not None
    assert kalibrag.__version__ == match.group(1)
    assert res.per_example[0]["scores"]["latency_ms"] is not None
    try:
        import pandas  # noqa: F401  # pyright: ignore[reportMissingImports]
        df = res.to_dataframe()
        assert df["latency_ms"].iloc[0] is not None
    except ImportError:
        pass
