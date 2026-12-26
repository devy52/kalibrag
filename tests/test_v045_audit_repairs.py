"""Regression tests for v0.4.5 full-package audit repairs (Waves 1-4)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from kalibrag import evaluate
from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.adapters.static import StaticAdapter
from kalibrag.core.context import normalize_context
from kalibrag.core.dataset import load_dataset, to_eval_examples
from kalibrag.core.telemetry import format_openinference_span
from kalibrag.evaluators.retrieval import RetrievalEvaluator


# ---------------------------------------------------------------------------
# Wave 1 — Adapters, context alignment, dataset loading
# ---------------------------------------------------------------------------


def test_w1_python_callable_unpacks_tuple_returns() -> None:
    def run_lcel(question: str):
        return "Refunds take 30 days.", ["Refunds are accepted within 30 days."]

    res = PythonCallableAdapter(run_lcel).run("What is the refund policy?")
    assert res.output == "Refunds take 30 days."
    assert res.context == ["Refunds are accepted within 30 days."]

    def run_3tuple(question: str):
        return "Answer", [{"text": "Chunk 1", "id": "c1"}], {"source": "rag"}

    res3 = PythonCallableAdapter(run_3tuple).run("Q?")
    assert res3.output == "Answer"
    assert res3.context == ["Chunk 1"]
    assert res3.metadata["source"] == "rag"
    assert res3.metadata["context_metadata"] == [{"id": "c1"}]


def test_w1_python_callable_does_not_pass_metadata_to_unrelated_default_param() -> None:
    def answer_query(question: str, top_k: int = 5) -> str:
        return f"Fetched {top_k + 1} chunks for {question}"

    res = evaluate(
        [{"input": "KalibRAG", "reference": "Fetched 6 chunks for KalibRAG"}],
        track="text_similarity",
        adapter="callable",
        adapter_config={"fn": answer_query},
        on_error="record",
    )
    assert res.passed is True
    assert res.per_example[0].get("error") is None

    def with_meta(question: str, metadata: dict | None = None) -> str:
        return f"{question}:{metadata.get('tag') if metadata else ''}"

    res2 = PythonCallableAdapter(with_meta).run("Q", {"tag": "v1"})
    assert res2.output == "Q:v1"


def test_w1_normalize_context_str_aligns_metadata_and_telemetry() -> None:
    texts, metas = normalize_context("Single passage")
    assert texts == ["Single passage"]
    assert metas == [{}]

    adapter = HttpAdapter("http://127.0.0.1:8000/ask", context_key=["summary", "citations"])
    resp = adapter._parse_response(
        json.dumps(
            {
                "answer": "Use braces.",
                "summary": "Unrelated overview string.",
                "citations": [{"excerpt": "Path params use braces.", "chunkId": "c-101"}],
            }
        ).encode(),
        latency_ms=1.0,
    )
    scores = RetrievalEvaluator(k=1).evaluate(
        "How?",
        resp.output,
        None,
        resp.context,
        {**(resp.metadata or {}), "relevant_chunks": ["c-101"]},
    )
    assert scores["precision_at_k"] == 0.0
    assert scores["mrr"] == 0.0

    span = format_openinference_span(
        {"id": "1", "input": "Q", "output": "A", "context": "Single passage"}
    )
    assert span["attributes"].get("retrieval.documents") == [
        {"document.content": "Single passage"}
    ]


def test_w1_dataframe_nan_and_csv_blank_cells(tmp_path) -> None:
    class FakeDF:
        def to_dict(self, orient: str = "records"):
            return [
                {"input": "Q1", "reference": "4", "gold_label": 1.0},
                {"input": "Q2", "reference": float("nan"), "gold_label": float("nan")},
            ]

    examples = to_eval_examples(FakeDF())
    assert examples[0].reference == "4"
    assert examples[0].metadata["ground_truth_label"] == 1
    assert examples[1].reference is None
    assert "ground_truth_label" not in examples[1].metadata

    class InvalidLabelDF:
        def to_dict(self, orient: str = "records"):
            return [{"input": "Q1", "gold_label": "maybe"}]

    with pytest.raises(ValueError, match="gold_label"):
        to_eval_examples(InvalidLabelDF())

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("id,input,context,metadata,gold_label\n,Q1,,,\n,Q2,,,\n", encoding="utf-8")
    csv_examples = load_dataset(str(csv_path))
    assert len({e.id for e in csv_examples}) == 2
    assert csv_examples[0].context is None
    assert csv_examples[0].metadata == {}


def test_w1_http_get_uses_query_params_and_validates_timeout() -> None:
    for bad_timeout in (False, True, 0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            HttpAdapter("http://127.0.0.1:8000/search", timeout=bad_timeout)

    adapter = HttpAdapter("http://127.0.0.1:8000/search", method="GET", input_key="q", timeout=5)
    resp = MagicMock()
    resp.read.return_value = b'{"answer": "ok"}'
    resp.__enter__.return_value = resp
    with patch("urllib.request.urlopen", return_value=resp) as mock_open:
        adapter.run("hello world")
        req = mock_open.call_args.args[0]
        assert req.full_url == "http://127.0.0.1:8000/search?q=hello+world"
        assert req.data is None
        assert mock_open.call_args.kwargs["timeout"] == 5.0


def test_w1_static_adapter_coerces_non_string_output() -> None:
    assert StaticAdapter().run("Year?", {"precomputed_output": 1889}) == "1889"
    assert StaticAdapter().run("Empty?", {"precomputed_output": None}) == ""
