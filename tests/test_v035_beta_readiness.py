"""Regression and readiness tests for kalibrag v0.3.5 developer preview fixes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.api import evaluate
from kalibrag.core.context import normalize_context
from kalibrag.core.dataset import EvalExample
from kalibrag.core.telemetry import format_openinference_span


@dataclass
class _LangChainDocStub:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _LlamaTextNodeStub:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id_: str = "node-1"


@dataclass
class _LlamaNodeWithScoreStub:
    node: _LlamaTextNodeStub
    score: float = 0.88


class _LlamaGetContentStub:
    def __init__(self, content: str, meta: dict[str, Any]) -> None:
        self._content = content
        self.meta = meta

    def get_content(self) -> str:
        return self._content


@dataclass
class _HaystackDocStub:
    content: str
    meta: dict[str, Any] = field(default_factory=dict)
    score: float = 0.77


def test_http_adapter_normalizes_structured_context_objects_and_preserves_metadata() -> None:
    adapter = HttpAdapter("https://example.com/rag")

    # 1. LangChain Document JSON shape
    lc_payload = {
        "answer": "Policy is 30 days.",
        "context": [
            {
                "page_content": "Refunds are accepted within 30 days.",
                "metadata": {"source": "policy.pdf", "page": 2},
            }
        ],
    }
    lc_res = adapter._parse_response(json.dumps(lc_payload).encode("utf-8"), latency_ms=5.0)
    assert lc_res.context == ["Refunds are accepted within 30 days."]
    assert lc_res.metadata == {
        "context_metadata": [{"source": "policy.pdf", "page": 2}],
    }

    # 2. LlamaIndex NodeWithScore + flat text/score JSON shapes
    li_payload = {
        "answer": "GraphRAG uses communities.",
        "contexts": [
            {
                "node": {
                    "text": "Community summaries aggregate entity graphs.",
                    "metadata": {"doc_id": "g1"},
                },
                "score": 0.91,
            },
            {"text": "Secondary passage.", "score": 0.64},
        ],
    }
    li_res = adapter._parse_response(json.dumps(li_payload).encode("utf-8"), latency_ms=4.0)
    assert li_res.context == [
        "Community summaries aggregate entity graphs.",
        "Secondary passage.",
    ]
    assert li_res.metadata == {
        "context_metadata": [
            {"doc_id": "g1", "score": 0.91},
            {"score": 0.64},
        ]
    }

    # 3. Haystack Document JSON shape + passage/chunk + single dict + documents alias
    hs_payload = {
        "response": "Haystack answer.",
        "documents": [
            {"content": "Haystack chunk 1.", "meta": {"file": "a.txt"}, "score": 0.8},
            {"passage": "Passage shape.", "id": "p-2"},
            {"chunk": "Chunk shape.", "rank": 1},
        ],
    }
    hs_res = adapter._parse_response(json.dumps(hs_payload).encode("utf-8"), latency_ms=3.0)
    assert hs_res.context == ["Haystack chunk 1.", "Passage shape.", "Chunk shape."]
    assert hs_res.metadata == {
        "context_metadata": [
            {"file": "a.txt", "score": 0.8},
            {"id": "p-2"},
            {"rank": 1},
        ]
    }

    # 4. Single-dict context payload
    single_payload = {
        "answer": "Single doc.",
        "passages": {"page_content": "Only one passage.", "metadata": {"source": "single.md"}},
    }
    single_res = adapter._parse_response(json.dumps(single_payload).encode("utf-8"), latency_ms=2.0)
    assert single_res.context == ["Only one passage."]
    assert single_res.metadata == {"context_metadata": [{"source": "single.md"}]}

    # 5. Mixed list with strings, None, dict, and arbitrary fallback dict
    mixed_payload = {
        "answer": "Mixed.",
        "context": [
            "Plain string",
            None,
            {"page_content": "", "metadata": {"empty_doc": True}},
            {"foo": "bar"},
        ],
    }
    mixed_res = adapter._parse_response(json.dumps(mixed_payload).encode("utf-8"), latency_ms=1.0)
    assert mixed_res.context == ["Plain string", "", '{"foo": "bar"}']
    assert mixed_res.metadata == {
        "context_metadata": [{}, {"empty_doc": True}, {}],
    }

    # 6. Plain string list preserves exact metadata without adding context_metadata
    plain_payload = {"answer": "OK", "context": ["doc1", "doc2"], "trace": "t1"}
    plain_res = adapter._parse_response(json.dumps(plain_payload).encode("utf-8"), latency_ms=1.0)
    assert plain_res.context == ["doc1", "doc2"]
    assert plain_res.metadata == {"trace": "t1"}


def test_python_callable_adapter_normalizes_framework_document_objects() -> None:
    def pipeline(query: str) -> dict[str, Any]:
        return {
            "answer": f"A: {query}",
            "documents": [
                _LangChainDocStub("LangChain text", {"source": "lc.pdf"}),
                _LlamaNodeWithScoreStub(_LlamaTextNodeStub("LlamaIndex node text", {"file": "li.md"}), score=0.93),
                _LlamaGetContentStub("LlamaIndex get_content text", {"origin": "gc"}),
                _HaystackDocStub("Haystack content", {"doc": "hs.txt"}, score=0.77),
            ],
            "pipeline_version": "v2",
        }

    adapter = PythonCallableAdapter(pipeline)
    res = adapter.run("test query")
    assert res.output == "A: test query"
    assert res.context == [
        "LangChain text",
        "LlamaIndex node text",
        "LlamaIndex get_content text",
        "Haystack content",
    ]
    assert res.metadata == {
        "pipeline_version": "v2",
        "context_metadata": [
            {"source": "lc.pdf"},
            {"file": "li.md", "id_": "node-1", "score": 0.93},
            {"origin": "gc"},
            {"doc": "hs.txt", "score": 0.77},
        ],
    }

    # Single duck-typed object context and explicit empty list preservation
    single_obj_adapter = PythonCallableAdapter(
        lambda q: {"output": "x", "context": _LangChainDocStub("Single doc", {"k": 1})}
    )
    single_res = single_obj_adapter.run("q")
    assert single_res.context == ["Single doc"]
    assert single_res.metadata == {"context_metadata": [{"k": 1}]}

    empty_adapter = PythonCallableAdapter(lambda q: {"output": "", "context": []})
    empty_res = empty_adapter.run("q")
    assert empty_res.output == ""
    assert empty_res.context == []
    assert empty_res.metadata == {}


def test_eval_example_normalizes_nested_and_duck_typed_contexts() -> None:
    ex = EvalExample.model_validate(
        {
            "question": "What is KalibRAG?",
            "retrieved_contexts": [
                {"node": {"text": "KalibRAG evaluates RAG pipelines.", "metadata": {"source": "readme"}}},
                _HaystackDocStub("Supports GraphRAG.", {"section": "intro"}, score=0.8),
            ],
            "answer": "An evaluation toolkit.",
        }
    )
    assert ex.context == ["KalibRAG evaluates RAG pipelines.", "Supports GraphRAG."]
    assert ex.metadata["context_metadata"] == [
        {"source": "readme"},
        {"section": "intro", "score": 0.8},
    ]

    ex_single = EvalExample.model_validate(
        {
            "input": "Q",
            "context": {"page_content": "Single dict passage.", "metadata": {"id": 9}},
        }
    )
    assert ex_single.context == ["Single dict passage."]
    assert ex_single.metadata["context_metadata"] == [{"id": 9}]

    assert normalize_context(None) == (None, [])
    assert normalize_context([]) == ([], [])
    assert normalize_context(123) == (None, [])


def test_openinference_telemetry_omits_indeterminate_passed_and_flags_errors(tmp_path) -> None:
    # 1. RAG faithfulness >= 0.5 and < 0.5, plus multi-track rag.faithfulness
    rag_pass = format_openinference_span(
        {"id": "r1", "input": "Q", "output": "A", "scores": {"faithfulness": 0.5}},
        trace_id="a" * 32,
    )
    assert rag_pass["status_code"] == "OK"
    assert rag_pass["attributes"]["eval.passed"] is True

    rag_fail = format_openinference_span(
        {"id": "r2", "input": "Q", "output": "A", "scores": {"rag.faithfulness": 0.49}},
        trace_id="a" * 32,
    )
    assert rag_fail["status_code"] == "OK"
    assert rag_fail["attributes"]["eval.passed"] is False

    # 2. Explicit metadata["eval_passed"] overrides faithfulness score
    override = format_openinference_span(
        {
            "id": "r3",
            "input": "Q",
            "output": "A",
            "scores": {"faithfulness": 1.0},
            "metadata": {"eval_passed": False},
        },
        trace_id="a" * 32,
    )
    assert override["attributes"]["eval.passed"] is False

    # 3. Generic, retrieval, and graph tracks without eval_passed omit eval.passed
    generic_zero = format_openinference_span(
        {"id": "g1", "input": "Q", "output": "bad", "scores": {"quality": 0.0}},
        trace_id="a" * 32,
    )
    assert generic_zero["status_code"] == "OK"
    assert "eval.passed" not in generic_zero["attributes"]

    generic_one = format_openinference_span(
        {"id": "g2", "input": "Q", "output": "good", "scores": {"quality": 1.0}},
        trace_id="a" * 32,
    )
    assert "eval.passed" not in generic_one["attributes"]

    retrieval_span = format_openinference_span(
        {"id": "ret1", "input": "Q", "output": "A", "scores": {"recall_at_k": 0.0}},
        trace_id="a" * 32,
    )
    assert retrieval_span["status_code"] == "OK"
    assert "eval.passed" not in retrieval_span["attributes"]

    graph_span = format_openinference_span(
        {"id": "gr1", "input": "Q", "output": "A", "scores": {"entity_coverage": 0.0}},
        trace_id="a" * 32,
    )
    assert graph_span["status_code"] == "OK"
    assert "eval.passed" not in graph_span["attributes"]

    # 4. Errored row sets status_code="ERROR", eval.error, and eval.passed=False
    err_span = format_openinference_span(
        {
            "id": "e1",
            "input": "Q",
            "output": "",
            "scores": {},
            "error": "TimeoutError: upstream timed out",
        },
        trace_id="a" * 32,
    )
    assert err_span["status_code"] == "ERROR"
    assert err_span["attributes"]["eval.error"] == "TimeoutError: upstream timed out"
    assert err_span["attributes"]["eval.passed"] is False

    # 5. Structured dict context passed directly to format_openinference_span is normalized
    doc_span = format_openinference_span(
        {
            "id": "d1",
            "input": "Q",
            "output": "A",
            "context": [{"page_content": "Extracted passage", "metadata": {"source": "kb.md"}}],
            "scores": {"faithfulness": 1.0},
        },
        trace_id="a" * 32,
    )
    assert doc_span["attributes"]["retrieval.documents"] == [
        {"document.content": "Extracted passage", "document.metadata": {"source": "kb.md"}}
    ]

    # 6. End-to-end track telemetry integration for generic, retrieval, and graph tracks
    for track, row in (
        ("generic", {"input": "Hi", "output": "Hello", "context": ["ctx"]}),
        ("retrieval", {"input": "Hi", "output": "Hello", "context": ["ctx"], "retrieved_doc_ids": ["d1"], "relevant_doc_ids": ["d2"]}),
        ("graph", {"input": "Hi", "output": "Hello", "context": ["ctx"], "retrieved_entities": ["A"], "expected_entities": ["B"]}),
    ):
        out_file = tmp_path / f"{track}.jsonl"
        evaluate(
            data=[row],
            track=track,
            judge_backend="dummy",
            adapter="static",
            no_cache=True,
            telemetry_output=str(out_file),
        )
        exported = json.loads(out_file.read_text(encoding="utf-8").strip())
        assert exported["status_code"] == "OK"
        assert "eval.passed" not in exported["attributes"]
