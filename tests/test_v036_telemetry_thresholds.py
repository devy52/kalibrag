"""Tests for threshold-driven OpenInference telemetry pass/fail propagation."""

from __future__ import annotations

import json
from typing import Any

from kalibrag.api import evaluate
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import ThresholdConfig
from kalibrag.core.registry import registry
from kalibrag.core.telemetry import export_openinference_jsonl


class _TwoOfFiveJudge(BaseJudgeBackend):
    def __init__(self, model: str = "stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        return 0.40

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        return 0.40, {
            "claims": [
                {"claim": "C1", "verdict": "SUPPORTED", "evidence": "ctx"},
                {"claim": "C2", "verdict": "SUPPORTED", "evidence": "ctx"},
                {"claim": "C3", "verdict": "UNGROUNDED", "evidence": ""},
                {"claim": "C4", "verdict": "UNGROUNDED", "evidence": ""},
                {"claim": "C5", "verdict": "UNGROUNDED", "evidence": ""},
            ],
            "supported_count": 2,
            "ungrounded_count": 3,
            "contradicted_count": 0,
            "total_claims": 5,
        }


class _ThreeOfFourJudge(BaseJudgeBackend):
    def __init__(self, model: str = "stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        return 0.75

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        return 0.75, {
            "claims": [
                {"claim": "C1", "verdict": "SUPPORTED", "evidence": "ctx"},
                {"claim": "C2", "verdict": "SUPPORTED", "evidence": "ctx"},
                {"claim": "C3", "verdict": "SUPPORTED", "evidence": "ctx"},
                {"claim": "C4", "verdict": "UNGROUNDED", "evidence": ""},
            ],
            "supported_count": 3,
            "ungrounded_count": 1,
            "contradicted_count": 0,
            "total_claims": 4,
        }


class _SixTenthsGenericJudge(BaseJudgeBackend):
    def __init__(self, model: str = "stub", **kwargs: Any) -> None:
        self.model = model

    def score(self, prompt: str) -> float:
        return 0.60


registry.register_judge_backend("test_v036_two_of_five", _TwoOfFiveJudge)
registry.register_judge_backend("test_v036_three_of_four", _ThreeOfFourJudge)
registry.register_judge_backend("test_v036_generic_060", _SixTenthsGenericJudge)


def test_telemetry_propagates_high_and_low_custom_thresholds(tmp_path) -> None:
    # 1. Faithfulness score 0.40 with custom threshold min=0.30 -> eval.passed MUST be True (not 0.5 fallback)
    low_jsonl = tmp_path / "low_thresh_040.jsonl"
    res_pass = evaluate(
        data=[{"input": "Q?", "output": "Answer.", "context": ["ctx"]}],
        track="rag",
        metrics=["faithfulness"],
        judge_backend="test_v036_two_of_five",
        faithfulness_mode="proportional",
        adapter="static",
        no_cache=True,
        thresholds=[ThresholdConfig(metric="faithfulness", min=0.30)],
        telemetry_output=str(low_jsonl),
    )
    assert res_pass.scores["faithfulness"] == 0.4
    assert res_pass.passed is True
    span_pass = json.loads(low_jsonl.read_text(encoding="utf-8").strip())
    assert span_pass["attributes"]["eval.passed"] is True
    assert span_pass["attributes"]["eval.run_passed"] is True
    assert "eval.threshold_failures" not in span_pass["attributes"]

    # 2. Faithfulness score 0.75 with custom threshold min=0.90 -> eval.passed MUST be False
    high_jsonl = tmp_path / "high_thresh_075.jsonl"
    res_fail = evaluate(
        data=[{"input": "Q?", "output": "Answer.", "context": ["ctx"]}],
        track="rag",
        metrics=["faithfulness"],
        judge_backend="test_v036_three_of_four",
        faithfulness_mode="proportional",
        adapter="static",
        no_cache=True,
        thresholds=[ThresholdConfig(metric="faithfulness", min=0.90)],
        telemetry_output=str(high_jsonl),
    )
    assert res_fail.scores["faithfulness"] == 0.75
    assert res_fail.passed is False
    span_fail = json.loads(high_jsonl.read_text(encoding="utf-8").strip())
    assert span_fail["attributes"]["eval.passed"] is False
    assert span_fail["attributes"]["eval.run_passed"] is False
    assert any("faithfulness" in msg for msg in span_fail["attributes"]["eval.threshold_failures"])

    # Manual export_openinference_jsonl matches Runner hook identically
    manual_jsonl = tmp_path / "manual_high.jsonl"
    export_openinference_jsonl(res_fail, manual_jsonl)
    manual_span = json.loads(manual_jsonl.read_text(encoding="utf-8").strip())
    assert manual_span["attributes"] == span_fail["attributes"]


def test_telemetry_multiple_simultaneous_thresholds_and_non_rag_tracks(tmp_path) -> None:
    multi_jsonl = tmp_path / "multi_thresh.jsonl"
    rows = [
        {"id": "ok-row", "input": "Q1", "output": "exact", "reference": "exact"},
        {"id": "bad-row", "input": "Q2", "output": "wrong", "reference": "exact"},
    ]
    res = evaluate(
        data=rows,
        track="text_similarity",
        metrics=["exact_match", "f1"],
        adapter="static",
        no_cache=True,
        thresholds=[
            ThresholdConfig(metric="exact_match", min=0.8),
            ThresholdConfig(metric="f1", worst_case_min=0.5),
            ThresholdConfig(metric="latency_ms", max=5000.0),
        ],
        telemetry_output=str(multi_jsonl),
    )
    assert res.passed is False
    assert res.raw.evaluate_row_thresholds(res.per_example[0])[0] is True
    assert res.raw.evaluate_row_thresholds(res.per_example[1])[0] is False

    spans = [
        json.loads(line)
        for line in multi_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(spans) == 2
    assert spans[0]["attributes"]["eval.passed"] is True
    assert spans[0]["attributes"]["eval.run_passed"] is False
    assert spans[1]["attributes"]["eval.passed"] is False
    assert spans[1]["attributes"]["eval.run_passed"] is False
    failures = spans[1]["attributes"]["eval.threshold_failures"]
    assert any("exact_match" in f for f in failures)
    assert any("f1" in f for f in failures)

    # Non-RAG tracks (generic, retrieval, graph) with custom thresholds propagate eval.passed
    generic_jsonl = tmp_path / "generic_thresh.jsonl"
    res_gen = evaluate(
        data=[{"input": "Hi", "output": "Bad"}],
        track="generic",
        metrics=["quality"],
        judge_backend="test_v036_generic_060",
        adapter="static",
        no_cache=True,
        thresholds=[ThresholdConfig(metric="quality", min=0.8)],
        telemetry_output=str(generic_jsonl),
    )
    assert res_gen.passed is False
    gen_span = json.loads(generic_jsonl.read_text(encoding="utf-8").strip())
    assert gen_span["attributes"]["eval.passed"] is False
    assert gen_span["attributes"]["eval.run_passed"] is False

    retrieval_jsonl = tmp_path / "retrieval_thresh.jsonl"
    res_ret = evaluate(
        data=[
            {
                "input": "Q",
                "output": "A",
                "context": ["[chunk: d1] retrieved fact"],
                "relevant_chunks": ["d1"],
            }
        ],
        track="retrieval",
        metrics=["recall_at_k"],
        adapter="static",
        no_cache=True,
        thresholds=[ThresholdConfig(metric="recall_at_k", min=0.5)],
        telemetry_output=str(retrieval_jsonl),
    )
    assert res_ret.passed is True
    ret_span = json.loads(retrieval_jsonl.read_text(encoding="utf-8").strip())
    assert ret_span["attributes"]["eval.passed"] is True
    assert ret_span["attributes"]["eval.run_passed"] is True

    graph_jsonl = tmp_path / "graph_thresh.jsonl"
    res_graph = evaluate(
        data=[
            {
                "input": "Q",
                "output": "Alice",
                "context": ["Alice works at Acme."],
                "gold_entities": ["Alice", "Bob"],
            }
        ],
        track="graph",
        metrics=["entity_coverage"],
        adapter="static",
        no_cache=True,
        thresholds=[ThresholdConfig(metric="entity_coverage", min=0.8)],
        telemetry_output=str(graph_jsonl),
    )
    assert res_graph.passed is False
    graph_span = json.loads(graph_jsonl.read_text(encoding="utf-8").strip())
    assert graph_span["attributes"]["eval.passed"] is False
    assert graph_span["attributes"]["eval.run_passed"] is False

    # Unthresholded RAG run omits eval.passed rather than inferring from 0.5
    unthresh_jsonl = tmp_path / "unthresholded_rag.jsonl"
    res_unthresh = evaluate(
        data=[{"input": "Q", "output": "A", "context": ["A"]}],
        track="rag",
        metrics=["faithfulness"],
        judge_backend="test_v036_three_of_four",
        adapter="static",
        no_cache=True,
        telemetry_output=str(unthresh_jsonl),
    )
    assert res_unthresh.passed is True
    unthresh_span = json.loads(unthresh_jsonl.read_text(encoding="utf-8").strip())
    assert "eval.passed" not in unthresh_span["attributes"]
    assert unthresh_span["attributes"]["eval.run_passed"] is True
