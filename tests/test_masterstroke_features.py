"""Tests for Masterstroke Library Features 1-6."""

from __future__ import annotations

import asyncio

import pytest

from kalibrag.core.calibration import (
    ConformalCalibrator,
    IsotonicCalibrator,
    compute_brier_score,
    compute_ece,
)


# ---------------------------------------------------------------------------
# Feature 1: Calibration & Conformal Uncertainty
# ---------------------------------------------------------------------------


def test_brier_score_and_ece_exact_values() -> None:
    y_true = [1, 1, 0, 0]
    y_prob = [0.9, 0.8, 0.2, 0.1]
    # ((0.1^2 + 0.2^2 + 0.2^2 + 0.1^2)) / 4 = 0.025
    assert compute_brier_score(y_true, y_prob) == pytest.approx(0.025)
    # Perfect calibration case -> ECE == 0.0
    assert compute_ece([1, 0], [1.0, 0.0], n_bins=5) == 0.0
    # Overconfident miscalibrated case -> positive ECE
    assert compute_ece([0, 0, 1, 1], [0.9, 0.9, 0.9, 0.9], n_bins=10) == pytest.approx(0.4)


def test_calibration_input_validation() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_brier_score([1, 0], [0.5])
    with pytest.raises(ValueError, match="non-empty"):
        compute_ece([], [])
    with pytest.raises(ValueError, match="binary"):
        compute_brier_score([2], [0.5])
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        compute_ece([1], [1.5])
    with pytest.raises(ValueError, match="n_bins"):
        compute_ece([1], [0.5], n_bins=0)


def test_isotonic_calibrator_monotonicity_and_calibration() -> None:
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    labels = [0, 0, 1, 0, 0, 1, 1, 1, 1]
    cal = IsotonicCalibrator().fit(scores, labels)
    assert cal.is_fitted

    grid = [i / 20.0 for i in range(21)]
    preds = cal.predict_batch(grid)
    assert all(0.0 <= p <= 1.0 for p in preds)
    assert all(preds[i] <= preds[i + 1] + 1e-12 for i in range(len(preds) - 1))

    # Fitted Brier should never be worse than raw uncalibrated constant misalignment.
    cal_probs = cal.predict_batch(scores)
    assert compute_brier_score(labels, cal_probs) <= compute_brier_score(labels, scores)


def test_conformal_calibrator_finite_sample_coverage() -> None:
    # Need >= 9 calibration samples per class at alpha=0.1 so ceil((n+1)*0.9) <= n
    cal_scores = [
        0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.30, 0.36, 0.42, 0.46,
        0.54, 0.62, 0.70, 0.76, 0.80, 0.84, 0.88, 0.92, 0.95, 0.98,
    ]
    cal_labels = [0] * 10 + [1] * 10

    conf = ConformalCalibrator(alpha=0.1, class_conditional=True).fit(cal_scores, cal_labels)
    assert conf.is_fitted
    assert conf.predict_set(0.95) == {1}
    assert conf.predict_set(0.05) == {0}

    mid = conf.predict_with_uncertainty(0.50)
    assert "prediction_set" in mid
    assert isinstance(mid["is_certain"], bool)

    test_scores = [0.08, 0.20, 0.50, 0.80, 0.92]
    test_labels = [0, 0, 1, 1, 1]
    cov = conf.evaluate_coverage(test_scores, test_labels)
    assert cov["target_coverage"] == pytest.approx(0.9)
    assert cov["empirical_coverage"] >= 0.8

    marginal = ConformalCalibrator(alpha=0.2, class_conditional=False).fit(cal_scores, cal_labels)
    assert marginal.quantiles["positive"] == marginal.quantiles["negative"]

    # When (n+1)*(1-alpha) > n (e.g., n=4 at alpha=0.1), finite-sample coverage requires {0, 1}
    small_conf = ConformalCalibrator(alpha=0.1, class_conditional=True).fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert small_conf.predict_set(0.95) == {0, 1}


# ---------------------------------------------------------------------------
# Feature 2: Topological GraphRAG Metrics & Native Async Evaluators
# ---------------------------------------------------------------------------


def test_topological_graph_metrics_helpers() -> None:
    from kalibrag.evaluators.graph import (
        compute_cypher_validity,
        compute_entity_coverage,
        compute_multi_hop_path_coverage,
        compute_subgraph_connectivity,
    )

    assert compute_entity_coverage("Alice works at Acme", None) is None
    assert compute_entity_coverage("Alice works at Acme", []) is None
    assert compute_entity_coverage("Alice works at Acme", ["Alice", "Acme", "Austin"]) == pytest.approx(2 / 3, abs=1e-4)

    # Single connected triangle -> 1.0; 2 components of sizes 3 and 1 -> 0.75
    assert compute_subgraph_connectivity(
        nodes=["A", "B", "C"],
        edges=[("A", "LINKS", "B"), ("B", "LINKS", "C")],
    ) == pytest.approx(1.0)
    assert compute_subgraph_connectivity(
        nodes=["A", "B", "C", "Island"],
        edges=[("A", "LINKS", "B"), ("B", "LINKS", "C")],
    ) == pytest.approx(0.75)
    assert compute_subgraph_connectivity([], []) is None

    # Multi-hop paths
    mpc = compute_multi_hop_path_coverage(
        retrieved_edges=[("Alice", "WORKS_AT", "Acme"), ("Acme", "HQ_IN", "Austin")],
        gold_paths=[["Alice", "Acme", "Austin"], ["Alice", "MissingNode"]],
    )
    assert mpc == pytest.approx(0.5)

    # Cypher validity
    assert compute_cypher_validity(
        [
            "MATCH (p:Person {name: 'Alice'})-[:WORKS_AT]->(o:Org) RETURN p, o",
            "MATCH (p:Person RETURN p",  # Unclosed parenthesis
            "not a cypher query at all",  # No Cypher clause
            "MATCH (n:Node {name: 'unclosed}) RETURN n",  # Unclosed quote
        ]
    ) == pytest.approx(0.25)


def test_graph_and_generic_evaluators_async_parity() -> None:
    from kalibrag.evaluators.generic import GenericEvaluator
    from kalibrag.evaluators.graph import GraphEvaluator
    from kalibrag.judges.dummy_judge import DummyJudgeBackend

    judge = DummyJudgeBackend()
    graph_ev = GraphEvaluator(judge=judge)

    # Without gold_entities -> entity_coverage must be omitted
    no_gold_scores = graph_ev.evaluate(
        example_input="Where does Alice work?",
        output="Alice works at Acme Corp.",
        reference=None,
        context=["[graph] Alice works_at Acme Corp"],
        metadata={},
    )
    assert "entity_coverage" not in no_gold_scores

    meta = {
        "retrieved_subgraph": {
            "nodes": [{"id": "Alice"}, {"id": "Acme"}, {"id": "Austin"}],
            "edges": [
                {"source": "Alice", "type": "WORKS_AT", "target": "Acme"},
                {"source": "Acme", "type": "HQ_IN", "target": "Austin"},
            ],
        },
        "gold_entities": ["Alice", "Acme", "Austin"],
        "gold_paths": [["Alice", "Acme", "Austin"]],
        "cypher_queries": ["MATCH (a)-[:WORKS_AT]->(b)-[:HQ_IN]->(c) RETURN c"],
    }

    async def _run() -> None:
        sync_scores = graph_ev.evaluate("Where is Alice's employer based?", "Alice works at Acme in Austin.", None, None, meta)
        async_scores = await graph_ev.aevaluate("Where is Alice's employer based?", "Alice works at Acme in Austin.", None, None, meta)
        assert sync_scores == async_scores
        assert sync_scores["entity_coverage"] == pytest.approx(1.0)
        assert sync_scores["subgraph_connectivity"] == pytest.approx(1.0)
        assert sync_scores["multi_hop_path_coverage"] == pytest.approx(1.0)
        assert sync_scores["cypher_validity"] == pytest.approx(1.0)
        assert 0.0 <= sync_scores["community_coherence"] <= 1.0

        gen_ev = GenericEvaluator(judge=judge)
        gen_sync = gen_ev.evaluate("Hi", "Hello there!", "Hello!", None, None)
        gen_async = await gen_ev.aevaluate("Hi", "Hello there!", "Hello!", None, None)
        assert gen_sync == gen_async
        assert set(gen_async.keys()) == {"quality", "fluency"}
        assert all(0.0 <= v <= 1.0 for v in gen_async.values())

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Feature 3: RAGChecker-Style Claim Diagnostics
# ---------------------------------------------------------------------------


class _ProofJudgeStub:
    def __init__(self, proof: dict, score_map: dict[str, float] | None = None) -> None:
        self.proof = proof
        self.score_map = score_map or {}

    def score_with_proof(self, prompt: str) -> tuple[float, dict]:
        return float(self.proof.get("score", 0.5)), dict(self.proof)

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict]:
        return self.score_with_proof(prompt)

    def score(self, prompt: str) -> float:
        if "context is actually useful" in prompt.lower() or "relevant chunks" in prompt.lower():
            return self.score_map.get("context_precision", 0.9)
        if "necessary to support" in prompt.lower():
            return self.score_map.get("context_recall", 0.9)
        return self.score_map.get("default", 0.9)

    async def ascore(self, prompt: str) -> float:
        return self.score(prompt)


def test_rag_diagnostics_contradiction_ungrounded_and_failure_modes() -> None:
    from kalibrag.evaluators.rag import RagEvaluator, classify_rag_failure_mode

    # Default metrics remain unchanged for backward compatibility
    assert RagEvaluator.DEFAULT_METRICS == (
        "faithfulness",
        "context_precision",
        "answer_relevancy",
        "hallucination_rate",
    )

    assert classify_rag_failure_mode(0.2, 0.9, 0.9, contradiction_rate=0.25, ungrounded_rate=0.0) == "intrinsic_hallucination"
    assert classify_rag_failure_mode(0.8, 0.2, 0.9, contradiction_rate=0.0, ungrounded_rate=0.0) == "retrieval_failure"
    assert classify_rag_failure_mode(0.3, 0.8, 0.8, contradiction_rate=0.0, ungrounded_rate=0.5) == "extrinsic_hallucination"
    assert classify_rag_failure_mode(0.9, 0.9, 0.9, contradiction_rate=0.0, ungrounded_rate=0.0) == "healthy"

    proof = {
        "score": 0.5,
        "supported_claims": 2,
        "ungrounded_claims": 1,
        "contradicted_claims": 1,
        "claims": [
            {"claim": "Sky is blue", "verdict": "supported"},
            {"claim": "Water is wet", "verdict": "supported"},
            {"claim": "Cats fly", "verdict": "ungrounded"},
            {"claim": "Sun is cold", "verdict": "contradicted"},
        ],
    }
    judge = _ProofJudgeStub(proof)
    ev = RagEvaluator(
        judge=judge,  # type: ignore[arg-type]
        metrics=["faithfulness", "contradiction_rate", "ungrounded_rate", "context_precision", "context_recall"],
    )
    meta: dict = {}
    scores = ev.evaluate("Q?", "Sky is blue. Cats fly. Sun is cold.", "Ref", ["Sky is blue."], meta)
    assert scores["contradiction_rate"] == pytest.approx(0.25)
    assert scores["ungrounded_rate"] == pytest.approx(0.25)
    assert meta["rag_diagnostics"]["failure_mode"] == "intrinsic_hallucination"
    assert meta["rag_diagnostics"]["contradiction_rate"] == pytest.approx(0.25)
    assert meta["rag_diagnostics"]["ungrounded_rate"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Feature 4: First-Class EnsembleJudge Config & Agreement Reporting
# ---------------------------------------------------------------------------


def test_ensemble_config_wiring_and_agreement_summary(tmp_path) -> None:
    from kalibrag.api import evaluate
    from kalibrag.core.config import EvalConfig
    from kalibrag.core.dataset import EvalExample
    from kalibrag.core.runner import Runner
    from kalibrag.judges.dummy_judge import DummyJudgeBackend
    from kalibrag.judges.ensemble_judge import EnsembleJudge

    # 1. Verify ensemble_models triggers EnsembleJudge resolution & forwards parameters
    cfg = EvalConfig(
        track="generic",
        dataset=[EvalExample(id="1", input="Q", metadata={"output": "A"})],
        adapter="static",
        ensemble_models=["model-a", "model-b"],
        ensemble_aggregation="median",
        faithfulness_mode="penalized",
        hallucination_penalty=0.75,
        requests_per_minute=120.0,
        cache=False,
    )
    runner = Runner(cfg)
    _, _, judge, _, _ = runner._prepare_components()
    assert isinstance(judge, EnsembleJudge)
    assert judge.member_names == ["model-a", "model-b"]
    assert judge.aggregation == "median"
    assert judge.judge_kwargs["faithfulness_mode"] == "penalized"
    assert judge.judge_kwargs["hallucination_penalty"] == 0.75
    assert judge.judge_kwargs["requests_per_minute"] == 120.0

    # 2. Verify end-to-end EvalResult + EvaluationResult expose ensemble_agreement (no_cache=True & cached tmp_path)
    j1 = DummyJudgeBackend(model="j1")
    j2 = DummyJudgeBackend(model="j2")
    res = evaluate(
        data=[{"input": "What is Kalibrag?", "output": "An eval kit.", "context": ["Kalibrag is an eval kit."]}],
        track="generic",
        metrics=["quality"],
        judge_backend="ensemble",
        judge_config={"judges": [j1, j2], "aggregation": "majority_vote"},
        no_cache=True,
        adapter="static",
    )
    assert res.ensemble_agreement is not None
    assert res.ensemble_agreement["num_judges"] == 2
    assert res.ensemble_agreement["num_items"] == 1
    assert "pairwise_cohens_kappa" in res.ensemble_agreement
    assert res.to_dict()["ensemble_agreement"] == res.ensemble_agreement

    cached_cfg = EvalConfig(
        track="generic",
        dataset=[EvalExample(id="1", input="Q2", metadata={"precomputed_output": "A2"})],
        adapter="static",
        metrics=["quality"],
        judge_backend="ensemble",
        judge_config={"judges": [DummyJudgeBackend(model="c1"), DummyJudgeBackend(model="c2")]},
        cache=True,
        cache_dir=str(tmp_path / "cache"),
    )
    cached_res = Runner(cached_cfg).run()
    assert cached_res.ensemble_agreement is not None
    assert cached_res.ensemble_agreement["num_judges"] == 2


# ---------------------------------------------------------------------------
# Feature 5: OpenInference Telemetry Exporter & Native Pytest Plugin Helpers
# ---------------------------------------------------------------------------


def test_openinference_telemetry_export_and_runner_hook(tmp_path) -> None:
    import json

    from kalibrag.api import evaluate
    from kalibrag.core.telemetry import export_openinference_jsonl, format_openinference_span

    span = format_openinference_span(
        {
            "id": "ex-1",
            "input": "What is GraphRAG?",
            "output": "GraphRAG uses knowledge graphs.",
            "reference": "GraphRAG combines graphs and retrieval.",
            "context": ["GraphRAG uses knowledge graphs for retrieval."],
            "scores": {"faithfulness": 0.95, "latency_ms": 12.5},
            "metadata": {"rag_diagnostics": {"failure_mode": "healthy"}},
        },
        index=0,
        trace_id="0" * 32,
    )
    assert span["span_kind"] == "EVALUATOR"
    assert span["context"]["trace_id"] == "0" * 32
    assert span["attributes"]["eval.scores.faithfulness"] == 0.95
    assert span["attributes"]["eval.passed"] is True
    assert span["attributes"]["retrieval.documents"] == [
        {"document.content": "GraphRAG uses knowledge graphs for retrieval."}
    ]

    jsonl_path = tmp_path / "telemetry" / "spans.jsonl"
    res = evaluate(
        data=[{"input": "Hi", "output": "Hello there!", "context": ["Greeting context"]}],
        track="generic",
        metrics=["quality"],
        judge_backend="dummy",
        adapter="static",
        no_cache=True,
        telemetry_output=str(jsonl_path),
    )
    assert jsonl_path.exists()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["name"] == "kalibrag.evaluate_example"
    assert lines[0]["attributes"]["input.value"] == "Hi"

    manual_path = export_openinference_jsonl(res, tmp_path / "manual.jsonl")
    assert manual_path.exists()


def test_pytest_plugin_assertion_helpers() -> None:
    from kalibrag.pytest_plugin import (
        assert_faithful,
        assert_graph_grounded,
        assert_rag_quality,
    )

    good_judge = _ProofJudgeStub(
        proof={
            "score": 0.95,
            "supported_claims": 1,
            "ungrounded_claims": 0,
            "contradicted_claims": 0,
            "claims": [{"claim": "Sky is blue", "verdict": "supported"}],
        },
        score_map={"default": 0.9, "context_precision": 0.9},
    )
    scores_ok = assert_faithful(
        "What color is the sky?",
        "The sky is blue.",
        ["The sky is blue during daytime."],
        judge=good_judge,  # type: ignore[arg-type]
    )
    assert scores_ok["faithfulness"] >= 0.9

    qual_ok = assert_rag_quality(
        "What color is the sky?",
        "The sky is blue.",
        ["The sky is blue during daytime."],
        min_relevancy=0.7,
        judge=good_judge,  # type: ignore[arg-type]
    )
    assert qual_ok["faithfulness"] >= 0.9
    assert qual_ok["answer_relevancy"] >= 0.7

    bad_judge = _ProofJudgeStub(
        proof={
            "score": 0.0,
            "supported_claims": 0,
            "ungrounded_claims": 0,
            "contradicted_claims": 1,
            "claims": [{"claim": "Sky is green", "verdict": "contradicted"}],
        }
    )
    with pytest.raises(AssertionError, match="failure_mode=intrinsic_hallucination"):
        assert_faithful(
            "What color is the sky?",
            "The sky is green.",
            ["The sky is blue."],
            judge=bad_judge,  # type: ignore[arg-type]
        )

    graph_scores = assert_graph_grounded(
        question="Where does Alice work?",
        answer="Alice works at Acme in Austin.",
        metadata={
            "retrieved_subgraph": {
                "nodes": [{"id": "Alice"}, {"id": "Acme"}, {"id": "Austin"}],
                "edges": [
                    {"source": "Alice", "type": "WORKS_AT", "target": "Acme"},
                    {"source": "Acme", "type": "HQ_IN", "target": "Austin"},
                ],
            }
        },
        min_utilization=0.5,
        min_connectivity=1.0,
    )
    assert graph_scores["graph_utilization_rate"] >= 0.5
    assert graph_scores["subgraph_connectivity"] == 1.0

    with pytest.raises(AssertionError, match="Graph grounding assertion failed"):
        assert_graph_grounded(
            question="Where does Alice work?",
            answer="I do not know.",
            metadata={"graph_facts_retrieved": ["Alice WORKS_AT Acme"]},
            min_utilization=0.5,
        )


# ---------------------------------------------------------------------------
# Feature 6: PEP 561 py.typed & Public Package Exports
# ---------------------------------------------------------------------------


def test_top_level_exports_and_py_typed() -> None:
    from pathlib import Path
    import kalibrag

    assert (Path(kalibrag.__file__).parent / "py.typed").is_file()
    expected = {
        "compute_brier_score",
        "compute_ece",
        "IsotonicCalibrator",
        "ConformalCalibrator",
        "ppi_confidence_interval",
        "classify_rag_failure_mode",
        "compute_entity_coverage",
        "compute_subgraph_connectivity",
        "compute_multi_hop_path_coverage",
        "compute_cypher_validity",
        "format_openinference_span",
        "export_openinference_jsonl",
        "assert_faithful",
        "assert_rag_quality",
        "assert_graph_grounded",
    }
    assert expected.issubset(set(kalibrag.__all__))
    for name in expected:
        assert hasattr(kalibrag, name)


def test_ares_ppi_confidence_interval() -> None:
    import random
    from kalibrag.core.calibration import ppi_confidence_interval

    rng = random.Random(42)
    # Simulate a biased judge (shifts predictions down by ~0.08 relative to true binary labels)
    # when the judge is accurate on most examples except small noise.
    n_cal = 200
    n_unlabeled = 1000
    cal_true = [1 if i % 2 == 0 else 0 for i in range(n_cal)]
    cal_pred = [
        min(1.0, max(0.0, (0.95 if y == 1 else 0.21) + rng.uniform(-0.02, 0.02)))
        for y in cal_true
    ]
    unlabeled_true = [1 if (i % 2 == 0 or i % 5 == 0) else 0 for i in range(n_unlabeled)]
    true_unlabeled_mean = sum(unlabeled_true) / n_unlabeled
    unlabeled_pred = [
        min(1.0, max(0.0, (0.95 if y == 1 else 0.21) + rng.uniform(-0.02, 0.02)))
        for y in unlabeled_true
    ]

    res = ppi_confidence_interval(cal_true, cal_pred, unlabeled_pred, alpha=0.05)
    assert 0.0 <= res["ci_low"] <= res["ppi_estimate"] <= res["ci_high"] <= 1.0
    assert res["n_cal"] == float(n_cal)
    assert res["n_unlabeled"] == float(n_unlabeled)
    # PPI debiases the judge shift and shrinks half-width vs. classical cal-only estimate
    assert abs(res["ppi_estimate"] - true_unlabeled_mean) < 0.04
    assert res["ci_half_width"] < res["classical_ci_half_width"]

    with pytest.raises(ValueError, match="alpha"):
        ppi_confidence_interval(cal_true, cal_pred, unlabeled_pred, alpha=1.2)
    with pytest.raises(ValueError, match="y_unlabeled_pred"):
        ppi_confidence_interval(cal_true, cal_pred, [], alpha=0.05)
