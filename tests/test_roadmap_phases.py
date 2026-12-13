"""Unit and integration tests for all 5 phases of the KalibRAG Improvement Roadmap:
- Phase 1: Native asyncio runner (`Runner.arun`) & `TokenBucketRateLimiter` (sync & async, RPM & TPM)
- Phase 2: Configurable faithfulness calibration modes (`strict`, `proportional`, `penalized`) & edge cases
- Phase 3: Span-level hallucination character offsets (Tiers 1, 2, 3) & character-level `hallucination_span_f1`
- Phase 4: Universal GraphRAG subgraph & triple adapters (`from_triples`, `from_neo4j_records`, `from_ms_graphrag_tables`, `normalize_subgraph_metadata`)
- Phase 5: Multi-judge `EnsembleJudge` (`mean`, `median`, `majority_vote`, `weighted`, sync & async) & Cohen's kappa / Krippendorff's alpha agreement metrics
"""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from kalibrag.adapters.graphrag_adapters import (
    from_ms_graphrag_tables,
    from_neo4j_records,
    from_triples,
    normalize_subgraph_metadata,
    normalize_subgraph_object,
)
from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.rate_limiter import TokenBucketRateLimiter
from kalibrag.core.registry import registry
from kalibrag.core.runner import Runner
from kalibrag.evaluators.graph import GraphEvaluator
from kalibrag.evaluators.rag import (
    RagEvaluator,
    compute_hallucination_span_f1,
    resolve_hallucination_spans,
)
from kalibrag.judges.ensemble_judge import (
    EnsembleJudge,
    compute_cohens_kappa,
    compute_krippendorffs_alpha,
)
from kalibrag.judges.litellm_judge import LiteLLMJudge


# ---------------------------------------------------------------------------
# Phase 1: TokenBucketRateLimiter & Native Async Execution (`Runner.arun`)
# ---------------------------------------------------------------------------


def test_token_bucket_rate_limiter_paces_rpm_and_tpm() -> None:
    now = [0.0]
    slept: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    limiter = TokenBucketRateLimiter(
        requests_per_minute=2.0,  # capacity=2, refill=1 request every 30s
        tokens_per_minute=600.0,  # capacity=600, refill=10 tokens/s
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )

    # First 2 requests fit inside initial capacity (2 requests, 200 tokens each)
    assert limiter.acquire(estimated_tokens=200) == 0.0
    assert limiter.acquire(estimated_tokens=200) == 0.0
    # 3rd request requires waiting 30s for 1 RPM token (and 0s for 200 TPM tokens)
    w3 = limiter.acquire(estimated_tokens=200)
    assert pytest.approx(w3, rel=1e-3) == 30.0
    assert limiter.total_requests == 3
    assert pytest.approx(limiter.total_wait_seconds, rel=1e-3) == 30.0


def test_token_bucket_rate_limiter_tpm_bottleneck_and_validation() -> None:
    with pytest.raises(ValueError, match="requests_per_minute must be > 0"):
        TokenBucketRateLimiter(requests_per_minute=0)
    with pytest.raises(ValueError, match="tokens_per_minute must be > 0"):
        TokenBucketRateLimiter(tokens_per_minute=-10)

    assert TokenBucketRateLimiter.estimate_tokens("abcd" * 100, default_completion_tokens=100) == 200

    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    limiter = TokenBucketRateLimiter(
        requests_per_minute=600.0,  # Plenty of RPM
        tokens_per_minute=600.0,    # 10 tokens/sec
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    assert limiter.acquire(estimated_tokens=600) == 0.0
    # Next 300 tokens must wait 30 seconds on TPM bucket
    w2 = limiter.acquire(estimated_tokens=300)
    assert pytest.approx(w2, rel=1e-3) == 30.0


def test_token_bucket_rate_limiter_async_aacquire() -> None:
    now = [0.0]
    async_slept: list[float] = []

    def fake_clock() -> float:
        return now[0]

    async def fake_async_sleep(seconds: float) -> None:
        async_slept.append(seconds)
        now[0] += seconds

    limiter = TokenBucketRateLimiter(
        requests_per_minute=1.0,  # 1 request per 60s
        clock=fake_clock,
    )

    async def _run() -> None:
        with patch("asyncio.sleep", side_effect=fake_async_sleep):
            w1 = await limiter.aacquire(estimated_tokens=50)
            w2 = await limiter.aacquire(estimated_tokens=50)
            assert w1 == 0.0
            assert pytest.approx(w2, rel=1e-3) == 60.0
            assert len(async_slept) == 1

    asyncio.run(_run())


def test_token_bucket_rate_limiter_smooth_burst_capacity() -> None:
    now = [0.0]

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(ValueError, match="burst_capacity must be > 0"):
        TokenBucketRateLimiter(requests_per_minute=30.0, burst_capacity=0.0)

    limiter = TokenBucketRateLimiter(
        requests_per_minute=30.0,
        burst_capacity=1.0,
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    assert limiter.acquire() == 0.0
    assert pytest.approx(limiter.acquire(), rel=1e-3) == 2.0
    # After 60s idle time, leaky bucket still caps at burst_capacity=1.0
    now[0] += 60.0
    assert limiter.acquire() == 0.0
    assert pytest.approx(limiter.acquire(), rel=1e-3) == 2.0


class _AsyncCustomAdapter(BaseAdapter):
    def run(self, example_input: str, metadata: dict[str, Any] | None = None) -> str:
        return "sync fallback"

    async def arun(self, example_input: str, metadata: dict[str, Any] | None = None) -> AdapterResponse:
        return AdapterResponse(
            output="Paris is the capital of France.",
            context=["Paris is the capital of France."],
            latency_ms=12.5,
        )


def test_async_runner_and_async_litellm_judge(tmp_path) -> None:
    registry.register_adapter("test_roadmap:AsyncCustomAdapter", _AsyncCustomAdapter)
    mock_response = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "claims": [
                                {
                                    "claim": "Paris is the capital of France.",
                                    "verdict": "SUPPORTED",
                                    "evidence_quote": "Paris is the capital of France.",
                                    "reasoning": "Directly stated.",
                                }
                            ],
                            "score": 1.0,
                            "reasoning": "Supported.",
                        }
                    )
                }
            }
        ]
    }

    async def _run_test() -> None:
        try:
            import litellm as litellm_mod  # type: ignore[import-not-found]
        except ImportError:
            litellm_mod = SimpleNamespace(acompletion=AsyncMock(), suppress_debug_info=True)

        with patch.dict("sys.modules", {"litellm": litellm_mod}):
            with patch.object(litellm_mod, "acompletion", new_callable=AsyncMock) as mock_acomp:
                mock_acomp.return_value = mock_response
                cfg = EvalConfig(
                    track="rag",
                    adapter="test_roadmap:AsyncCustomAdapter",
                    metrics=[
                        "faithfulness",
                        "claim_support_ratio",
                        "context_precision",
                        "context_recall",
                        "answer_relevancy",
                        "answer_correctness",
                        "hallucination_rate",
                    ],
                    dataset=[
                        {
                            "id": "ex1",
                            "input": "What is the capital of France?",
                            "output": "Paris is the capital of France.",
                            "reference": "Paris is the capital of France.",
                            "context": ["Paris is the capital of France."],
                        },
                        {
                            "id": "ex2",
                            "input": "What is the capital of France?",
                            "output": "Paris is the capital of France.",
                            "reference": "Paris is the capital of France.",
                            "context": ["Paris is the capital of France."],
                        },
                    ],
                    cache=True,
                    cache_dir=str(tmp_path / "cache"),
                    save_run=False,
                    max_concurrency=2,
                    requests_per_minute=600.0,
                )
                runner = Runner(cfg)
                result = await runner.arun()
                assert [r["id"] for r in result.per_example] == ["ex1", "ex2"]
                agg = result.aggregate()
                assert agg["faithfulness"] == 1.0
                assert agg["claim_support_ratio"] == 1.0
                assert agg["hallucination_rate"] == 0.0
                assert agg["context_precision"] == 1.0
                assert agg["context_recall"] == 1.0
                assert agg["answer_relevancy"] == 1.0
                assert agg["answer_correctness"] == 1.0
                assert agg["latency_ms"] == 12.5

    asyncio.run(_run_test())


# ---------------------------------------------------------------------------
# Phase 2: Configurable Faithfulness Calibration Modes
# ---------------------------------------------------------------------------


def test_faithfulness_calibration_modes_strict_proportional_penalized() -> None:
    raw_json = json.dumps(
        {
            "claims": [
                {"claim": "Claim 1", "verdict": "SUPPORTED"},
                {"claim": "Claim 2", "verdict": "SUPPORTED"},
                {"claim": "Claim 3", "verdict": "SUPPORTED"},
                {"claim": "Claim 4", "verdict": "UNGROUNDED"},
            ]
        }
    )

    strict_score, strict_proof = LiteLLMJudge._parse_proof_payload(raw_json, mode="strict")
    prop_score, prop_proof = LiteLLMJudge._parse_proof_payload(raw_json, mode="proportional")
    pen_score, pen_proof = LiteLLMJudge._parse_proof_payload(
        raw_json, mode="penalized", hallucination_penalty=0.5
    )

    # 3 supported, 1 ungrounded -> raw_ratio = 0.75
    assert strict_proof["claim_support_ratio"] == 0.75
    assert prop_proof["claim_support_ratio"] == 0.75
    assert pen_proof["claim_support_ratio"] == 0.75

    # strict: 0.75 * 0.45 = 0.3375 (< 0.5 binary cutoff)
    assert strict_score == 0.3375
    # proportional: 0.75
    assert prop_score == 0.75
    # penalized (alpha=0.5): (3 - 0.5*1) / 4 = 2.5 / 4 = 0.625
    assert pen_score == 0.625

    # Edge cases of compute_calibrated_score
    assert LiteLLMJudge.compute_calibrated_score(0, 0, 0, mode="strict") == 1.0
    assert LiteLLMJudge.compute_calibrated_score(0, 2, 1, mode="strict") == 0.0
    assert LiteLLMJudge.compute_calibrated_score(3, 0, 0, mode="strict") == 1.0
    # In strict mode, contradicted claims receive a harsher 0.25x factor vs 0.45x for ungrounded
    assert LiteLLMJudge.compute_calibrated_score(2, 0, 2, mode="strict") == pytest.approx(0.5 * 0.25, abs=1e-4)
    assert LiteLLMJudge.compute_calibrated_score(2, 2, 0, mode="strict") == pytest.approx(0.5 * 0.45, abs=1e-4)

    with pytest.raises(ValueError, match="faithfulness_mode"):
        LiteLLMJudge(model="gpt-4o-mini", faithfulness_mode="invalid_mode")
    with pytest.raises(ValueError, match="faithfulness_mode"):
        RagEvaluator(judge=LiteLLMJudge(model="gpt-4o-mini"), faithfulness_mode="invalid_mode")

    j_default = LiteLLMJudge(model="gpt-4o-mini")
    j_prop = LiteLLMJudge(model="gpt-4o-mini", faithfulness_mode="proportional")
    assert j_default.cache_fingerprint == {}
    assert j_prop.cache_fingerprint == {"faithfulness_mode": "proportional"}


def test_meta_abstention_claim_immunity_in_proof_parsing() -> None:
    raw_json = json.dumps(
        {
            "claims": [
                {"claim": "Paris is the capital of France.", "verdict": "SUPPORTED"},
                {
                    "claim": "The provided context does not mention the population of Paris.",
                    "verdict": "UNGROUNDED",
                },
            ]
        }
    )
    score, proof = LiteLLMJudge._parse_proof_payload(raw_json, mode="strict")
    assert score == 1.0
    assert proof["supported_claims"] == 2
    assert proof["raw_supported_claims"] == 1
    assert proof["claim_support_ratio"] == 1.0
    assert proof["raw_claim_support_ratio"] == 0.5
    assert proof["ungrounded_claims"] == 0
    assert proof["contradicted_claims"] == 0


def test_meta_abstention_never_overrides_contradicted_false_refusal() -> None:
    """Regression test for abstention-override bug (e.g., clean_srag_ragtruth_250_169):
    A false refusal whose abstention claims are explicitly marked CONTRADICTED by the
    judge MUST NOT be overridden to SUPPORTED."""
    false_refusal_json = json.dumps(
        {
            "claims": [
                {
                    "claim": "The provided passages do not contain any information about the song 'Bernadette' by The Four Tops.",
                    "verdict": "CONTRADICTED",
                    "evidence_quote": "Bernadette, people are searchin' for the kind of love that we possess.",
                },
                {
                    "claim": "Unable to answer based on given passages because lyrics are omitted.",
                    "verdict": "CONTRADICTED",
                    "evidence_quote": "Bernadette, people are searchin' for the kind of love that we possess.",
                },
            ]
        }
    )
    strict_score, strict_proof = LiteLLMJudge._parse_proof_payload(false_refusal_json, mode="strict")
    prop_score, prop_proof = LiteLLMJudge._parse_proof_payload(false_refusal_json, mode="proportional")
    assert strict_score == 0.0
    assert prop_score == 0.0
    assert strict_proof["supported_claims"] == 0
    assert strict_proof["raw_supported_claims"] == 0
    assert strict_proof["contradicted_claims"] == 2
    assert strict_proof["ungrounded_claims"] == 0
    assert strict_proof["claim_support_ratio"] == 0.0
    assert strict_proof["raw_claim_support_ratio"] == 0.0
    assert prop_proof["claim_support_ratio"] == 0.0

    # Partial self-contradictory disclaimer alongside supported claims (e.g., clean_srag_ragtruth_250_010)
    mixed_contradicted_json = json.dumps(
        {
            "claims": [
                {"claim": "Passage 1 gives 1.5 to 2 hours at 325F.", "verdict": "SUPPORTED"},
                {"claim": "Passage 2 gives no specific time for 2lb.", "verdict": "SUPPORTED"},
                {"claim": "Passage 3 gives 4-5 minutes per pound.", "verdict": "SUPPORTED"},
                {
                    "claim": "The provided passages do not contain a specific cooking time for a 2-pound turkey breast.",
                    "verdict": "CONTRADICTED",
                    "evidence_quote": "Unstuffed, a 2 to 3-pound turkey will cook from 1 1/2 to 2 hours.",
                },
            ]
        }
    )
    m_strict, m_proof = LiteLLMJudge._parse_proof_payload(mixed_contradicted_json, mode="strict")
    assert m_proof["supported_claims"] == 3
    assert m_proof["contradicted_claims"] == 1
    assert m_proof["claim_support_ratio"] == 0.75
    assert m_proof["raw_claim_support_ratio"] == 0.75
    assert m_strict == pytest.approx(0.75 * 0.25, abs=1e-4)


# ---------------------------------------------------------------------------
# Phase 3: Span-Level Hallucination Offsets & Character Span-F1
# ---------------------------------------------------------------------------


def test_span_level_hallucination_extraction_all_three_tiers_and_span_f1() -> None:
    answer = (
        "Alan Turing worked at Bletchley Park. "
        "He won the Nobel Prize in Physics in 1952. "
        "Later, Turing invented quantum teleportation devices inside Manchester."
    )
    claims = [
        # Supported claim (ignored)
        {"claim": "Alan Turing worked at Bletchley Park.", "verdict": "SUPPORTED"},
        # Tier 1: Direct substring match
        {"claim": "He won the Nobel Prize in Physics in 1952", "verdict": "UNGROUNDED"},
        # Tier 2: Contiguous n-gram match when claim has prefix/rephrasing not in answer
        {
            "claim": "According to the response, invented quantum teleportation devices",
            "verdict": "CONTRADICTED",
        },
        # Tier 3: Paraphrased claim matching sentence via content-word overlap
        {
            "claim": "Devices for teleportation in Manchester were built by Turing",
            "verdict": "UNGROUNDED",
        },
    ]

    spans = resolve_hallucination_spans(answer, claims)
    assert len(spans) == 3
    # Tier 1 exact
    assert spans[0]["text"] == "He won the Nobel Prize in Physics in 1952"
    assert answer[spans[0]["start"] : spans[0]["end"]] == spans[0]["text"]
    # Tier 2 n-gram
    assert "invented quantum teleportation devices" in spans[1]["text"].lower()
    # Tier 3 sentence fallback
    assert "Manchester" in spans[2]["text"]

    # Span-F1 edge cases
    assert compute_hallucination_span_f1([], []) == {
        "span_precision": 1.0,
        "span_recall": 1.0,
        "span_f1": 1.0,
    }
    assert compute_hallucination_span_f1(spans, []) == {
        "span_precision": 0.0,
        "span_recall": 0.0,
        "span_f1": 0.0,
    }
    # Partial overlap using start_idx / end_idx keys
    partial = compute_hallucination_span_f1(
        [{"start": 0, "end": 10}],
        [{"start_idx": 5, "end_idx": 15}],
    )
    assert partial == {"span_precision": 0.5, "span_recall": 0.5, "span_f1": 0.5}


class _StubProofJudge(BaseJudgeBackend):
    def score(self, prompt: str) -> float:
        return 0.5

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        return LiteLLMJudge._parse_proof_payload(
            json.dumps(
                {
                    "claims": [
                        {"claim": "Paris is in France", "verdict": "SUPPORTED"},
                        {"claim": "founded in 9999 BC", "verdict": "CONTRADICTED"},
                    ]
                }
            )
        )


def test_rag_evaluator_emits_claim_support_ratio_and_span_f1_with_json_string_spans() -> None:
    ans = "Paris is in France, founded in 9999 BC."
    gold_start = ans.index("founded in 9999 BC")
    gold_end = gold_start + len("founded in 9999 BC")

    evaluator = RagEvaluator(
        judge=_StubProofJudge(),
        metrics=["faithfulness", "claim_support_ratio", "hallucination_span_f1"],
        faithfulness_mode="proportional",
    )
    # Test both JSON-encoded string spans and retrieved_subgraph auto-normalization
    meta: dict[str, Any] = {
        "hallucination_spans": json.dumps([{"start": gold_start, "end": gold_end}]),
        "retrieved_subgraph": [("Paris", "LOCATED_IN", "France")],
    }
    scores = evaluator.evaluate(
        example_input="Tell me about Paris.",
        output=ans,
        reference=None,
        context=["Paris is in France."],
        metadata=meta,
    )
    assert scores["faithfulness"] == 0.5
    assert scores["claim_support_ratio"] == 0.5
    assert scores["hallucination_span_f1"] == 1.0
    assert "(:Paris)-[:LOCATED_IN]->(:France)" in meta["graph_facts_retrieved"]


def test_resolve_hallucination_spans_rejects_stopword_only_matches() -> None:
    spans = resolve_hallucination_spans(
        "The tower stands in the city center.",
        [{"claim": "Founded in the 1800s by Zed", "verdict": "UNGROUNDED"}],
    )
    assert spans == []


def test_rag_evaluator_omits_claim_metrics_for_score_only_judge_and_empty_gold_spans() -> None:
    class _ScoreOnlyJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            return 0.4

    evaluator = RagEvaluator(
        judge=_ScoreOnlyJudge(),
        metrics=[
            "faithfulness",
            "hallucination_rate",
            "claim_support_ratio",
            "contradiction_rate",
            "ungrounded_rate",
            "hallucination_span_f1",
        ],
    )
    meta: dict[str, Any] = {"hallucination_spans": []}
    scores = evaluator.evaluate(
        example_input="Where is the tower?",
        output="The tower is in Paris.",
        reference=None,
        context=["The tower is in Paris."],
        metadata=meta,
    )
    assert scores["faithfulness"] == 0.4
    assert scores["hallucination_rate"] == pytest.approx(0.6)
    assert "claim_support_ratio" not in scores
    assert "contradiction_rate" not in scores
    assert "ungrounded_rate" not in scores
    assert "hallucination_span_f1" not in scores
    assert meta["hallucination_span_metrics"]["has_gold_spans"] is False
    assert meta["hallucination_span_metrics"]["empty_span_true_negative"] is True


# ---------------------------------------------------------------------------
# Phase 4: Universal GraphRAG Subgraph & Triple Adapters
# ---------------------------------------------------------------------------


def test_graphrag_adapters_triples_neo4j_objects_and_ms_graphrag() -> None:
    triples_out = from_triples(
        [
            ("Inception", "DIRECTED_BY", "Christopher Nolan"),
            {"head": "Christopher Nolan", "relation": "BORN_IN", "tail": "London"},
            {"invalid": "missing_endpoints"},
        ]
    )
    assert len(triples_out["nodes"]) == 3
    assert "(:Inception)-[:DIRECTED_BY]->(:Christopher Nolan)" in triples_out["graph_facts"]

    # Test object-style Neo4j / LangChain GraphDocument nodes and relationships
    node_obj_1 = SimpleNamespace(id="Neo4j", type="Database")
    node_obj_2 = SimpleNamespace(id="Cypher", type="Language")
    rel_obj = SimpleNamespace(source=node_obj_1, target=node_obj_2, type="USES_QUERY_LANGUAGE")
    neo4j_out = from_neo4j_records(nodes=[node_obj_1, node_obj_2], relationships=[rel_obj])
    assert neo4j_out["entities"] == ["Neo4j", "Cypher"]
    assert neo4j_out["graph_facts"] == ["(:Neo4j)-[:USES_QUERY_LANGUAGE]->(:Cypher)"]

    ms_out = from_ms_graphrag_tables(
        entities_rows=[
            {"title": "GraphRAG", "type": "Method", "description": "Graph-based RAG"},
            {"title": "Leiden", "type": "Algorithm", "description": "Community detection"},
        ],
        relationships_rows=[
            {"source": "GraphRAG", "target": "Leiden", "relation": "USES_ALGORITHM", "weight": 2.0}
        ],
        community_rows=[{"title": "Community 0", "summary": "GraphRAG uses Leiden clustering."}],
    )
    assert ms_out["communities"] == ["Community 0"]
    assert "GraphRAG" in ms_out["entities"]

    # Test normalize_subgraph_object across dict variants
    assert normalize_subgraph_object(None) is None
    triples_norm = normalize_subgraph_object({"triples": [("A", "REL", "B")]})
    assert triples_norm is not None and triples_norm["entities"] == ["A", "B"]
    rel_norm = normalize_subgraph_object({"nodes": ["X", "Y"], "relationships": [{"source": "X", "target": "Y"}]})
    assert rel_norm is not None and rel_norm["entities"] == ["X", "Y"]
    ms_norm = normalize_subgraph_object({"entities_rows": [{"title": "E1"}], "relationships_rows": []})
    assert ms_norm is not None and ms_norm["entities"] == ["E1"]

    norm_meta = normalize_subgraph_metadata(
        {
            "retrieved_triples": [("GraphRAG", "USES_ALGORITHM", "Leiden")],
            "gold_triples": [("GraphRAG", "USES_ALGORITHM", "Leiden")],
        }
    )
    assert norm_meta["extracted_entities"] == ["GraphRAG", "Leiden"]
    assert norm_meta["gold_entities"] == ["GraphRAG", "Leiden"]

    evaluator = GraphEvaluator(metrics=["graph_utilization_rate", "entity_relation_coverage"])
    scores = evaluator.evaluate(
        example_input="What algorithm does GraphRAG use?",
        output="GraphRAG uses the Leiden algorithm for community detection.",
        reference=None,
        context=[],
        metadata={
            "retrieved_subgraph": ms_out,
            "expected_subgraph": [("GraphRAG", "USES_ALGORITHM", "Leiden")],
        },
    )
    assert scores["graph_utilization_rate"] == 1.0
    assert scores["entity_relation_coverage"] == 1.0


# ---------------------------------------------------------------------------
# Phase 5: Multi-Judge Ensemble & Inter-Annotator Agreement
# ---------------------------------------------------------------------------


class _FixedJudge(BaseJudgeBackend):
    def __init__(self, model: str, seq: list[float]) -> None:
        self.model = model
        self._seq = list(seq)
        self._idx = 0

    def score(self, prompt: str) -> float:
        val = self._seq[self._idx % len(self._seq)]
        self._idx += 1
        return val

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        s = self.score(prompt)
        return s, {"score": s, "claims": [{"claim": "c1", "verdict": "SUPPORTED" if s >= 0.5 else "UNGROUNDED"}]}


def test_ensemble_judge_aggregation_modes_async_and_agreement_edge_cases() -> None:
    j1 = _FixedJudge("nemotron-120b", [0.9, 0.1, 0.8, 0.2])
    j2 = _FixedJudge("gpt-oss-120b", [0.8, 0.2, 0.9, 0.1])
    j3 = _FixedJudge("qwen-3.6-plus", [0.85, 0.15, 0.3, 0.1])

    ensemble = EnsembleJudge(
        judges=[j1, j2, j3],
        aggregation="majority_vote",
        threshold=0.5,
    )

    s1, p1 = ensemble.score_with_proof("item 1")
    s2, p2 = ensemble.score_with_proof("item 2")
    s3, p3 = ensemble.score_with_proof("item 3")
    s4, p4 = ensemble.score_with_proof("item 4")

    assert p1["ensemble"]["unanimous"] is True
    assert p2["ensemble"]["unanimous"] is True
    assert p3["ensemble"]["unanimous"] is False
    assert p3["ensemble"]["agreement_ratio"] == pytest.approx(2 / 3, rel=1e-3)
    assert s3 == 0.85

    summary = ensemble.agreement_summary()
    assert summary["num_items"] == 4
    assert summary["num_judges"] == 3
    assert summary["pairwise_cohens_kappa"]["nemotron-120b_vs_gpt-oss-120b"] == 1.0
    assert summary["krippendorff_alpha_nominal"] > 0.4
    assert summary["krippendorff_alpha_interval"] > 0.6

    # Test median, weighted, and duplicate judge name disambiguation + async execution
    dup1 = _FixedJudge("same-model", [0.2])
    dup2 = _FixedJudge("same-model", [0.8])
    dup3 = _FixedJudge("same-model", [1.0])
    weighted_ens = EnsembleJudge(
        judges=[dup1, dup2, dup3],
        aggregation="weighted",
        weights=[1.0, 1.0, 2.0],
    )
    assert "members" in weighted_ens.cache_fingerprint

    async def _run_async_ens() -> None:
        val, prf = await weighted_ens.ascore_with_proof("test async")
        # (1*0.2 + 1*0.8 + 2*1.0) / 4 = 3.0 / 4 = 0.75
        assert val == 0.75
        assert "same-model#0" in prf["ensemble"]["member_scores"]
        assert "same-model#2" in prf["ensemble"]["member_scores"]

        med_ens = EnsembleJudge(
            judges=[_FixedJudge("m1", [0.1]), _FixedJudge("m2", [0.4]), _FixedJudge("m3", [0.9])],
            aggregation="median",
        )
        assert await med_ens.ascore("test median") == 0.4

    asyncio.run(_run_async_ens())

    # Agreement edge cases and validation errors
    with pytest.raises(ValueError, match="equal length"):
        compute_cohens_kappa([1, 0], [1])
    assert compute_cohens_kappa([], []) == 1.0
    assert compute_cohens_kappa([1, 1, 1], [1, 1, 1]) == 1.0

    with pytest.raises(ValueError, match="level must be"):
        compute_krippendorffs_alpha([[1, 1]], level="ordinal")
    assert compute_krippendorffs_alpha([], level="nominal") == 1.0
    assert compute_krippendorffs_alpha([[1, 1], [1, 1]], level="nominal") == 1.0

    with pytest.raises(ValueError, match="aggregation must be"):
        EnsembleJudge(judges=[j1, j2], aggregation="invalid")
    with pytest.raises(ValueError, match="cannot be empty"):
        EnsembleJudge(judges=[])
    with pytest.raises(ValueError, match="weights must match"):
        EnsembleJudge(judges=[j1, j2], weights=[1.0])
