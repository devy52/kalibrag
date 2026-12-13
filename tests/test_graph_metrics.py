"""
Unit tests validating GraphRAG-specific evaluation dimensions in kalibrag.

Metrics verified:
1. Layer 1 (Indexing):
   - entity_relation_coverage: Triplet and entity recall against gold reference
   - community_coherence: Faithfulness of community summaries to member data
2. Layer 2 (Search):
   - graph_utilization_rate: Traversal efficiency (used vs retrieved graph facts)
3. Layer 3 (Generation):
   - global_diversity: Thematic breadth and non-repetition on global queries
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.runner import Runner
from kalibrag.evaluators.graph import (
    GraphEvaluator,
    compute_entity_relation_coverage_sets,
    compute_graph_utilization_rate,
    compute_lexical_diversity,
    compute_thematic_coverage,
)


class MockJudge(BaseJudgeBackend):
    def __init__(self, score_val: float = 0.95) -> None:
        self.score_val = score_val

    def score(self, prompt: str) -> float:
        return self.score_val


class MockGraphAdapter(BaseAdapter):
    def run(self, example_input: str, metadata: dict | None = None) -> AdapterResponse:
        return AdapterResponse(
            output="Hierarchical Navigable Small World (HNSW) graphs and Vector Quantization enable sub-millisecond retrieval.",
            context=[
                "[graph] (:Paper {id: '2301.001'})-[:USES_METHOD]->(:Method {name: 'HNSW'})",
                "[graph] (:Paper {id: '2301.001'})-[:EVALUATED_ON]->(:Dataset {name: 'Sift1M'})",
                "[retrieved] Vector search indexes enable scalable semantic matching.",
            ],
            latency_ms=12.5,
            metadata={
                "graph_facts_retrieved": [
                    "(:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})",
                    "(:Paper)-[:EVALUATED_ON]->(:Dataset {name: 'Sift1M'})",
                ],
                "graph_facts_used": [
                    "(:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})",
                ],
                "expected_themes": ["HNSW", "Vector Quantization", "Graph Indexing"],
                "community_summary": "Vector and graph indexing techniques improve search throughput.",
                "community_chunks": ["Chunk 1: HNSW graphs.", "Chunk 2: Vector quantization."],
                "gold_entities": ["HNSW", "Sift1M"],
                "extracted_entities": ["HNSW"],
                "gold_relations": [("Paper", "USES_METHOD", "HNSW")],
                "extracted_relations": [("Paper", "USES_METHOD", "HNSW")],
                "model": "gpt-4o-mini",
                "prompt_tokens": 100,
                "completion_tokens": 50,
            },
        )


def test_graph_utilization_rate_calculation():
    # 1. Explicit used vs retrieved
    rate = compute_graph_utilization_rate(
        output="Arbitrary answer text",
        graph_facts_retrieved=["fact1", "fact2", "fact3", "fact4"],
        graph_facts_used=["fact1", "fact2"],
    )
    assert rate == 0.50

    # 2. Statement matching heuristic when explicit used is not given
    retrieved = [
        "(:Paper {id: 'P1'})-[:USES_METHOD]->(:Method {name: 'HNSW'})",
        "(:Paper {id: 'P1'})-[:USES_METHOD]->(:Method {name: 'BM25'})",
    ]
    rate_matched = compute_graph_utilization_rate(
        output="The authors evaluate HNSW for graph-based retrieval.",
        graph_facts_retrieved=retrieved,
    )
    # HNSW matches, BM25 does not -> 1 / 2 = 0.5
    assert rate_matched == 0.50

    # 3. Empty retrieved facts -> None (omitted)
    assert compute_graph_utilization_rate(output="Test", graph_facts_retrieved=[]) is None


def test_global_diversity_and_thematic_coverage():
    # Repetitive text has low diversity
    repetitive = "rag rag rag rag rag rag is is is good good good"
    diverse = "Knowledge graphs capture topological relations between scholarly citations, datasets, and benchmark baselines."

    div_rep = compute_lexical_diversity(repetitive)
    div_good = compute_lexical_diversity(diverse)
    assert div_good > div_rep

    # Thematic coverage
    themes = ["citation", "benchmark", "quantization"]
    cov = compute_thematic_coverage(diverse, themes)
    # "citation" and "benchmark" appear in `diverse`, "quantization" does not -> 2/3 = 0.6667
    assert cov == pytest.approx(0.6667, abs=0.01)


def test_entity_relation_coverage_sets():
    gold_ent = ["Neo4j", "pgvector", "FastAPI"]
    ext_ent = ["Neo4j", "FastAPI"]  # 2/3 = 0.6667

    gold_rel = [("System", "USES", "Neo4j"), ("System", "USES", "pgvector")]
    ext_rel = [("System", "USES", "Neo4j")]  # 1/2 = 0.50

    coverage = compute_entity_relation_coverage_sets(
        extracted_entities=ext_ent,
        gold_entities=gold_ent,
        extracted_relations=ext_rel,
        gold_relations=gold_rel,
    )
    # (2/3 + 1/2) / 2 = 0.5833
    assert coverage == pytest.approx(0.5833, abs=0.01)


def test_graph_evaluator_direct_evaluation():
    judge = MockJudge(score_val=0.92)
    evaluator = GraphEvaluator(judge=judge)

    scores = evaluator.evaluate(
        example_input="What indexing techniques are used?",
        output="The system relies on HNSW graphs for fast approximate nearest neighbor search.",
        reference="The system combines HNSW graphs and Vector Quantization.",
        context=[
            "[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})",
            "[graph] (:Paper)-[:EVALUATED_ON]->(:Dataset {name: 'Sift1M'})",
        ],
        metadata={
            "graph_facts_retrieved": [
                "(:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})",
                "(:Paper)-[:EVALUATED_ON]->(:Dataset {name: 'Sift1M'})",
            ],
            "graph_facts_used": [
                "(:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})",
            ],
            "expected_themes": ["HNSW", "ANN Search"],
            "community_summary": "Graph indexing via HNSW.",
            "community_chunks": ["Chunk on HNSW."],
            "gold_entities": ["HNSW"],
            "extracted_entities": ["HNSW"],
        },
    )

    assert "graph_utilization_rate" in scores
    assert scores["graph_utilization_rate"] == 0.50
    assert "global_diversity" in scores
    assert scores["global_diversity"] > 0.50
    assert "community_coherence" in scores
    assert scores["community_coherence"] == 0.92
    assert "entity_relation_coverage" in scores
    assert scores["entity_relation_coverage"] == 1.0


def test_runner_with_graph_track(tmp_path):
    from kalibrag.core.registry import registry

    registry.register_adapter("test_graph:MockGraphAdapter", MockGraphAdapter)

    dataset_path = tmp_path / "graph_dataset.jsonl"
    example = {
        "input": "What vector indexing methods are used?",
        "reference": "HNSW and Vector Quantization.",
        "context": ["[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})"],
        "metadata": {
            "expected_themes": ["HNSW", "Vector Quantization"],
            "gold_entities": ["HNSW", "Sift1M"],
            "extracted_entities": ["HNSW"],
        },
    }
    dataset_path.write_text(json.dumps(example) + "\n", encoding="utf-8")

    config = EvalConfig(
        track="graph",
        dataset=str(dataset_path),
        adapter="test_graph:MockGraphAdapter",
        judge_backend="dummy",
        judge_model="dummy",
        metrics=[
            "graph_utilization_rate",
            "community_coherence",
            "global_diversity",
            "entity_relation_coverage",
        ],
    )

    runner = Runner(config)
    result = runner.run()
    agg = result.aggregate()

    assert "graph_utilization_rate" in agg
    assert "community_coherence" in agg
    assert "global_diversity" in agg
    assert "entity_relation_coverage" in agg
    assert "latency_ms" in agg
    assert "cost" in agg


def test_graph_evaluator_omits_missing_data_metrics():
    # 1. No judge -> community_coherence omitted
    evaluator_no_judge = GraphEvaluator(judge=None)
    scores = evaluator_no_judge.evaluate(
        example_input="What vector indexing methods are used?",
        output="The system relies on HNSW.",
        reference=None,
        context=["[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})"],
        metadata={},
    )
    assert "community_coherence" not in scores
    # No gold data AND no reference -> entity_relation_coverage omitted
    assert "entity_relation_coverage" not in scores

    # 2. Judge present, but no gold data AND no reference -> entity_relation_coverage omitted
    judge = MockJudge(score_val=0.9)
    evaluator_with_judge = GraphEvaluator(judge=judge)
    scores_with_judge = evaluator_with_judge.evaluate(
        example_input="What vector indexing methods are used?",
        output="The system relies on HNSW.",
        reference=None,
        context=["[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})"],
        metadata={"community_summary": "HNSW graph summary"},
    )
    assert "community_coherence" in scores_with_judge
    assert "entity_relation_coverage" not in scores_with_judge


def test_runner_aggregate_omits_entity_relation_coverage_without_gold_data(tmp_path):
    from kalibrag.core.registry import registry

    class PlainGraphAdapter(BaseAdapter):
        def run(self, example_input: str, metadata: dict | None = None) -> AdapterResponse:
            return AdapterResponse(
                output="HNSW is used.",
                context=["[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})"],
            )

    registry.register_adapter("test_graph:PlainGraphAdapter", PlainGraphAdapter)

    dataset_path = tmp_path / "graph_dataset_no_gold.jsonl"
    example = {
        "input": "What vector indexing methods are used?",
        # no reference, no gold_entities, no gold_relations
        "context": ["[graph] (:Paper)-[:USES_METHOD]->(:Method {name: 'HNSW'})"],
        "metadata": {
            "expected_themes": ["HNSW"],
        },
    }
    dataset_path.write_text(json.dumps(example) + "\n", encoding="utf-8")

    config = EvalConfig(
        track="graph",
        dataset=str(dataset_path),
        adapter="test_graph:PlainGraphAdapter",
        judge_backend="dummy",
        judge_model="dummy",
        metrics=[
            "graph_utilization_rate",
            "community_coherence",
            "global_diversity",
            "entity_relation_coverage",
        ],
    )

    runner = Runner(config)
    result = runner.run()
    agg = result.aggregate()

    assert "entity_relation_coverage" not in agg
    assert "graph_utilization_rate" in agg
    assert "global_diversity" in agg


def test_graph_evaluator_configurable_context_markers():
    evaluator = GraphEvaluator(
        judge=None,
        graph_fact_prefix="<kg>",
        community_report_prefix="[CommunityReport]",
    )
    scores = evaluator.evaluate(
        example_input="What is used?",
        output="HNSW is used.",
        reference=None,
        context=[
            "<kg> (:Paper)-[:USES]->(:Method {name: 'HNSW'})",
            "[CommunityReport] Cluster report details.",
        ],
        metadata={},
    )
    assert "graph_utilization_rate" in scores
    assert scores["graph_utilization_rate"] == 1.0


def test_graph_utilization_pure_refusal_omitted_and_abstained():
    evaluator = GraphEvaluator(judge=None)
    output = "Based on the provided context, there is insufficient evidence to determine the method."
    retrieved = ["(:Paper)-[:USES]->(:Method {name: 'HNSW'})"]

    # compute_graph_utilization_rate directly returns None
    rate = compute_graph_utilization_rate(output=output, graph_facts_retrieved=retrieved)
    assert rate is None

    # evaluator omits graph_utilization_rate and emits abstained = 1.0
    scores = evaluator.evaluate(
        example_input="What method is used?",
        output=output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved},
    )
    assert "graph_utilization_rate" not in scores
    assert "global_diversity" not in scores
    assert scores["abstained"] == 1.0


def test_graph_utilization_partial_answer_with_citation_computed_normally():
    evaluator = GraphEvaluator(judge=None)
    output = "The system uses HNSW graphs [c12]; the funding amount cannot be determined."
    retrieved = [
        "(:Paper)-[:USES]->(:Method {name: 'HNSW'})",
        "(:Paper)-[:HAS_FUNDING]->(:Grant {id: 'G1'})",
    ]

    # Partial answer containing "cannot be determined" with citation [c12] and fact HNSW
    rate = compute_graph_utilization_rate(
        output=output,
        graph_facts_retrieved=retrieved,
    )
    assert rate == 0.50

    scores = evaluator.evaluate(
        example_input="What is used and funded?",
        output=output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved},
    )
    assert "graph_utilization_rate" in scores
    assert scores["graph_utilization_rate"] == 0.50
    assert scores["abstained"] == 0.0


def test_graph_utilization_refusal_echoing_query_entities_abstained():
    evaluator = GraphEvaluator(judge=None)
    query = "Who are the primary authors of the GraphRAG-R1 paper proposing process-constrained reinforcement learning?"
    output = "There is insufficient evidence in the provided context to determine the primary authors of the GraphRAG-R1 paper proposing process-constrained reinforcement learning."
    retrieved = [
        "Entity 'Process-Constrained Reinforcement Learning' -[:USES_METHOD]- 'GraphRAG-R1' (Paper)",
        "Entity 'GraphRAG-R1' -[:EXTENDS]- 'GraphRAG' (Method)",
    ]

    rate = compute_graph_utilization_rate(
        output=output,
        graph_facts_retrieved=retrieved,
        example_input=query,
    )
    assert rate is None

    scores = evaluator.evaluate(
        example_input=query,
        output=output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved},
    )
    assert "graph_utilization_rate" not in scores
    assert "global_diversity" not in scores
    assert scores["abstained"] == 1.0


def test_graph_abstention_correct_metric():
    evaluator = GraphEvaluator(judge=None)
    retrieved = ["(:Paper)-[:USES]->(:Method {name: 'HNSW'})"]
    answered_output = "The system utilizes HNSW indexing [c1]."
    refused_output = "There is insufficient evidence in the provided context to answer the question."

    # 1. answerable + answered -> 1.0
    scores1 = evaluator.evaluate(
        example_input="What does the system use?",
        output=answered_output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved, "answerable": True},
    )
    assert scores1["abstention_correct"] == 1.0
    assert scores1["abstained"] == 0.0

    # 2. answerable + refused -> 0.0
    scores2 = evaluator.evaluate(
        example_input="What does the system use?",
        output=refused_output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved, "answerable": True},
    )
    assert scores2["abstention_correct"] == 0.0
    assert scores2["abstained"] == 1.0

    # 3. unanswerable + refused -> 1.0
    scores3 = evaluator.evaluate(
        example_input="What is the CEO salary?",
        output=refused_output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved, "answerable": False},
    )
    assert scores3["abstention_correct"] == 1.0
    assert scores3["abstained"] == 1.0

    # 4. unanswerable + answered -> 0.0
    scores4 = evaluator.evaluate(
        example_input="What is the CEO salary?",
        output=answered_output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved, "answerable": False},
    )
    assert scores4["abstention_correct"] == 0.0
    assert scores4["abstained"] == 0.0

    # 5. key missing -> omitted
    scores5 = evaluator.evaluate(
        example_input="What does the system use?",
        output=answered_output,
        reference=None,
        context=[],
        metadata={"graph_facts_retrieved": retrieved},
    )
    assert "abstention_correct" not in scores5


def test_graph_evaluator_recognizes_arbitrary_cypher_node_labels():
    evaluator = GraphEvaluator(judge=None, metrics=["graph_utilization_rate"])
    scores = evaluator.evaluate(
        example_input="Where is Acme Corp headquartered?",
        output="Acme Corp is headquartered in Austin.",
        reference=None,
        context=[
            "(:Organization {name: 'Acme Corp'})-[:LOCATED_IN]->(:Location {name: 'Austin'})",
            "(:Organization {name: 'Acme Corp'})-[:FOUNDED_BY]->(:Person {name: 'Jane Doe'})",
        ],
        metadata={},
    )
    assert scores["graph_utilization_rate"] == 0.5


def test_graph_utilization_does_not_reward_single_entity_query_echo():
    fact = "(:Person {name: 'Alice'})-[:MARRIED_TO]->(:Person {name: 'Bob'})"
    # Output only repeats 'Alice' from the question without mentioning Bob or marriage
    rate = compute_graph_utilization_rate(
        output="Alice is mentioned in the question.",
        graph_facts_retrieved=[fact],
        example_input="How are Alice and Bob connected?",
    )
    assert rate == 0.0




