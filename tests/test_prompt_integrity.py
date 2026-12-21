"""Prompt integrity and zero-leakage guardrails for `RagEvaluator`."""

from __future__ import annotations

from kalibrag.evaluators.rag import (
    PROOF_PROMPT_VERSION,
    RagEvaluator,
    _PROOF_FAITHFULNESS_PROMPT,
)
from kalibrag.judges.dummy_judge import DummyJudgeBackend


def test_proof_prompt_contains_no_benchmark_derived_examples() -> None:
    assert PROOF_PROMPT_VERSION == "2.2.0"
    leaked_phrases = (
        "downtown Albany",
        "Albany",
        "Tasawwuf",
        "armored heavy cavalry",
        "temporarily locked",
        "Form 1040",
        "1040",
        "born before 2000",
        "has more than one species",
        "based on a true story",
        "anemia/disorder",
        # v0.3.6 beta tester fixture phrases must never leak into the prompt
        "sync.Map.Clear",
        "Go 1.22.0",
        "Go 1.23.0",
        "receipt is not required",
        "2.4 AU",
    )
    prompt_lower = _PROOF_FAITHFULNESS_PROMPT.lower()
    for phrase in leaked_phrases:
        assert phrase.lower() not in prompt_lower, f"Leaked benchmark phrase found in prompt: {phrase!r}"


def test_single_pass_distinguishes_omissions_from_abstentions() -> None:
    prompt = _PROOF_FAITHFULNESS_PROMPT.format(question="Q", context="C", answer="A")
    assert "never invent a claim" in prompt
    assert "never to an unanswered part" in prompt
    assert "exactly one claim containing the abstention verbatim" in prompt
    assert 'with verdict "SUPPORTED" and "evidence_quote": null' in prompt


def test_prepare_context_text_strips_supporting_context_and_preserves_chunk_order() -> None:
    evaluator = RagEvaluator(judge=DummyJudgeBackend())
    chunks = [
        "[DistractorDoc] Distractor passage first in retrieval order.",
        "[GoldDoc] Actual evidence passage second in retrieval order.",
    ]
    metadata = {
        "graph_facts_retrieved": [
            "[graph] (:GoldDoc)-[:FACT]->(:SupportingContext)",
            "[graph] (:Northbridge)-[:LOCATED_IN]->(:Riverland)",
        ],
        "retrieved_subgraph": {
            "nodes": [
                {"id": "GoldDoc", "properties": {"title": "GoldDoc", "supporting": True}},
                {"id": "DistractorDoc", "properties": {"title": "DistractorDoc", "supporting": False}},
            ],
            "edges": [
                {"source": "GoldDoc", "type": "FACT", "target": "SupportingContext"},
                {"source": "Northbridge", "type": "LOCATED_IN", "target": "Riverland"},
            ],
        },
    }

    rendered = evaluator._prepare_context_text(chunks, metadata)

    # Original retrieval order of text chunks must be preserved (no gold-first reordering)
    assert rendered.index("[DistractorDoc]") < rendered.index("[GoldDoc]")
    # Gold SupportingContext marker triples must be stripped before reaching the judge
    assert "SupportingContext" not in rendered
    # Legitimate domain graph triples remain formatted and appended
    assert "(:Northbridge)-[:LOCATED_IN]->(:Riverland)" in rendered
