"""Prompt integrity and zero-leakage guardrails for `RagEvaluator`."""

from __future__ import annotations

from kalibrag.evaluators.rag import (
    PROOF_PROMPT_VERSION,
    RagEvaluator,
    _modal_review,
    _single_pass_prompt,
    _verification_prompt,
    _PROOF_FAITHFULNESS_PROMPT,
)
from kalibrag.judges.dummy_judge import DummyJudgeBackend


def test_proof_prompt_contains_no_benchmark_derived_examples() -> None:
    assert PROOF_PROMPT_VERSION == "2.5.0"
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
        # User-supplied BF-006 example phrases must never leak into the prompt
        "work remotely",
        "Payment must",
        "manager approval",
        "Submit before Friday",
    )
    prompt_lower = _PROOF_FAITHFULNESS_PROMPT.lower()
    for phrase in leaked_phrases:
        assert phrase.lower() not in prompt_lower, (
            f"Leaked benchmark phrase found in prompt: {phrase!r}"
        )


def test_modal_review_compares_one_substitution_only() -> None:
    for before, after in [
        ("may", "will"),
        ("might", "will"),
        ("may", "must"),
        ("must", "should"),
        ("should", "must"),
    ]:
        review = _modal_review(f"Teams {before} register.", f"Teams {after} register.")
        assert f'Context says "{before}", the claim says "{after}"' in review
        assert "CONTRADICTED" in review
        assert "Teams" not in review


def test_modal_review_avoids_ambiguous_or_matching_evidence() -> None:
    for context in [
        "Teams will register.",
        "Other teams may register.",
        "Teams may register.\n---\nTeams will register.",
        "Teams can register.",
        "Teams may leave.",
        "Teams may not register.",
    ]:
        assert _modal_review(context, "Teams will register.") == ""


def test_modal_review_reaches_both_verifiers_and_preserves_other_prompts() -> None:
    context = "Teams may register."
    answer = "Teams will register."
    locked = [{"claim": answer, "claim_id": "1"}]
    suffix = _modal_review(context, answer)
    assert suffix
    assert _single_pass_prompt("Q", context, answer).endswith(suffix)
    assert _verification_prompt("Q", context, locked).endswith(suffix)
    assert _single_pass_prompt(
        "Q", context, context
    ) == _PROOF_FAITHFULNESS_PROMPT.format(
        question="Q", context=context, answer=context
    )
    two_claims = locked + [{"claim": "A second statement.", "claim_id": "2"}]
    assert "Modality check:" not in _verification_prompt("Q", context, two_claims)


def test_modal_review_detects_deadline_swaps_and_skips_ambiguous() -> None:
    for before, after in [
        ("before", "on"),
        ("before", "after"),
        ("on", "before"),
        ("by", "after"),
    ]:
        review = _modal_review(f"Send forms {before} noon.", f"Send forms {after} noon.")
        assert f'Context says "{before}", the claim says "{after}"' in review
        assert "Deadline check:" in review
        assert "CONTRADICTED" in review

    # Case-insensitive comparison preserves original token casing in prompt
    ci_review = _modal_review("Before noon send forms.", "After noon send forms.")
    assert 'Context says "Before", the claim says "After"' in ci_review
    assert "Deadline check:" in ci_review

    # Matching deadlines, multi-passage context, or multi-word diffs return ""
    for context, claim in [
        ("Submit before Friday.", "Submit before Friday."),
        ("Submit before Friday.\n---\nSubmit on Friday.", "Submit on Friday."),
        ("Submit forms before Friday.", "Submit on Friday."),
    ]:
        assert _modal_review(context, claim) == ""


def test_single_pass_distinguishes_omissions_from_abstentions() -> None:
    prompt = _PROOF_FAITHFULNESS_PROMPT.format(question="Q", context="C", answer="A")
    assert "never invent a claim" in prompt
    assert "never to an unanswered part" in prompt
    assert "exactly one claim containing the abstention verbatim" in prompt
    assert 'with verdict "SUPPORTED" and "evidence_quote": null' in prompt
    assert "altered modals/obligations" in prompt
    assert "shifted deadlines/boundaries" in prompt
    assert "dropped or bypassed required conditions/approvals" in prompt
    assert 'possibility/permission like "may"/"might"/"could" vs certainty "will"' in prompt
    assert 'happens unconditionally, automatically, or without it, emit "CONTRADICTED"' in prompt


def test_prepare_context_text_strips_supporting_context_and_preserves_chunk_order() -> (
    None
):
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
                {
                    "id": "GoldDoc",
                    "properties": {"title": "GoldDoc", "supporting": True},
                },
                {
                    "id": "DistractorDoc",
                    "properties": {"title": "DistractorDoc", "supporting": False},
                },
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
