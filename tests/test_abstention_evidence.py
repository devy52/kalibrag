"""BF-005 evidence placement on replayed proofs."""

import asyncio
from unittest.mock import patch

import pytest

from kalibrag.evaluators.rag import RagEvaluator
from kalibrag.judges.litellm_judge import LiteLLMJudge


@pytest.mark.parametrize("mode", ["single_pass", "decoupled"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_absence_claim_cannot_cite_an_unrelated_sentence(mode, asynchronous):
    answer = "The passage does not identify the illustrator."
    context = "The handbook uses recycled paper."
    item = dict(claim_id="1", claim=answer, verdict="SUPPORTED", evidence_quote=context)
    judge = LiteLLMJudge(model="offline")
    evaluator = RagEvaluator(judge, metrics=["faithfulness"], extraction_mode=mode)
    responses = [judge._score_from_claims([item], {}, mode="strict")]
    if mode == "decoupled":
        responses.insert(0, (1.0, {"claims": [{"claim": answer}]}))
    metadata = {}
    args = ("Who illustrated the handbook?", answer, None, [context], metadata)
    method = "ascore_with_proof" if asynchronous else "score_with_proof"
    with patch.object(judge, method, side_effect=responses):
        scores = (
            asyncio.run(evaluator.aevaluate(*args))
            if asynchronous
            else evaluator.evaluate(*args)
        )
    assert scores["faithfulness"] == 1.0
    claim = metadata["faithfulness_proof"]["claims"][0]
    assert claim["evidence_quote"] is None
    assert claim["context_quote"] == context
    assert "answer_span" not in claim


@pytest.mark.parametrize(
    "text",
    [
        "The answer cannot be determined from the supplied passages.",
        "There is not enough information to answer.",
        "I cannot determine this from the provided context.",
        "The documents do not name the designer.",
    ],
)
def test_abstention_keeps_diagnostic_text_separate_and_is_idempotent(text):
    context = "The project ran for two weeks."
    item = dict(claim=text, verdict="SUPPORTED", evidence_quote=context)
    for _ in range(2):
        RagEvaluator._sanitize_abstention_evidence_quotes([item], context)
        assert item["context_quote"] == context
        assert item["evidence_quote"] is None
        assert "answer_span" not in item


def test_quote_cleanup_does_not_promote_an_ungrounded_claim():
    item = dict(
        claim="The passage does not identify the illustrator.",
        verdict="UNGROUNDED",
        evidence_quote="The handbook uses recycled paper.",
    )
    score, proof = LiteLLMJudge._score_from_claims([item], {}, mode="strict")
    RagEvaluator._sanitize_abstention_evidence_quotes(
        proof["claims"], item["evidence_quote"]
    )
    assert score == 0.0
    assert proof["claims"][0]["verdict"] == "UNGROUNDED"
    assert proof["claims"][0]["evidence_quote"] is None


@pytest.mark.parametrize(
    "text,verdict",
    [
        ("The context does not mention the artist.", "CONTRADICTED"),
        ("The artist is Sam.", "SUPPORTED"),
        ("The context does not mention a date, but the artist is Sam.", "SUPPORTED"),
        ("The artist is Sam. The context does not mention a date.", "SUPPORTED"),
        (
            "The passage does not identify the artist and lists Sam as editor.",
            "SUPPORTED",
        ),
    ],
)
def test_preserve_real_evidence(text, verdict):
    item = dict(claim=text, verdict=verdict, evidence_quote="Sam")
    RagEvaluator._sanitize_abstention_evidence_quotes([item], "The artist is Sam.")
    assert item["evidence_quote"] == "Sam"
    assert "context_quote" not in item
