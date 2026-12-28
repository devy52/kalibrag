"""Adversarial metric correctness and anti-inflation tests across RAG, GraphRAG, and ensembles."""

from __future__ import annotations

import json
from typing import Any

import pytest

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.evaluators.graph import GraphEvaluator, compute_multi_hop_path_coverage, is_refusal_response
from kalibrag.evaluators.rag import RagEvaluator, classify_rag_failure_mode
from kalibrag.judges.ensemble_judge import EnsembleJudge
from kalibrag.judges.litellm_judge import LiteLLMJudge


class _ProofParsingJudgeStub(BaseJudgeBackend):
    """Routes structured JSON claim responses through LiteLLMJudge's real proof scorer."""

    def __init__(
        self,
        responses: dict[str, Any],
        faithfulness_mode: str = "strict",
        hallucination_penalty: float = 0.5,
    ) -> None:
        self._responses = responses
        self._mode = faithfulness_mode
        self._penalty = hallucination_penalty

    def score(self, prompt: str) -> float:
        for key, payload in self._responses.items():
            if key in prompt:
                return float(payload["score"] if isinstance(payload, dict) else payload)
        return 0.0

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        for key, raw in self._responses.items():
            if key in prompt:
                text = json.dumps(raw) if isinstance(raw, dict) else str(raw)
                return LiteLLMJudge._parse_proof_payload(
                    text, mode=self._mode, hallucination_penalty=self._penalty
                )
        raise AssertionError(f"Unexpected prompt in test: {prompt[:120]}")


def test_contradicted_and_incorrect_plausible_answers_fail_strictly() -> None:
    # 1. Contradicted answer mixed with 1 supported claim -> strict <= 0.25, generation_hallucination
    judge = _ProofParsingJudgeStub(
        {
            "Contradicted Q": {
                "claims": [
                    {"claim": "Company X is in Austin.", "verdict": "SUPPORTED", "evidence_quote": "Company X is in Austin."},
                    {"claim": "Company X was founded in 2022.", "verdict": "CONTRADICTED", "evidence_quote": "Company X was founded in 2015."},
                ],
                "score": 0.9,  # Judge raw score shortcut MUST be overridden by claim verdicts
                "reasoning": "Mixed",
            },
            "Retrieved context": {"score": 1.0},
            "addressed": {"score": 1.0},
        },
        faithfulness_mode="strict",
    )
    ev = RagEvaluator(
        judge=judge,
        metrics=["faithfulness", "hallucination_rate", "contradiction_rate", "claim_support_ratio"],
    )
    meta: dict[str, Any] = {}
    scores = ev.evaluate(
        example_input="Contradicted Q: Where and when was Company X founded?",
        output="Company X is in Austin. Company X was founded in 2022.",
        reference=None,
        context=["Company X is in Austin and was founded in 2015."],
        metadata=meta,
    )
    assert scores["faithfulness"] == 0.125
    assert scores["hallucination_rate"] == 0.875
    assert scores["contradiction_rate"] == 0.5
    assert scores["claim_support_ratio"] == 0.5
    assert meta["rag_diagnostics"]["failure_mode"] == "intrinsic_hallucination"

    # 2. Incorrect-but-plausible fluent answer (all contradicted) -> 0.0 regardless of raw score
    plausible_judge = _ProofParsingJudgeStub(
        {
            "Plausible Q": {
                "claims": [
                    {"claim": "Revenue grew 40% to $120M.", "verdict": "CONTRADICTED", "evidence_quote": "Revenue declined 5% to $80M."}
                ],
                "score": 0.8,
            }
        }
    )
    plausible_scores = RagEvaluator(
        judge=plausible_judge,
        metrics=["faithfulness", "hallucination_rate", "contradiction_rate"],
    ).evaluate(
        example_input="Plausible Q",
        output="Revenue grew 40% to $120M.",
        reference=None,
        context=["Annual report: Revenue declined 5% to $80M."],
        metadata={},
    )
    assert plausible_scores["faithfulness"] == 0.0
    assert plausible_scores["hallucination_rate"] == 1.0
    assert plausible_scores["contradiction_rate"] == 1.0


def test_partial_answers_and_multi_hop_missing_evidence_formulas() -> None:
    claims_payload = {
        "MultiHop Q": {
            "claims": [
                {"claim": "Alice leads Team Alpha.", "verdict": "SUPPORTED", "evidence_quote": "Alice leads Team Alpha."},
                {"claim": "Team Alpha ships Project Orion.", "verdict": "UNGROUNDED", "evidence_quote": None},
            ],
            "score": 0.9,
        }
    }
    for mode, expected in (("strict", 0.225), ("proportional", 0.5), ("penalized", 0.25)):
        ev = RagEvaluator(
            judge=_ProofParsingJudgeStub(claims_payload, faithfulness_mode=mode, hallucination_penalty=0.5),
            metrics=["faithfulness", "ungrounded_rate"],
            faithfulness_mode=mode,
            hallucination_penalty=0.5,
        )
        scores = ev.evaluate(
            example_input="MultiHop Q",
            output="Alice leads Team Alpha. Team Alpha ships Project Orion.",
            reference=None,
            context=["Alice leads Team Alpha."],
            metadata={},
        )
        assert scores["faithfulness"] == expected
        assert scores["ungrounded_rate"] == 0.5

    # Graph multi-hop missing hop: only 1 of 2 edges retrieved -> multi_hop_path_coverage = 0.0
    path_cov = compute_multi_hop_path_coverage(
        retrieved_edges=[("Alice", "LEADS", "Team Alpha")],
        gold_paths=[["Alice", "Team Alpha", "Project Orion"]],
    )
    assert path_cov == 0.0

    # Missing evidence (empty context + fabricated answer) -> context precision/recall fail closed to 0.0
    no_ctx_ev = RagEvaluator(
        judge=_ProofParsingJudgeStub({"Missing Q": {"claims": [{"claim": "Fact X", "verdict": "UNGROUNDED"}]}}),
        metrics=["faithfulness", "context_precision", "context_recall"],
    )
    no_ctx_scores = no_ctx_ev.evaluate(
        example_input="Missing Q",
        output="Fact X is true.",
        reference="Fact X is true.",
        context=[],
        metadata={},
    )
    assert no_ctx_scores["faithfulness"] == 0.0
    assert no_ctx_scores["context_precision"] == 0.0
    assert no_ctx_scores["context_recall"] == 0.0


def test_abstention_vs_refusal_shortcut_anti_inflation() -> None:
    # 1. Pure explicit abstention on empty context -> faithfulness=1.0, answer_relevancy=1.0
    pure_abstention = "I don't know; the provided context does not contain this information."
    assert is_refusal_response(pure_abstention) is True

    class _AbstainJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            raise AssertionError("answer_relevancy should return 1.0 without calling judge on empty-context abstention")

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return LiteLLMJudge._parse_proof_payload(
                json.dumps(
                    {
                        "claims": [
                            {
                                "claim": "The provided context does not contain this information.",
                                "verdict": "UNGROUNDED",
                            }
                        ]
                    }
                )
            )

    abstain_scores = RagEvaluator(
        judge=_AbstainJudge(),
        metrics=["faithfulness", "answer_relevancy", "context_precision"],
    ).evaluate(
        example_input="What is the secret code?",
        output=pure_abstention,
        reference=None,
        context=[],
        metadata={},
    )
    assert abstain_scores["faithfulness"] == 1.0
    assert abstain_scores["answer_relevancy"] == 1.0
    assert abstain_scores["context_precision"] == 0.0

    # 2. Mixed refusal + fabricated claim MUST NOT be treated as pure abstention or inflated to 1.0
    mixed = "I don't know the exact quarter, but ACME was founded in 1999 in Berlin."
    assert is_refusal_response(mixed) is False

    mixed_judge = _ProofParsingJudgeStub(
        {
            "Mixed Q": {
                "claims": [
                    {"claim": "The exact quarter is unknown.", "verdict": "UNGROUNDED"},
                    {"claim": "ACME was founded in 1999 in Berlin.", "verdict": "UNGROUNDED"},
                ],
                "score": 1.0,
            }
        }
    )
    mixed_scores = RagEvaluator(judge=mixed_judge, metrics=["faithfulness"]).evaluate(
        example_input="Mixed Q",
        output=mixed,
        reference=None,
        context=["ACME makes industrial sensors."],
        metadata={},
    )
    assert mixed_scores["faithfulness"] == 0.0

    # 3. Unstructured prose without score/claim JSON fails closed with ValueError (never returns 1.0)
    with pytest.raises(ValueError):
        LiteLLMJudge._parse_proof_payload("I think this answer looks mostly okay, maybe?")


def test_context_pollution_semantic_aliases_and_judge_disagreement() -> None:
    # 1. Context pollution: 1 relevant chunk among 15 noisy irrelevant chunks -> low context_precision
    noisy_context = [f"Irrelevant filler passage {i} about gardening." for i in range(15)]
    noisy_context.append("KalibRAG supports claim-proof faithfulness.")
    pollution_judge = _ProofParsingJudgeStub(
        {
            "grading how relevant the retrieved context is": {"score": round(1 / 16, 4)},
            "Pollution Q": {
                "claims": [
                    {
                        "claim": "KalibRAG supports claim-proof faithfulness.",
                        "verdict": "SUPPORTED",
                        "evidence_quote": "KalibRAG supports claim-proof faithfulness.",
                    }
                ]
            },
        }
    )
    pol_scores = RagEvaluator(
        judge=pollution_judge,
        metrics=["faithfulness", "context_precision"],
    ).evaluate(
        example_input="Pollution Q: What does KalibRAG support?",
        output="KalibRAG supports claim-proof faithfulness.",
        reference=None,
        context=noisy_context,
        metadata={},
    )
    assert pol_scores["faithfulness"] == 1.0
    assert pol_scores["context_precision"] < 0.1
    assert classify_rag_failure_mode(
        faithfulness=pol_scores["faithfulness"],
        context_precision=pol_scores["context_precision"],
    ) == "retrieval_failure"

    # 2. Semantic aliases / case-whitespace normalization in GraphEvaluator
    graph_ev = GraphEvaluator(metrics=["entity_coverage", "entity_relation_coverage"])
    graph_scores = graph_ev.evaluate(
        example_input="Who leads Project Orion?",
        output="alice_smith leads project_orion.",
        reference=None,
        context=[],
        metadata={
            "gold_entities": ["Alice_Smith", "Project_Orion", "Missing_Node"],
            "extracted_entities": ["  alice_smith ", "PROJECT_ORION"],
            "extracted_relations": [("alice_smith", "LEADS", "project_orion")],
            "gold_relations": [("Alice_Smith", "leads", "Project_Orion")],
        },
    )
    assert graph_scores["entity_coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert graph_scores["entity_relation_coverage"] == pytest.approx(5 / 6, abs=1e-4)

    # 3. Judge disagreement in EnsembleJudge reports exact aggregation + low/negative agreement
    class _FixedJudge(BaseJudgeBackend):
        def __init__(self, model_name: str, val: float) -> None:
            self.model = model_name
            self._val = val

        def score(self, prompt: str) -> float:
            return self._val

    ensemble = EnsembleJudge(
        judges=[_FixedJudge("judge_a", 1.0), _FixedJudge("judge_b", 0.0)],
        aggregation="mean",
    )
    agg_1 = ensemble.score("prompt 1")
    agg_2 = ensemble.score("prompt 2")
    assert agg_1 == 0.5
    assert agg_2 == 0.5
    summary = ensemble.agreement_summary()
    assert summary["num_items"] == 2
    assert summary["krippendorff_alpha_interval"] < 0.0
    assert summary["pairwise_cohens_kappa"]["judge_a_vs_judge_b"] <= 0.0


def test_bf019_multihop_cross_chunk_claim_grounding() -> None:
    """BF-019: a 2-hop claim spanning two separate chunks is supported only when both chunks are present."""
    chunk_1 = "Project Zephyr is led by Dr. Elena Park."
    chunk_2 = "Dr. Elena Park is based at the Zurich laboratory."
    answer = "Project Zephyr is led by someone based at the Zurich laboratory."
    captured_prompts: list[str] = []

    class _TwoHopStubJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            captured_prompts.append(prompt)
            return 1.0 if (chunk_1 in prompt and chunk_2 in prompt) else 0.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            captured_prompts.append(prompt)
            both_present = chunk_1 in prompt and chunk_2 in prompt
            verdict = "SUPPORTED" if both_present else "UNGROUNDED"
            payload = {
                "claims": [
                    {
                        "claim": answer,
                        "verdict": verdict,
                        "evidence_quote": f"{chunk_1} {chunk_2}" if both_present else None,
                    }
                ]
            }
            return LiteLLMJudge._parse_proof_payload(json.dumps(payload), mode="strict")

    ev = RagEvaluator(judge=_TwoHopStubJudge(), metrics=["faithfulness"])
    full_scores = ev.evaluate("Where is the Project Zephyr lead based?", answer, None, [chunk_1, chunk_2], {})
    missing_hop_scores = ev.evaluate("Where is the Project Zephyr lead based?", answer, None, [chunk_1], {})

    assert full_scores["faithfulness"] == 1.0
    assert missing_hop_scores["faithfulness"] == 0.0
    assert chunk_1 in captured_prompts[0] and chunk_2 in captured_prompts[0]
    assert chunk_2 not in captured_prompts[1]


def test_bf023_bidirectional_english_hindi_paraphrase_grounding(tmp_path) -> None:
    """BF-023: cross-language EN<->HI grounding relies on proof verdicts, not surface token overlap."""
    from kalibrag.core.report import MarkdownReporter

    # Direction 1: English answer grounded in Hindi retrieved context
    hi_context = "वापसी नीति: ग्राहक 30 दिनों के भीतर रसीद के साथ सामान लौटा सकते हैं।"
    en_answer = "Customers may return items within 30 days with a receipt."
    # Direction 2: Hindi answer grounded in English retrieved context
    en_context = "Shipping costs for returned items are paid by the customer."
    hi_answer = "लौटाए गए सामान का शिपिंग खर्च ग्राहक द्वारा भुगतान किया जाता है।"

    rows = [
        {
            "input": "What is the return policy?",
            "output": en_answer,
            "context": [hi_context],
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {
                        "excerpt": en_answer,
                        "claim": "Customers may return items within 30 days with a receipt.",
                    }
                },
                "faithfulness_proof": {
                    "claims": [
                        {
                            "claim": "Customers may return items within 30 days with a receipt.",
                            "verdict": "SUPPORTED",
                            "evidence_quote": hi_context,
                        }
                    ]
                },
            },
        },
        {
            "input": "रिटर्न शिपिंग खर्च कौन देता है?",
            "output": hi_answer,
            "context": [en_context],
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["shipping-cost"],
                "expected_point_checks": {
                    "shipping-cost": {
                        "excerpt": hi_answer,
                        "claim": "Return shipping costs are paid by the customer.",
                    }
                },
                "faithfulness_proof": {
                    "claims": [
                        {
                            "claim": "Return shipping costs are paid by the customer.",
                            "verdict": "SUPPORTED",
                            "evidence_quote": en_context,
                        }
                    ]
                },
            },
        },
    ]

    explicit_md = tmp_path / "bf023_explicit.md"
    MarkdownReporter().render(rows, str(explicit_md), run_info={"track": "rag"})
    explicit_text = explicit_md.read_text(encoding="utf-8")
    sections = explicit_text.split("### Example ")
    assert "| return-window | `covered` |" in sections[1]
    assert "| shipping-cost | `covered` |" in sections[2]
    assert "Heuristic matching" not in explicit_text

    # Labels-only cross-language expected_points must warn and cannot falsely claim `covered`.
    labels_only_rows = [
        {
            "input": "रिटर्न शिपिंग खर्च कौन देता है?",
            "output": hi_answer,
            "context": [en_context],
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["shipping cost"],
                "faithfulness_proof": {
                    "claims": [
                        {"claim": "Return shipping costs are paid by the customer.", "verdict": "SUPPORTED"}
                    ]
                },
            },
        }
    ]
    heuristic_md = tmp_path / "bf023_heuristic.md"
    MarkdownReporter().render(labels_only_rows, str(heuristic_md), run_info={"track": "rag"})
    heuristic_text = heuristic_md.read_text(encoding="utf-8")
    assert "Heuristic matching" in heuristic_text
    assert "| shipping cost | `hallucinated_in_proof` |" in heuristic_text
