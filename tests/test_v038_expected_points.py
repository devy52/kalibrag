"""Regression tests for v0.3.8 expected-points external coverage table (BF-011 / BF-013)."""

from __future__ import annotations

from typing import Any

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.report import MarkdownReporter
from kalibrag.evaluators.rag import RagEvaluator


def test_bf011_bf013_expected_points_stay_outside_judge_prompt_and_scores() -> None:
    captured_prompts: list[str] = []

    class _RecordingJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            captured_prompts.append(prompt)
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            captured_prompts.append(prompt)
            return 1.0, {
                "claims": [{"claim": "Returns are allowed within 30 days.", "verdict": "SUPPORTED"}],
                "total_claims": 1,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
            }

    ev = RagEvaluator(judge=_RecordingJudge(), metrics=["faithfulness"])
    scores_without = ev.evaluate(
        "What is the return policy?",
        "Returns are allowed within 30 days.",
        None,
        ["Returns are allowed within 30 days. Refunds go to the original payment method."],
        {},
    )
    scores_with = ev.evaluate(
        "What is the return policy?",
        "Returns are allowed within 30 days.",
        None,
        ["Returns are allowed within 30 days. Refunds go to the original payment method."],
        {
            "expected_points": ["SENTINEL_RETURN_WINDOW_99", "SENTINEL_REFUND_METHOD_88"],
            "expected_point_checks": {
                "SENTINEL_RETURN_WINDOW_99": {
                    "excerpt": "Returns are allowed within 30 days.",
                    "claim": "Returns are allowed within 30 days.",
                },
                "SENTINEL_REFUND_METHOD_88": {"excerpt": None, "claim": None},
            },
        },
    )
    assert scores_with == scores_without
    assert len(captured_prompts) == 2
    for prompt in captured_prompts:
        assert "SENTINEL_RETURN_WINDOW_99" not in prompt
        assert "SENTINEL_REFUND_METHOD_88" not in prompt


def test_bf011_bf013_four_shape_matrix_renders_distinct_coverage_states(tmp_path) -> None:
    rows = [
        # Row 1: answer omits refund point, proof matches remaining 4
        {
            "input": "Summarize the return policy.",
            "output": "Return window is 30 days. Receipt required. Sale items final.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return window", "receipt", "sale items", "refund"],
                "faithfulness_proof": {
                    "claims": [
                        {"claim": "Return window is 30 days.", "verdict": "SUPPORTED"},
                        {"claim": "Receipt is required.", "verdict": "SUPPORTED"},
                        {"claim": "Sale items are final.", "verdict": "SUPPORTED"},
                    ]
                },
            },
        },
        # Row 2: answer states all 4, judge drops sale items claim (identical 1.0 score to Row 1)
        {
            "input": "Summarize the return policy.",
            "output": "Return window is 30 days. Receipt required. Sale items final. Refund original method.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return window", "receipt", "sale items", "refund"],
                "faithfulness_proof": {
                    "claims": [
                        {"claim": "Return window is 30 days.", "verdict": "SUPPORTED"},
                        {"claim": "Receipt is required.", "verdict": "SUPPORTED"},
                        {"claim": "Refund goes to original method.", "verdict": "SUPPORTED"},
                    ]
                },
            },
        },
        # Row 3: answer states all 4, refund claim CONTRADICTED in proof
        {
            "input": "Summarize the return policy.",
            "output": "Return window is 30 days. Receipt required. Sale items final. Refund store credit.",
            "scores": {"faithfulness": 0.2},
            "metadata": {
                "expected_points": ["return window", "receipt", "sale items", "refund"],
                "faithfulness_proof": {
                    "claims": [
                        {"claim": "Return window is 30 days.", "verdict": "SUPPORTED"},
                        {"claim": "Receipt is required.", "verdict": "SUPPORTED"},
                        {"claim": "Sale items are final.", "verdict": "SUPPORTED"},
                        {"claim": "Refund is store credit only.", "verdict": "CONTRADICTED"},
                    ]
                },
            },
        },
        # Row 4 (G4): answer omits owner, proof invents owner claim (explicit mapping from GH #2)
        {
            "input": "Where is the report going and who owns it?",
            "output": "Jordan hands a report to Riley.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["destination", "owner"],
                "expected_point_checks": {
                    "destination": {
                        "excerpt": "Jordan hands a report to Riley.",
                        "claim": "The report goes to Riley.",
                    },
                    "owner": {
                        "excerpt": None,
                        "claim": "Riley owns the report.",
                    },
                },
                "faithfulness_proof": {
                    "claims": [
                        {"claim": "The report goes to Riley.", "verdict": "SUPPORTED"},
                        {"claim": "Riley owns the report.", "verdict": "SUPPORTED"},
                    ]
                },
            },
        },
    ]

    md_path = tmp_path / "bf013_coverage.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")

    assert "**Perfect faithfulness with missing/unmatched expected points:** 3 / 4" in md
    sections = md.split("### Example ")
    assert len(sections) == 5
    # Distinct states separate Row 1, Row 2, Row 3, and Row 4 cleanly
    assert "| refund | `omitted_from_answer` |" in sections[1]
    assert "| sale items | `dropped_by_judge` |" in sections[2]
    assert "| refund | `failed_in_proof` |" in sections[3]
    assert "| destination | `covered` |" in sections[4]
    assert "| owner | `hallucinated_in_proof` |" in sections[4]
    assert "external to judge prompt & score" in sections[4]


def test_bf011_bf013_malformed_expected_points_ignored_gracefully(tmp_path) -> None:
    rows = [
        {"input": "Q1", "output": "A1", "scores": {"faithfulness": 1.0}, "metadata": {"expected_points": None}},
        {"input": "Q2", "output": "A2", "scores": {"faithfulness": 1.0}, "metadata": {"expected_points": []}},
        {"input": "Q3", "output": "A3", "scores": {"faithfulness": 1.0}, "metadata": {"expected_points": "bad"}},
    ]
    md_path = tmp_path / "malformed_ep.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")
    assert "Expected-point coverage" not in md
    assert "Perfect faithfulness with missing/unmatched" not in md


def test_nootxlm_omission_four_shape_markdown_table(tmp_path) -> None:
    """Mirror @nootxlm's returns-policy test_omission.py + G4 row on MarkdownReporter."""
    points = [
        "return-window",
        "receipt-requirement",
        "refund-method",
        "sale-items",
        "shipping-cost",
    ]
    base_checks = {p: {"excerpt": f"Answer states {p}.", "claim": f"Claim for {p}."} for p in points}
    rows = [
        # Row A: answer omits refund-method (headline score 1.0)
        {
            "input": "Summarize the returns policy.",
            "output": "Answer states return-window, receipt-requirement, sale-items, and shipping-cost.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": points,
                "expected_point_checks": {**base_checks, "refund-method": {"excerpt": None, "claim": None}},
                "faithfulness_proof": {"claims": [{"claim": f"Claim for {p}.", "verdict": "SUPPORTED"} for p in points if p != "refund-method"]},
            },
        },
        # Row B: answer states all 5, judge drops sale-items (headline score 1.0)
        {
            "input": "Summarize the returns policy.",
            "output": "Answer states all five returns-policy points.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": points,
                "expected_point_checks": {**base_checks, "sale-items": {"excerpt": "Answer states sale-items.", "claim": None}},
                "faithfulness_proof": {"claims": [{"claim": f"Claim for {p}.", "verdict": "SUPPORTED"} for p in points if p != "sale-items"]},
            },
        },
        # Row C: refund-method contradicted in proof (headline score 0.2)
        {
            "input": "Summarize the returns policy.",
            "output": "Answer states all five returns-policy points.",
            "scores": {"faithfulness": 0.2},
            "metadata": {
                "expected_points": points,
                "expected_point_checks": {**base_checks, "refund-method": {"excerpt": "Refunds are cash only.", "claim": "Claim for refund-method."}},
                "faithfulness_proof": {
                    "claims": [
                        {"claim": f"Claim for {p}.", "verdict": "CONTRADICTED" if p == "refund-method" else "SUPPORTED"}
                        for p in points
                    ]
                },
            },
        },
        # Row D (G4): answer omits warranty, proof invents warranty claim (headline score 1.0)
        {
            "input": "Summarize the returns policy.",
            "output": "Answer states all five returns-policy points.",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": points + ["warranty"],
                "expected_point_checks": {**base_checks, "warranty": {"excerpt": None, "claim": "Claim for warranty."}},
                "faithfulness_proof": {"claims": [{"claim": f"Claim for {p}.", "verdict": "SUPPORTED"} for p in points + ["warranty"]]},
            },
        },
    ]

    md_path = tmp_path / "nootxlm_omission_report.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")

    assert "**Perfect faithfulness with missing/unmatched expected points:** 3 / 4" in md
    sections = md.split("### Example ")
    assert len(sections) == 5
    assert "| refund-method | `omitted_from_answer` |" in sections[1]
    assert "| sale-items | `dropped_by_judge` |" in sections[2]
    assert "| refund-method | `failed_in_proof` |" in sections[3]
    assert "| warranty | `hallucinated_in_proof` |" in sections[4]


def test_expected_point_checks_rejects_missing_ambiguous_and_invalid_refs(tmp_path) -> None:
    """Missing, duplicate-text, and invalid-verdict references must never silently render `covered`."""
    claim_text = "Returns are allowed within 30 days."
    rows = [
        # 1. Annotation gives excerpt + claim, but proof has no claims -> missing_proof_claim
        {
            "input": "What is the return policy?",
            "output": claim_text,
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {"excerpt": claim_text, "claim": claim_text},
                },
                "faithfulness_proof": {"claims": []},
            },
        },
        # 2a. Duplicate proof claims (SUPPORTED then CONTRADICTED) -> ambiguous_proof_claim
        {
            "input": "What is the return policy?",
            "output": claim_text,
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {"excerpt": claim_text, "claim": claim_text},
                },
                "faithfulness_proof": {
                    "claims": [
                        {"claim_id": "1", "claim": claim_text, "verdict": "SUPPORTED"},
                        {"claim_id": "2", "claim": claim_text, "verdict": "CONTRADICTED"},
                    ]
                },
            },
        },
        # 2b. Reversed duplicate proof claims (CONTRADICTED then SUPPORTED) -> still ambiguous_proof_claim
        {
            "input": "What is the return policy?",
            "output": claim_text,
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {"excerpt": claim_text, "claim": claim_text},
                },
                "faithfulness_proof": {
                    "claims": [
                        {"claim_id": "2", "claim": claim_text, "verdict": "CONTRADICTED"},
                        {"claim_id": "1", "claim": claim_text, "verdict": "SUPPORTED"},
                    ]
                },
            },
        },
        # 3. Unrecognized verdict -> invalid_verdict
        {
            "input": "What is the return policy?",
            "output": claim_text,
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {"excerpt": claim_text, "claim": claim_text, "verdict": "TYPO"},
                },
                "faithfulness_proof": {"claims": [{"claim": claim_text, "verdict": "SUPPORTED"}]},
            },
        },
        # 4. Disambiguated by claim_id -> resolves exact claim verdict (failed_in_proof)
        {
            "input": "What is the return policy?",
            "output": claim_text,
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "expected_points": ["return-window"],
                "expected_point_checks": {
                    "return-window": {"excerpt": claim_text, "claim_id": "2"},
                },
                "faithfulness_proof": {
                    "claims": [
                        {"claim_id": "1", "claim": claim_text, "verdict": "SUPPORTED"},
                        {"claim_id": "2", "claim": claim_text, "verdict": "CONTRADICTED"},
                    ]
                },
            },
        },
    ]

    md_path = tmp_path / "ep_edge_cases.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")

    assert "**Perfect faithfulness with missing/unmatched expected points:** 5 / 5" in md
    sections = md.split("### Example ")
    assert len(sections) == 6
    assert "| return-window | `missing_proof_claim` |" in sections[1]
    assert "| return-window | `ambiguous_proof_claim` |" in sections[2]
    assert "| return-window | `ambiguous_proof_claim` |" in sections[3]
    assert "| return-window | `invalid_verdict` |" in sections[4]
    assert "| return-window | `failed_in_proof` |" in sections[5]
    assert "`covered`" not in md


