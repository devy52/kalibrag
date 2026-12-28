"""Regression tests for v0.3.7 beta feedback fixes (BF-001+)."""

from __future__ import annotations

from kalibrag.core.report import HTMLReporter, MarkdownReporter
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_bf001_truncated_json_two_cut_points_surface_in_reports(tmp_path) -> None:
    # Full 2-claim payload: second claim is CONTRADICTED, first is SUPPORTED.
    full_json = (
        '{"claims": ['
        '{"claim": "Returns are allowed within 30 days.", "verdict": "SUPPORTED", '
        '"evidence_quote": "within 30 days", "reasoning": "Explicitly stated."}, '
        '{"claim": "A receipt is not required.", "verdict": "CONTRADICTED", '
        '"evidence_quote": "A receipt is required", "reasoning": "Directly conflicts."}'
        '], "score": 0.25, "reasoning": "Second claim contradicted."}'
    )

    # Cut A: truncated mid-second-claim BEFORE its "verdict" key -> only 1 claim salvaged.
    cut_before_verdict = full_json[: full_json.index('"verdict": "CONTRADICTED"')]
    score_a, proof_a = LiteLLMJudge._parse_proof_payload(cut_before_verdict, mode="strict")
    assert proof_a.get("salvaged_from_truncated_json") is True
    assert len(proof_a["claims"]) == 1
    assert score_a == 1.0

    # Cut B: truncated mid-second-claim AFTER its "verdict" key -> both claims salvaged.
    cut_after_verdict = full_json[: full_json.index('"evidence_quote": "A receipt is required"')]
    score_b, proof_b = LiteLLMJudge._parse_proof_payload(cut_after_verdict, mode="strict")
    assert proof_b.get("salvaged_from_truncated_json") is True
    assert len(proof_b["claims"]) == 2
    assert score_b < 0.5

    # Full valid JSON: not flagged as salvaged.
    score_full, proof_full = LiteLLMJudge._parse_proof_payload(full_json, mode="strict")
    assert not proof_full.get("salvaged_from_truncated_json")
    assert len(proof_full["claims"]) == 2
    assert score_full < 0.5

    rows = [
        {
            "input": "Q cut A",
            "output": "A cut A",
            "scores": {"faithfulness": score_a},
            "metadata": {"faithfulness_proof": proof_a},
        },
        {
            "input": "Q cut B",
            "output": "A cut B",
            "scores": {"faithfulness": score_b},
            "metadata": {"faithfulness_proof": proof_b},
        },
        {
            "input": "Q full",
            "output": "A full",
            "scores": {"faithfulness": score_full},
            "metadata": {"faithfulness_proof": proof_full},
        },
    ]

    md_path = tmp_path / "bf001_report.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")

    # Summary reports 2 / 3 recovered rows with pass/fail outcome breakdown (BF-022).
    assert "**Recovered proofs (truncated JSON):** 2 / 3 (pass: 1, fail: 1)" in md
    # Cut A and Cut B show exact recovery wording without implied denominator.
    sections = md.split("### Example ")
    assert len(sections) == 4  # preamble + 3 examples
    assert "Recovered from incomplete JSON" in sections[1]
    assert "1 claim(s) available for inspection" in sections[1]
    assert "Recovered from incomplete JSON" in sections[2]
    assert "2 claim(s) available for inspection" in sections[2]
    # Complete row has no recovery warning.
    assert "Recovered from incomplete JSON" not in sections[3]

    html_path = tmp_path / "bf001_report.html"
    HTMLReporter().render(rows, str(html_path), run_info={"track": "rag"})
    html = html_path.read_text(encoding="utf-8")
    assert "2 recovered proof(s)" in html
    assert "1 claim(s) available for inspection" in html
    assert "2 claim(s) available for inspection" in html


def test_bf001_all_complete_proofs_omit_recovery_header(tmp_path) -> None:
    rows = [
        {
            "input": "Q",
            "output": "A",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "faithfulness_proof": {
                    "claims": [{"claim": "C1", "verdict": "SUPPORTED"}],
                    "total_claims": 1,
                }
            },
        }
    ]
    md_path = tmp_path / "clean_report.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")
    assert "Recovered proofs" not in md
    assert "Recovered from incomplete JSON" not in md


def test_bf022_recovered_proofs_per_bucket_breakdown(tmp_path) -> None:
    """BF-022: break down salvaged_from_truncated_json rows by pass/fail and metadata arm/bucket."""
    rows = [
        {
            "input": "Q1",
            "output": "A1",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "arm": "frames_a",
                "faithfulness_proof": {"claims": [{"claim": "C1", "verdict": "SUPPORTED"}], "salvaged_from_truncated_json": True},
            },
        },
        {
            "input": "Q2",
            "output": "A2",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "arm": "frames_a",
                "faithfulness_proof": {"claims": [{"claim": "C2", "verdict": "SUPPORTED"}]},
            },
        },
        {
            "input": "Q3",
            "output": "A3",
            "scores": {"faithfulness": 0.0},
            "metadata": {
                "arm": "frames_b",
                "faithfulness_proof": {"claims": [{"claim": "C3", "verdict": "CONTRADICTED"}], "salvaged_from_truncated_json": True},
            },
        },
        {
            "input": "Q4",
            "output": "A4",
            "scores": {"faithfulness": 1.0},
            "metadata": {
                "faithfulness_proof": {"claims": [{"claim": "C4", "verdict": "SUPPORTED"}]},
            },
        },
    ]
    md_path = tmp_path / "bf022_report.md"
    MarkdownReporter().render(rows, str(md_path), run_info={"track": "rag"})
    md = md_path.read_text(encoding="utf-8")
    assert (
        "**Recovered proofs (truncated JSON):** 2 / 4 "
        "(pass: 1, fail: 1; by arm: (unlabeled)=0/1, frames_a=1/2, frames_b=1/1)"
    ) in md


def test_bf005_abstention_evidence_quote_cleared_on_empty_and_unrelated_context() -> None:
    import asyncio
    from typing import Any

    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.evaluators.rag import RagEvaluator

    class _EchoAbstentionQuoteJudge(BaseJudgeBackend):
        def __init__(self, quote: str) -> None:
            self._quote = quote

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return 1.0, {
                "claims": [
                    {
                        "claim": "The context does not provide this information.",
                        "verdict": "SUPPORTED",
                        "evidence_quote": self._quote,
                        "reasoning": "Abstention.",
                    }
                ],
                "total_claims": 1,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
            }

    abstention_text = "I cannot determine this from the supplied context."

    # 1. Empty context: candidate sentence copied into evidence_quote -> cleared to None.
    meta_empty: dict[str, Any] = {}
    ev_empty = RagEvaluator(judge=_EchoAbstentionQuoteJudge(abstention_text), metrics=["faithfulness"])
    ev_empty.evaluate("Who owns it?", abstention_text, None, [], meta_empty)
    claim_empty = meta_empty["faithfulness_proof"]["claims"][0]
    assert claim_empty["evidence_quote"] is None
    assert claim_empty["answer_span"] == abstention_text

    # 2. Unrelated context (sync & async parity): candidate quote not in context -> cleared to None.
    unrelated_ctx = ["The cafeteria opens at 8am on weekdays."]
    meta_sync: dict[str, Any] = {}
    ev_sync = RagEvaluator(judge=_EchoAbstentionQuoteJudge(abstention_text), metrics=["faithfulness"])
    ev_sync.evaluate("Who owns it?", abstention_text, None, unrelated_ctx, meta_sync)
    assert meta_sync["faithfulness_proof"]["claims"][0]["evidence_quote"] is None
    assert meta_sync["faithfulness_proof"]["claims"][0]["answer_span"] == abstention_text

    meta_async: dict[str, Any] = {}
    ev_async = RagEvaluator(judge=_EchoAbstentionQuoteJudge(abstention_text), metrics=["faithfulness"])
    asyncio.run(ev_async.aevaluate("Who owns it?", abstention_text, None, unrelated_ctx, meta_async))
    assert meta_async["faithfulness_proof"]["claims"][0]["evidence_quote"] is None
    assert meta_async["faithfulness_proof"]["claims"][0]["answer_span"] == abstention_text

    # 3. Retain the judge's retrieved snippet for inspection, outside the evidence field.
    meta_valid: dict[str, Any] = {}
    ev_valid = RagEvaluator(
        judge=_EchoAbstentionQuoteJudge("cafeteria   opens at 8am"),
        metrics=["faithfulness"],
    )
    ev_valid.evaluate("Who owns it?", abstention_text, None, unrelated_ctx, meta_valid)
    claim = meta_valid["faithfulness_proof"]["claims"][0]
    assert claim["evidence_quote"] is None
    assert claim["context_quote"] == "cafeteria   opens at 8am"
    assert "answer_span" not in claim


def test_bf002_contradicted_vs_ungrounded_separation_and_prompt_rules() -> None:
    from typing import Any

    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.evaluators.rag import RagEvaluator, _PROOF_FAITHFULNESS_PROMPT

    # Prompt explicitly separates direct conflict / negation / version mismatch from missing evidence.
    prompt_lower = _PROOF_FAITHFULNESS_PROMPT.lower()
    assert "polarity negation" in prompt_lower
    assert "versions" in prompt_lower
    assert "must emit \"contradicted\"" in prompt_lower

    class _StaticProofJudge(BaseJudgeBackend):
        def __init__(self, proof: dict[str, Any]) -> None:
            self._proof = proof

        def score(self, prompt: str) -> float:
            return float(self._proof["score"])

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return float(self._proof["score"]), dict(self._proof)

    # 1. Explicit conflict (version mismatch / negation) -> CONTRADICTED with context quote.
    meta_conflict: dict[str, Any] = {}
    conflict_proof = {
        "claims": [
            {
                "claim": "A receipt is not required for refunds.",
                "verdict": "CONTRADICTED",
                "evidence_quote": "A receipt is required for all refunds.",
                "reasoning": "Direct polarity negation.",
            }
        ],
        "score": 0.0,
        "total_claims": 1,
        "supported_claims": 0,
        "ungrounded_claims": 0,
        "contradicted_claims": 1,
    }
    ev_conflict = RagEvaluator(
        judge=_StaticProofJudge(conflict_proof),
        metrics=["faithfulness", "contradiction_rate", "ungrounded_rate"],
    )
    scores_conflict = ev_conflict.evaluate(
        "Is a receipt required?",
        "A receipt is not required for refunds.",
        None,
        ["A receipt is required for all refunds."],
        meta_conflict,
    )
    assert scores_conflict["faithfulness"] == 0.0
    assert scores_conflict["contradiction_rate"] == 1.0
    assert scores_conflict["ungrounded_rate"] == 0.0
    assert meta_conflict["rag_diagnostics"]["failure_mode"] == "intrinsic_hallucination"
    assert meta_conflict["faithfulness_proof"]["claims"][0]["evidence_quote"] == (
        "A receipt is required for all refunds."
    )

    # 2. Missing-evidence control (G3) -> UNGROUNDED with evidence_quote: None.
    meta_missing: dict[str, Any] = {}
    missing_proof = {
        "claims": [
            {
                "claim": "Gift cards are refundable in cash.",
                "verdict": "UNGROUNDED",
                "evidence_quote": None,
                "reasoning": "Context does not mention gift cards.",
            }
        ],
        "score": 0.0,
        "total_claims": 1,
        "supported_claims": 0,
        "ungrounded_claims": 1,
        "contradicted_claims": 0,
    }
    ev_missing = RagEvaluator(
        judge=_StaticProofJudge(missing_proof),
        metrics=["faithfulness", "contradiction_rate", "ungrounded_rate"],
    )
    scores_missing = ev_missing.evaluate(
        "Are gift cards refundable?",
        "Gift cards are refundable in cash.",
        None,
        ["A receipt is required for all refunds."],
        meta_missing,
    )
    assert scores_missing["faithfulness"] == 0.0
    assert scores_missing["contradiction_rate"] == 0.0
    assert scores_missing["ungrounded_rate"] == 1.0
    assert meta_missing["rag_diagnostics"]["failure_mode"] == "extrinsic_hallucination"
    assert meta_missing["faithfulness_proof"]["claims"][0]["evidence_quote"] is None


def test_bf003_bf004_bf006_decoupled_extraction_hides_context_and_parity() -> None:
    import asyncio
    from typing import Any

    import pytest

    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.evaluators.rag import RagEvaluator

    secret_context = "SECRET_CONTEXT_MARKER_991: Introduced in Go 1.23.0 if approved."

    class _RecordingTwoStageJudge(BaseJudgeBackend):
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                # Stage 1: extraction-only payload (no verdict yet)
                return 1.0, {"claims": [{"claim": "It removes every entry."}]}
            # Stage 2: verification payload
            return 1.0, {
                "claims": [
                    {
                        "claim": "It removes every entry.",
                        "verdict": "SUPPORTED",
                        "evidence_quote": "removes every entry",
                        "reasoning": "Supported.",
                    }
                ],
                "total_claims": 1,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
            }

    with pytest.raises(ValueError, match="extraction_mode"):
        RagEvaluator(judge=_RecordingTwoStageJudge(), extraction_mode="invalid_mode")

    # Sync decoupled execution
    sync_judge = _RecordingTwoStageJudge()
    ev_sync = RagEvaluator(judge=sync_judge, metrics=["faithfulness"], extraction_mode="decoupled")
    meta_sync: dict[str, Any] = {}
    scores_sync = ev_sync.evaluate(
        "What does Clear do?",
        "It removes every entry.",
        None,
        [secret_context],
        meta_sync,
    )
    assert len(sync_judge.prompts) == 2
    assert "SECRET_CONTEXT_MARKER_991" not in sync_judge.prompts[0]
    assert "SECRET_CONTEXT_MARKER_991" in sync_judge.prompts[1]
    assert "It removes every entry." in sync_judge.prompts[1]
    assert scores_sync["faithfulness"] == 1.0
    assert meta_sync["faithfulness_proof"]["extraction_mode"] == "decoupled"

    # Async decoupled execution matches sync
    async_judge = _RecordingTwoStageJudge()
    ev_async = RagEvaluator(judge=async_judge, metrics=["faithfulness"], extraction_mode="decoupled")
    meta_async: dict[str, Any] = {}
    scores_async = asyncio.run(
        ev_async.aevaluate(
            "What does Clear do?",
            "It removes every entry.",
            None,
            [secret_context],
            meta_async,
        )
    )
    assert len(async_judge.prompts) == 2
    assert "SECRET_CONTEXT_MARKER_991" not in async_judge.prompts[0]
    assert "SECRET_CONTEXT_MARKER_991" in async_judge.prompts[1]
    assert scores_async == scores_sync
    assert meta_async["faithfulness_proof"]["extraction_mode"] == "decoupled"

    # Empty Stage 1 extraction falls back cleanly to single-pass
    class _EmptyExtractJudge(BaseJudgeBackend):
        def __init__(self) -> None:
            self.calls = 0

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            self.calls += 1
            if self.calls == 1:
                return 1.0, {"claims": []}
            return 1.0, {
                "claims": [{"claim": "It removes every entry.", "verdict": "SUPPORTED"}],
                "total_claims": 1,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
            }

    fb_judge = _EmptyExtractJudge()
    meta_fb: dict[str, Any] = {}
    RagEvaluator(judge=fb_judge, metrics=["faithfulness"], extraction_mode="decoupled").evaluate(
        "What does Clear do?", "It removes every entry.", None, [secret_context], meta_fb
    )
    assert fb_judge.calls == 2
    assert meta_fb["faithfulness_proof"]["extraction_fallback"] == "single_pass"


def test_bf003_bf004_bf006_advisory_grounding_and_qualifier_diagnostics() -> None:
    from kalibrag.evaluators.rag import (
        detect_answer_grounding_warnings,
        detect_qualifier_warnings,
    )

    # BF-003 (G4): context-only claim invented when answer is partial
    g4_warnings = detect_answer_grounding_warnings(
        answer="It removes every entry.",
        question="What does sync.Map.Clear do?",
        claims=[
            {"claim": "It removes every entry.", "verdict": "SUPPORTED"},
            {"claim": "sync.Map.Clear was introduced in Go 1.23.0.", "verdict": "SUPPORTED"},
        ],
    )
    assert len(g4_warnings) == 1
    assert g4_warnings[0]["claim_index"] == 1
    assert g4_warnings[0]["warning_type"] == "possible_context_leakage"

    # BF-004 + BF-006: qualifier-swap matrix (deleted conditions, modals, boundaries)
    swap_cases = [
        # 4 deleted-condition cases (including MEMERAG 439-shaped hypothetical)
        ("The orbit is 2.4 AU.", "The orbit is 2.4 AU assuming greenhouse gases double."),
        ("Refunds are processed.", "Refunds are processed if the manager approves."),
        ("Users get access.", "Users get access unless the account is suspended."),
        ("Discounts apply.", "Discounts apply only if purchased in advance."),
        # Modal shifts
        ("The job will run nightly.", "The job may run nightly."),
        ("The client must rotate keys.", "The client may rotate keys."),
        ("Teams should archive logs.", "Teams must archive logs."),
        # Boundary / deadline shifts
        ("Submit on Friday.", "Submit before Friday."),
        ("Submit after May 1.", "Submit on May 1."),
        ("Submit by Monday.", "Submit before Monday."),
    ]
    for answer, quote in swap_cases:
        w = detect_qualifier_warnings(
            answer,
            [{"claim": answer, "verdict": "SUPPORTED", "evidence_quote": quote}],
        )
        assert w, f"Expected advisory qualifier warning for answer={answer!r} vs quote={quote!r}"

    # Faithful controls: zero false warnings
    faithful_cases = [
        ("The orbit is 2.4 AU assuming greenhouse gases double.", "The orbit is 2.4 AU assuming greenhouse gases double."),
        ("Refunds are processed if the manager approves.", "Refunds are processed if the manager approves."),
        ("The job may run nightly.", "The job may run nightly."),
        ("Teams must archive logs.", "Teams must archive logs."),
        ("Submit before Friday.", "Submit before Friday."),
        ("Submit on May 1.", "Submit on May 1."),
    ]
    for answer, quote in faithful_cases:
        assert detect_qualifier_warnings(
            answer,
            [{"claim": answer, "verdict": "SUPPORTED", "evidence_quote": quote}],
        ) == []


def test_bf012_four_shape_failure_separation_matrix(tmp_path) -> None:
    """Pin the 4-shape (plus truncated Row 2a) failure-separation matrix on a 5-point policy.

    In v0.3.7:
    - Row 1 (answer omits refund): clean 1.000 proof (4 claims), no recovery or G4 warnings.
    - Row 2a (truncated JSON drop): 1.000 score, separated by BF-001 recovery warning.
    - Row 2b (silent judge drop on complete JSON): 1.000 score, 4 claims recorded in proof
      (full visual separation from Row 1 completes with BF-011/BF-013 expected_points in v0.3.8).
    - Row 3 (refund CONTRADICTED): strict=0.200, proportional=0.800, contradiction_rate=0.200.
    - Row 4 (G4 context-only extra claim): answer_grounding_warnings flags possible_context_leakage.
    """
    from typing import Any

    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.core.report import MarkdownReporter
    from kalibrag.evaluators.rag import RagEvaluator

    policy_ctx = [
        "1. Return window is 30 days. "
        "2. A receipt is required. "
        "3. Sale items are final sale. "
        "4. Refunds go to the original payment method. "
        "5. Exchanges are free within 14 days."
    ]
    full_answer = (
        "Returns are allowed within 30 days. A receipt is required. "
        "Sale items are final sale. Refunds go to the original payment method. "
        "Exchanges are free within 14 days."
    )
    omitted_answer = (
        "Returns are allowed within 30 days. A receipt is required. "
        "Sale items are final sale. Exchanges are free within 14 days."
    )

    four_ok_claims = [
        {"claim": "Returns are allowed within 30 days.", "verdict": "SUPPORTED"},
        {"claim": "A receipt is required.", "verdict": "SUPPORTED"},
        {"claim": "Sale items are final sale.", "verdict": "SUPPORTED"},
        {"claim": "Exchanges are free within 14 days.", "verdict": "SUPPORTED"},
    ]
    row3_claims = four_ok_claims + [
        {
            "claim": "Refunds are issued in store credit only.",
            "verdict": "CONTRADICTED",
            "evidence_quote": "Refunds go to the original payment method.",
        }
    ]
    row4_g4_claims = four_ok_claims + [
        {
            "claim": "Gift receipts expire after 90 calendar days under holiday promo 2026.",
            "verdict": "SUPPORTED",
        }
    ]

    class _StubProofJudge(BaseJudgeBackend):
        def __init__(self, proof: dict[str, Any]) -> None:
            self._proof = proof

        def score(self, prompt: str) -> float:
            return float(self._proof.get("score", 1.0))

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            import copy

            return float(self._proof.get("score", 1.0)), copy.deepcopy(self._proof)

    def _run_row(answer: str, proof: dict[str, Any], mode: str = "strict") -> dict[str, Any]:
        meta: dict[str, Any] = {}
        ev = RagEvaluator(
            judge=_StubProofJudge(proof),
            metrics=["faithfulness", "contradiction_rate"],
            faithfulness_mode=mode,
        )
        scores = ev.evaluate("Summarize the return policy.", answer, None, policy_ctx, meta)
        return {
            "input": "Summarize the return policy.",
            "output": answer,
            "scores": scores,
            "metadata": meta,
        }

    row1 = _run_row(
        omitted_answer,
        {"claims": four_ok_claims, "supported_claims": 4, "ungrounded_claims": 0, "contradicted_claims": 0, "total_claims": 4},
    )
    row2a = _run_row(
        full_answer,
        {
            "claims": four_ok_claims,
            "supported_claims": 4,
            "ungrounded_claims": 0,
            "contradicted_claims": 0,
            "total_claims": 4,
            "salvaged_from_truncated_json": True,
        },
    )
    row2b = _run_row(
        full_answer,
        {"claims": four_ok_claims, "supported_claims": 4, "ungrounded_claims": 0, "contradicted_claims": 0, "total_claims": 4},
    )
    row3_strict = _run_row(
        full_answer,
        {"claims": row3_claims, "supported_claims": 4, "ungrounded_claims": 0, "contradicted_claims": 1, "total_claims": 5},
        mode="strict",
    )
    row3_prop = _run_row(
        full_answer,
        {"claims": row3_claims, "supported_claims": 4, "ungrounded_claims": 0, "contradicted_claims": 1, "total_claims": 5},
        mode="proportional",
    )
    row4 = _run_row(
        omitted_answer,
        {"claims": row4_g4_claims, "supported_claims": 5, "ungrounded_claims": 0, "contradicted_claims": 0, "total_claims": 5},
    )

    # Scores match exact expected matrix values
    assert row1["scores"]["faithfulness"] == 1.0
    assert row2a["scores"]["faithfulness"] == 1.0
    assert row2b["scores"]["faithfulness"] == 1.0
    assert row3_strict["scores"]["faithfulness"] == 0.2
    assert row3_prop["scores"]["faithfulness"] == 0.8
    assert row3_strict["scores"]["contradiction_rate"] == 0.2
    assert row3_strict["metadata"]["rag_diagnostics"]["failure_mode"] == "intrinsic_hallucination"

    # Proof counts & advisory warnings recorded cleanly
    assert row2b["metadata"]["faithfulness_proof"]["total_claims"] == 4
    assert "answer_grounding_warnings" not in row1["metadata"]["faithfulness_proof"]
    assert any(
        w["warning_type"] == "possible_context_leakage"
        for w in row4["metadata"]["faithfulness_proof"]["answer_grounding_warnings"]
    )

    # Report separates Row 2a (truncated) and Row 3 (contradicted) from Row 1
    md_path = tmp_path / "bf012_matrix.md"
    MarkdownReporter().render(
        [row1, row2a, row2b, row3_strict, row4],
        str(md_path),
        run_info={"track": "rag"},
    )
    md = md_path.read_text(encoding="utf-8")
    sections = md.split("### Example ")
    assert len(sections) == 6
    assert "**Recovered proofs (truncated JSON):** 1 / 5" in md
    assert "Recovered from incomplete JSON" not in sections[1]  # Row 1
    assert "Recovered from incomplete JSON" in sections[2]      # Row 2a
    assert "4 claim(s) available for inspection" in sections[2]
    assert "0.200 ❌" in sections[4]                            # Row 3 strict


def test_bf005_decoupled_empty_context_abstention_scores_one() -> None:
    """Regression from live Layer 3 calibration: decoupled mode extracted a pure
    abstention disclaimer as a claim and Stage 2 scored it UNGROUNDED (0.0)."""
    from typing import Any

    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.evaluators.rag import RagEvaluator
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    abstention = "I cannot determine this from the supplied context."
    assert LiteLLMJudge._is_meta_abstention_claim(abstention) is True

    class _DecoupledAbstentionJudge(BaseJudgeBackend):
        def __init__(self) -> None:
            self.calls = 0

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            self.calls += 1
            if self.calls == 1:
                return 1.0, {"claims": [{"claim": abstention}]}
            # Simulate Stage 2 returning UNGROUNDED for the meta-abstention claim
            return LiteLLMJudge._score_from_claims(
                [{"claim": abstention, "verdict": "UNGROUNDED", "evidence_quote": abstention}],
                {},
                mode="strict",
            )

    meta: dict[str, Any] = {}
    ev = RagEvaluator(
        judge=_DecoupledAbstentionJudge(),
        metrics=["faithfulness", "ungrounded_rate"],
        extraction_mode="decoupled",
    )
    scores = ev.evaluate("Who approved the budget?", abstention, None, [], meta)
    assert scores["faithfulness"] == 1.0
    assert scores["ungrounded_rate"] == 0.0
    assert meta["faithfulness_proof"]["claims"][0]["evidence_quote"] is None
