"""Focused regression tests for v0.8.0 Phase A (BF-026 and BF-027).

Purpose:
    Verifies ``answer_correctness`` reasoning persistence (sync, async, blank
    omission, and ``score()``-only custom judge fallback) and opt-in bounded
    retries on incomplete decoupled verification (validation, cache-bypass
    retry prompt, retry metadata flags, and fail-closed exhaustion).
Inputs / Outputs:
    Uses in-memory stub judges and ``tmp_path``; zero network or LLM calls.
Architecture Fit:
    Offline unit tests protecting ``BF-026`` and ``BF-027`` invariants.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.cache import CachingJudgeBackend, FileCache
from kalibrag.evaluators.rag import RagEvaluator


class _ScoreOnlyJudge(BaseJudgeBackend):
    """Minimal custom judge implementing only ``score()``."""

    def __init__(self, value: float = 0.75) -> None:
        self.value = value

    def score(self, prompt: str) -> float:
        return self.value


class _ScriptedProofJudge(BaseJudgeBackend):
    """Deterministic proof judge recording every prompt passed to it."""

    def __init__(self, responses: list[tuple[float, dict[str, Any]]]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def score(self, prompt: str) -> float:
        score, _ = self.score_with_proof(prompt)
        return score

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        self.prompts.append(prompt)
        return self._responses.pop(0)

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        return self.score_with_proof(prompt)


def test_answer_correctness_persists_reasoning_sync_and_async() -> None:
    """BF-026: Non-empty reasoning is saved under metadata in sync and async runs."""
    sync_judge = _ScriptedProofJudge(
        [(0.8, {"score": 0.8, "reasoning": "  Matches date and owner.  "})]
    )
    meta_sync: dict[str, Any] = {}
    scores_sync = RagEvaluator(judge=sync_judge, metrics=["answer_correctness"]).evaluate(
        "When?", "Jan 5, Riley", "Jan 5 by Riley", ["Jan 5 by Riley"], meta_sync
    )
    assert scores_sync["answer_correctness"] == 0.8
    assert meta_sync["answer_correctness_reasoning"] == "Matches date and owner."

    async_judge = _ScriptedProofJudge(
        [(0.2, {"score": 0.2, "reasoning": "Wrong percentage (30% vs 35-50%)."})]
    )
    meta_async: dict[str, Any] = {}
    scores_async = asyncio.run(
        RagEvaluator(judge=async_judge, metrics=["answer_correctness"]).aevaluate(
            "Share?", "30%", "35-50%", ["35-50%"], meta_async
        )
    )
    assert scores_async["answer_correctness"] == 0.2
    assert meta_async["answer_correctness_reasoning"] == "Wrong percentage (30% vs 35-50%)."


def test_answer_correctness_omits_blank_reasoning_and_supports_score_only_judge() -> None:
    """BF-026: Blank reasoning is omitted and score()-only custom judges keep working."""
    blank_judge = _ScriptedProofJudge([(0.5, {"score": 0.5, "reasoning": "   "})])
    meta_blank: dict[str, Any] = {}
    RagEvaluator(judge=blank_judge, metrics=["answer_correctness"]).evaluate(
        "Q", "A", "Ref", ["Ref"], meta_blank
    )
    assert "answer_correctness_reasoning" not in meta_blank

    meta_legacy: dict[str, Any] = {}
    scores = RagEvaluator(judge=_ScoreOnlyJudge(0.9), metrics=["answer_correctness"]).evaluate(
        "Q", "A", "Ref", ["Ref"], meta_legacy
    )
    assert scores["answer_correctness"] == 0.9
    assert "answer_correctness_reasoning" not in meta_legacy


@pytest.mark.parametrize("bad_value", [-1, True, False, 1.5, "1"])
def test_verification_retries_rejects_invalid_values(bad_value: Any) -> None:
    """BF-027: verification_retries enforces non-negative non-bool ints."""
    with pytest.raises(ValueError, match="verification_retries"):
        RagEvaluator(judge=_ScoreOnlyJudge(), verification_retries=bad_value)


def test_decoupled_verification_retry_recovers_and_bypasses_cache(tmp_path: Path) -> None:
    """BF-027: Retry alters the prompt to bypass cached bad attempt 1 and flags proof."""
    extracted = {"claims": [{"claim": "A."}, {"claim": "B."}]}
    incomplete = {"claims": [{"claim_id": "1", "claim": "A.", "verdict": "SUPPORTED"}]}
    complete = {
        "claims": [
            {"claim_id": "1", "claim": "A.", "verdict": "SUPPORTED", "evidence_quote": "A."},
            {"claim_id": "2", "claim": "B.", "verdict": "SUPPORTED", "evidence_quote": "B."},
        ]
    }
    raw_judge = _ScriptedProofJudge([(1.0, extracted), (1.0, incomplete), (1.0, complete)])
    cached_judge = CachingJudgeBackend(raw_judge, FileCache(str(tmp_path)))
    ev = RagEvaluator(
        judge=cached_judge,
        metrics=["faithfulness"],
        extraction_mode="decoupled",
        verification_retries=1,
    )
    meta: dict[str, Any] = {}
    scores = ev.evaluate("Q", "A. B.", None, ["A. B."], meta)
    assert scores["faithfulness"] == 1.0
    assert len(raw_judge.prompts) == 3
    assert "RETRY NOTICE:" in raw_judge.prompts[2]
    assert meta["faithfulness_proof"]["verification_retried"] is True
    assert meta["faithfulness_proof"]["verification_attempts"] == 2
    assert meta["faithfulness_proof"]["extraction_mode"] == "decoupled"


def test_decoupled_verification_retry_async_and_fail_closed_exhaustion() -> None:
    """BF-027: Async retry succeeds when attempt 2 is valid; fails closed if still incomplete."""
    extracted = {"claims": [{"claim": "A."}, {"claim": "B."}]}
    incomplete = {"claims": [{"claim_id": "1", "claim": "A.", "verdict": "SUPPORTED"}]}
    complete = {
        "claims": [
            {"claim_id": "1", "claim": "A.", "verdict": "SUPPORTED", "evidence_quote": "A."},
            {"claim_id": "2", "claim": "B.", "verdict": "CONTRADICTED", "evidence_quote": "not B."},
        ]
    }
    ok_judge = _ScriptedProofJudge([(1.0, extracted), (1.0, incomplete), (0.0, complete)])
    meta: dict[str, Any] = {}
    scores = asyncio.run(
        RagEvaluator(
            judge=ok_judge,
            metrics=["faithfulness"],
            extraction_mode="decoupled",
            verification_retries=1,
        ).aevaluate("Q", "A. B.", None, ["A. not B."], meta)
    )
    # 1 SUPPORTED + 1 CONTRADICTED in strict mode recomputes to 0.125 (0.5 * 0.25).
    assert scores["faithfulness"] == 0.125
    assert meta["faithfulness_proof"]["verification_retried"] is True

    # Two incomplete responses exhaust verification_retries=1 and fail closed.
    bad_judge = _ScriptedProofJudge([(1.0, extracted), (1.0, incomplete), (1.0, incomplete)])
    with pytest.raises(ValueError, match="Incomplete verification"):
        RagEvaluator(
            judge=bad_judge,
            metrics=["faithfulness"],
            extraction_mode="decoupled",
            verification_retries=1,
        ).evaluate("Q", "A. B.", None, ["A. B."], {})
    assert len(bad_judge.prompts) == 3

    # Default verification_retries=0 makes exactly 2 calls (extract + 1 verify).
    default_judge = _ScriptedProofJudge([(1.0, extracted), (1.0, incomplete)])
    with pytest.raises(ValueError, match="Incomplete verification"):
        RagEvaluator(
            judge=default_judge,
            metrics=["faithfulness"],
            extraction_mode="decoupled",
        ).evaluate("Q", "A. B.", None, ["A. B."], {})
    assert len(default_judge.prompts) == 2

    # Claim text tampering is NOT retried even when verification_retries=1.
    tampered = {
        "claims": [
            {"claim_id": "1", "claim": "A.", "verdict": "SUPPORTED"},
            {"claim_id": "2", "claim": "TAMPERED.", "verdict": "SUPPORTED"},
        ]
    }
    tamper_judge = _ScriptedProofJudge([(1.0, extracted), (1.0, tampered)])
    with pytest.raises(ValueError, match="Verification changed"):
        RagEvaluator(
            judge=tamper_judge,
            metrics=["faithfulness"],
            extraction_mode="decoupled",
            verification_retries=1,
        ).evaluate("Q", "A. B.", None, ["A. B."], {})
    assert len(tamper_judge.prompts) == 2


def test_answer_correctness_prompt_v2_contract_keeps_proof_prompt_frozen() -> None:
    """BF-025 / ADR-027: answer_correctness v2.0.0 rules present while PROOF_PROMPT_VERSION stays 2.5.0."""
    from kalibrag.evaluators.rag import (
        ANSWER_CORRECTNESS_PROMPT_VERSION,
        PROOF_PROMPT_VERSION,
        _ANSWER_CORRECTNESS_PROMPT,
    )

    assert ANSWER_CORRECTNESS_PROMPT_VERSION == "2.0.0"
    assert PROOF_PROMPT_VERSION == "2.5.0"
    assert "Extra consistent details not mentioned in the ground-truth reference are NOT errors" in _ANSWER_CORRECTNESS_PROMPT
    assert "outside the reference's stated range or bounds, ARE factual errors" in _ANSWER_CORRECTNESS_PROMPT

