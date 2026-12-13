"""Golden fixture regression suite for recorded/adversarial judge responses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kalibrag.judges.litellm_judge import LiteLLMJudge

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "golden_judge_responses.json"
_FIXTURES: dict[str, Any] = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case",
    _FIXTURES["extract_content_cases"],
    ids=lambda c: c["id"],
)
def test_golden_extract_content_cases(case: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=case["expect_error"]):
        LiteLLMJudge._extract_content(case["response"])


@pytest.mark.parametrize(
    "case",
    _FIXTURES["parse_proof_cases"],
    ids=lambda c: c["id"],
)
def test_golden_parse_proof_cases(case: dict[str, Any]) -> None:
    expected_error = case.get("expect_error")
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            LiteLLMJudge._parse_proof_payload(case["raw"], mode=case.get("mode", "strict"))
        return

    score, proof = LiteLLMJudge._parse_proof_payload(case["raw"], mode=case.get("mode", "strict"))
    assert score == pytest.approx(case["expect_score"], abs=1e-4)

    if "expect_salvaged" in case:
        assert bool(proof.get("salvaged_from_truncated_json", False)) is case["expect_salvaged"]

    counts = case.get("expect_counts")
    if counts:
        assert proof["supported_claims"] == counts["supported"]
        assert proof["ungrounded_claims"] == counts["ungrounded"]
        assert proof["contradicted_claims"] == counts["contradicted"]
