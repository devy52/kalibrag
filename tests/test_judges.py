from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kalibrag.judges.dummy_judge import DummyJudgeBackend
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_dummy_judge_is_deterministic():
    judge = DummyJudgeBackend()
    first = judge.score("same prompt")
    second = judge.score("same prompt")
    assert first == second


def test_dummy_judge_varies_by_prompt():
    judge = DummyJudgeBackend()
    assert judge.score("prompt a") != judge.score("prompt b")


def test_dummy_judge_score_in_range():
    judge = DummyJudgeBackend()
    for prompt in ["a", "b", "some longer prompt text", ""]:
        score = judge.score(prompt)
        assert 0.0 <= score < 1.0


@pytest.mark.parametrize(
    "response_text,expected",
    [
        ('{"score": 0.85, "reasoning": "All key facts match."}', 0.85),
        ('{"score": 0.75, "reasoning": "Covers 3 of 4 claims."}', 0.75),
        ("Score: 0.4", 0.4),
        ("0.85", 0.85),
        ("```json\n{\"score\": 1.0, \"reasoning\": \"complete\"}\n```", 1.0),
        ("The score is 0.72 out of 1.0.", 0.72),
    ],
)
def test_parse_score_handles_structured_and_unambiguous_fallbacks(response_text, expected):
    assert LiteLLMJudge._parse_score(response_text) == expected


def test_parse_score_rejects_regex_collision():
    with pytest.raises(ValueError, match="could not be parsed unambiguously"):
        LiteLLMJudge._parse_score("The answer covers 3 out of 4 claims and is fairly strong.")


@pytest.mark.parametrize("response_text", ["-0.5", "1.01", "NaN", "inf"])
def test_parse_score_rejects_out_of_range_or_non_finite(response_text):
    with pytest.raises(ValueError):
        LiteLLMJudge._parse_score(response_text)


@pytest.mark.parametrize(
    "response_text",
    [
        "I cannot provide a numeric score for this.",
        "",
        "excellent, great job!",
        '{"reasoning": "missing score"}',
        '{"score": "0.8", "reasoning": "string"}',
    ],
)
def test_parse_score_raises_on_invalid_response(response_text):
    with pytest.raises(ValueError):
        LiteLLMJudge._parse_score(response_text)


def test_litellm_judge_requests_structured_json():
    fake_response = {
        "choices": [
            {"message": {"content": '{"score": 0.9, "reasoning": "Good."}'}}
        ]
    }
    fake_litellm = SimpleNamespace(completion=lambda **kwargs: fake_response)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        with patch.object(fake_litellm, "completion", wraps=fake_litellm.completion) as mock_completion:
            judge = LiteLLMJudge(model="gpt-4o-mini")
            score = judge.score("Is this good?")

    assert score == 0.9
    _, kwargs = mock_completion.call_args
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["response_format"] == {"type": "json_object"}
    assert "Is this good?" in kwargs["messages"][0]["content"]
    assert '"score"' in kwargs["messages"][0]["content"]


def test_litellm_judge_falls_back_when_provider_rejects_response_format():
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise RuntimeError("unsupported response_format")
        return {"choices": [{"message": {"content": "Score: 0.8"}}]}

    with patch.dict("sys.modules", {"litellm": SimpleNamespace(completion=completion)}):
        score = LiteLLMJudge(model="local-model").score("prompt")

    assert score == 0.8
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_litellm_judge_passes_through_extra_kwargs():
    fake_response = {"choices": [{"message": {"content": '{"score": 0.5}'}}]}
    fake_litellm = SimpleNamespace(completion=lambda **kwargs: fake_response)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        with patch.object(fake_litellm, "completion", wraps=fake_litellm.completion) as mock_completion:
            judge = LiteLLMJudge(model="gpt-4o-mini", temperature=0.0, max_tokens=10)
            judge.score("prompt")

    _, kwargs = mock_completion.call_args
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 10


def test_explicit_response_format_is_respected():
    fake_response = {"choices": [{"message": {"content": '{"score": 0.5}'}}]}
    fake_litellm = SimpleNamespace(completion=lambda **kwargs: fake_response)
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        with patch.object(fake_litellm, "completion", wraps=fake_litellm.completion) as mock_completion:
            LiteLLMJudge(model="gpt-4o-mini", response_format={"type": "json_schema"}).score("prompt")

    _, kwargs = mock_completion.call_args
    assert kwargs["response_format"] == {"type": "json_schema"}


def test_litellm_judge_retries_transient_failures_and_succeeds():
    class Timeout(Exception):
        pass

    calls = 0

    def completion(**kwargs):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise Timeout("Request timed out")
        return {"choices": [{"message": {"content": '{"score": 0.95, "reasoning": "ok"}'}}]}

    fake_litellm = SimpleNamespace(
        completion=completion,
        exceptions=SimpleNamespace(Timeout=Timeout),
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        judge = LiteLLMJudge(model="gpt-4o-mini", max_retries=3, retry_base_delay=0.001)
        score = judge.score("prompt")

    assert score == 0.95
    assert calls == 3


def test_litellm_judge_cache_fingerprint():
    judge = LiteLLMJudge(model="gpt-4o-mini", temperature=0.7)
    assert judge.cache_fingerprint == {"temperature": 0.7}


def test_parse_proof_payload_all_supported_scores_one():
    raw = """{
      "claims": [
        {"claim": "A is 1", "verdict": "SUPPORTED", "evidence_quote": "A is 1", "reasoning": "direct"},
        {"claim": "B is 2", "verdict": "SUPPORTED", "evidence_quote": "B is 2", "reasoning": "direct"}
      ],
      "score": 1.0,
      "reasoning": "All supported"
    }"""
    score, proof = LiteLLMJudge._parse_proof_payload(raw)
    assert score == 1.0
    assert proof["claim_support_ratio"] == 1.0
    assert proof["supported_claims"] == 2
    assert proof["ungrounded_claims"] == 0
    assert proof["contradicted_claims"] == 0


def test_parse_proof_payload_penalizes_partial_hallucinations_below_half():
    raw = """{
      "claims": [
        {"claim": "C1", "verdict": "SUPPORTED", "evidence_quote": "q1", "reasoning": "ok"},
        {"claim": "C2", "verdict": "SUPPORTED", "evidence_quote": "q2", "reasoning": "ok"},
        {"claim": "C3", "verdict": "SUPPORTED", "evidence_quote": "q3", "reasoning": "ok"},
        {"claim": "C4", "verdict": "UNGROUNDED", "evidence_quote": null, "reasoning": "missing"}
      ],
      "score": 0.75,
      "reasoning": "3 of 4"
    }"""
    score, proof = LiteLLMJudge._parse_proof_payload(raw)
    assert score < 0.5
    assert proof["claim_support_ratio"] == 0.75
    assert proof["supported_claims"] == 3
    assert proof["ungrounded_claims"] == 1


def test_parse_proof_payload_salvages_truncated_json_claims():
    truncated = (
        '{"claims": ['
        '{"claim": "Fact 1", "verdict": "SUPPORTED", "evidence_quote": "q1", "reasoning": "r1"}, '
        '{"claim": "Fact 2", "verdict": "CONTRADICTED", "evidence_quote": "q2", "reasoning": "r2"}, '
        '{"claim": "Fact 3", "verdict": "SUPP'
    )
    score, proof = LiteLLMJudge._parse_proof_payload(truncated)
    assert proof.get("salvaged_from_truncated_json") is True
    assert proof["total_claims"] == 2
    assert proof["supported_claims"] == 1
    assert proof["contradicted_claims"] == 1
    assert score == pytest.approx(0.125)


@pytest.mark.parametrize(
    "prose",
    [
        "Let me check. The answer is not CONTRADICTED by the context; every claim is supported.",
        "Let us check each claim:\n1: CONTRADICTED\n2: SUPPORTED\n3: UNGROUNDED",
    ],
)
def test_parse_proof_payload_rejects_freeform_reasoning_prose(prose):
    with pytest.raises(ValueError, match="could not be parsed unambiguously"):
        LiteLLMJudge._parse_proof_payload(prose)


def test_extract_content_rejects_empty_content_with_reasoning_content():
    response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "reasoning_content": '{"claims": [{"claim": "x", "verdict": "SUPPORTED"}]}',
                }
            }
        ]
    }
    with pytest.raises(ValueError, match="Judge response content was empty"):
        LiteLLMJudge._extract_content(response)


def test_hedged_factual_claim_is_not_masked_as_abstention():
    import json

    payload = json.dumps(
        {
            "claims": [
                {
                    "claim": "Based on the given passages, it appears the tower was completed in 1999",
                    "verdict": "UNGROUNDED",
                }
            ]
        }
    )
    score, proof = LiteLLMJudge._parse_proof_payload(payload, mode="strict")
    assert score == 0.0
    assert proof["ungrounded_claims"] == 1
    assert proof["supported_claims"] == 0

    mixed_payload = json.dumps(
        {
            "claims": [
                {
                    "claim": "The context does not mention the year, but it appears it was built in 1999",
                    "verdict": "UNGROUNDED",
                }
            ]
        }
    )
    mixed_score, mixed_proof = LiteLLMJudge._parse_proof_payload(mixed_payload, mode="strict")
    assert mixed_score == 0.0
    assert mixed_proof["ungrounded_claims"] == 1


def test_format_graph_facts_resolves_multihop_placeholders():
    from kalibrag.evaluators.rag import _format_graph_facts

    raw_triples = [
        "[graph] (:Miquette_Giraudy)-[:DESCRIBES]->(:Entity {name: 'Miquette Giraudy'})",
        "[graph] (:Green)-[:PERFORMER]->(:Steve_Hillage)",
        "[graph] (:#1)-[:SPOUSE]->(:Miquette_Giraudy)",
    ]
    formatted = _format_graph_facts(raw_triples)
    assert len(formatted) == 3
    assert "(:Steve_Hillage)-[:SPOUSE]->(:Miquette_Giraudy)" in formatted[2]
    assert "Knowledge Graph Fact: Steve Hillage spouse: Miquette Giraudy" in formatted[2]


def test_looks_complete_claims_json_and_strip_code_fence_linear_time():
    """Guard against ReDoS backtracking flagged by CodeQL and SonarCloud."""
    from kalibrag.judges.litellm_judge import _looks_complete_claims_json

    assert _looks_complete_claims_json('{"claims": [{"claim": "x"}]}') is True
    assert _looks_complete_claims_json('{"claims": [{"claim": "x"}], "notes": "a, b", "ok": true}') is True
    assert _looks_complete_claims_json('{"claims": [{"claim": "x"}], "notes": "trunc') is False
    assert _looks_complete_claims_json('{"claims": [{"claim": "x"}], "meta": {"a": 1}}') is False
    # Exact CodeQL/SonarCloud backtracking payload must finish instantaneously.
    adversarial = "]" + ',"":' * 2000 + "}"
    assert _looks_complete_claims_json(adversarial) is True
    assert _looks_complete_claims_json(adversarial[:-1]) is False

    assert LiteLLMJudge._strip_code_fence('```json\n{"score": 1.0}\n```') == '{"score": 1.0}'
    assert LiteLLMJudge._strip_code_fence('```{"score": 1.0}```') == '{"score": 1.0}'
    assert LiteLLMJudge._strip_code_fence('```json {"score": 1.0}```') == 'json {"score": 1.0}'
    assert LiteLLMJudge._strip_code_fence('```\n```') == ""
    assert LiteLLMJudge._strip_code_fence('```a```b```') == '```a```b```'





