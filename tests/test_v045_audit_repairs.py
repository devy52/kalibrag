"""Regression tests for v0.4.5 full-package audit repairs (Waves 1-4)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from kalibrag import evaluate
from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.adapters.static import StaticAdapter
from kalibrag.core.context import normalize_context
from kalibrag.core.dataset import load_dataset, to_eval_examples
from kalibrag.core.telemetry import format_openinference_span
from kalibrag.evaluators.retrieval import RetrievalEvaluator


# ---------------------------------------------------------------------------
# Wave 1 — Adapters, context alignment, dataset loading
# ---------------------------------------------------------------------------


def test_w1_python_callable_unpacks_tuple_returns() -> None:
    def run_lcel(question: str):
        return "Refunds take 30 days.", ["Refunds are accepted within 30 days."]

    res = PythonCallableAdapter(run_lcel).run("What is the refund policy?")
    assert res.output == "Refunds take 30 days."
    assert res.context == ["Refunds are accepted within 30 days."]

    def run_3tuple(question: str):
        return "Answer", [{"text": "Chunk 1", "id": "c1"}], {"source": "rag"}

    res3 = PythonCallableAdapter(run_3tuple).run("Q?")
    assert res3.output == "Answer"
    assert res3.context == ["Chunk 1"]
    assert res3.metadata["source"] == "rag"
    assert res3.metadata["context_metadata"] == [{"id": "c1"}]


def test_w1_python_callable_does_not_pass_metadata_to_unrelated_default_param() -> None:
    def answer_query(question: str, top_k: int = 5) -> str:
        return f"Fetched {top_k + 1} chunks for {question}"

    res = evaluate(
        [{"input": "KalibRAG", "reference": "Fetched 6 chunks for KalibRAG"}],
        track="text_similarity",
        adapter="callable",
        adapter_config={"fn": answer_query},
        on_error="record",
    )
    assert res.passed is True
    assert res.per_example[0].get("error") is None

    def with_meta(question: str, metadata: dict | None = None) -> str:
        return f"{question}:{metadata.get('tag') if metadata else ''}"

    res2 = PythonCallableAdapter(with_meta).run("Q", {"tag": "v1"})
    assert res2.output == "Q:v1"


def test_w1_normalize_context_str_aligns_metadata_and_telemetry() -> None:
    texts, metas = normalize_context("Single passage")
    assert texts == ["Single passage"]
    assert metas == [{}]

    adapter = HttpAdapter("http://127.0.0.1:8000/ask", context_key=["summary", "citations"])
    resp = adapter._parse_response(
        json.dumps(
            {
                "answer": "Use braces.",
                "summary": "Unrelated overview string.",
                "citations": [{"excerpt": "Path params use braces.", "chunkId": "c-101"}],
            }
        ).encode(),
        latency_ms=1.0,
    )
    scores = RetrievalEvaluator(k=1).evaluate(
        "How?",
        resp.output,
        None,
        resp.context,
        {**(resp.metadata or {}), "relevant_chunks": ["c-101"]},
    )
    assert scores["precision_at_k"] == 0.0
    assert scores["mrr"] == 0.0

    span = format_openinference_span(
        {"id": "1", "input": "Q", "output": "A", "context": "Single passage"}
    )
    assert span["attributes"].get("retrieval.documents") == [
        {"document.content": "Single passage"}
    ]


def test_w1_dataframe_nan_and_csv_blank_cells(tmp_path) -> None:
    class FakeDF:
        def to_dict(self, orient: str = "records"):
            return [
                {"input": "Q1", "reference": "4", "gold_label": 1.0},
                {"input": "Q2", "reference": float("nan"), "gold_label": float("nan")},
            ]

    examples = to_eval_examples(FakeDF())
    assert examples[0].reference == "4"
    assert examples[0].metadata["ground_truth_label"] == 1
    assert examples[1].reference is None
    assert "ground_truth_label" not in examples[1].metadata

    class InvalidLabelDF:
        def to_dict(self, orient: str = "records"):
            return [{"input": "Q1", "gold_label": "maybe"}]

    with pytest.raises(ValueError, match="gold_label"):
        to_eval_examples(InvalidLabelDF())

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("id,input,context,metadata,gold_label\n,Q1,,,\n,Q2,,,\n", encoding="utf-8")
    csv_examples = load_dataset(str(csv_path))
    assert len({e.id for e in csv_examples}) == 2
    assert csv_examples[0].context is None
    assert csv_examples[0].metadata == {}


def test_w1_http_get_uses_query_params_and_validates_timeout() -> None:
    for bad_timeout in (False, True, 0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            HttpAdapter("http://127.0.0.1:8000/search", timeout=bad_timeout)

    adapter = HttpAdapter("http://127.0.0.1:8000/search", method="GET", input_key="q", timeout=5)
    resp = MagicMock()
    resp.read.return_value = b'{"answer": "ok"}'
    resp.__enter__.return_value = resp
    with patch("urllib.request.urlopen", return_value=resp) as mock_open:
        adapter.run("hello world")
        req = mock_open.call_args.args[0]
        assert req.full_url == "http://127.0.0.1:8000/search?q=hello+world"
        assert req.data is None
        assert mock_open.call_args.kwargs["timeout"] == 5.0


def test_w1_static_adapter_coerces_non_string_output() -> None:
    assert StaticAdapter().run("Year?", {"precomputed_output": 1889}) == "1889"
    assert StaticAdapter().run("Empty?", {"precomputed_output": None}) == ""


# ---------------------------------------------------------------------------
# Wave 2 — Judges, cache safety, secret scrubbing, rate limiter
# ---------------------------------------------------------------------------


def test_w2_closed_fence_and_score_pattern_parsing() -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    assert LiteLLMJudge._parse_score("```1.0```") == 1.0
    assert LiteLLMJudge._parse_score("```score: 0.85```") == 0.85
    assert LiteLLMJudge._parse_score("```json\n{\"score\": 0.75}\n```") == 0.75
    assert LiteLLMJudge._parse_score("score: 0.8") == 0.8
    assert LiteLLMJudge._parse_score("Score is 0.8") == 0.8
    assert LiteLLMJudge._parse_score("score=0.8") == 0.8
    for bad in ("Score: 1/10", "Score: 1.0e-2", "Score: 1.5pts", "I cannot score 1 of the claims."):
        with pytest.raises(ValueError):
            LiteLLMJudge._parse_score(bad)


def test_w2_unclosed_think_escalates_and_never_scores_draft() -> None:
    from types import SimpleNamespace
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    calls: list[int] = []

    def fake_completion(**kwargs):
        calls.append(kwargs["max_tokens"])
        return {
            "choices": [
                {
                    "message": {"content": "<think>Draft score: 0.9, wait wrong"},
                    "finish_reason": "length",
                }
            ]
        }

    with patch.dict("sys.modules", {"litellm": SimpleNamespace(completion=fake_completion)}):
        with pytest.raises(ValueError, match="empty"):
            LiteLLMJudge(model="qwen3.5-9b").score("Evaluate")
    assert calls == [8192, 16384]


def test_w2_salvage_rejects_malformed_complete_and_handles_claim_id_first() -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    malformed_complete = (
        '{"claims": ['
        '{"claim": "Returns 30 days.", "verdict": "SUPPORTED"}, '
        '{"claim": "The "instant" refund is free.", "verdict": "CONTRADICTED"}'
        '], "score": 0.125}'
    )
    with pytest.raises(ValueError):
        LiteLLMJudge._parse_proof_payload(malformed_complete)

    truncated_stage2 = (
        '{"claims": ['
        '{"claim_id": "1", "claim": "30-day window.", "verdict": "SUPPORTED"}, '
        '{"claim_id": "2", "claim": "No receipt needed.", "verdict": "CONTRADICTED", "evidence_quote": "req'
    )
    score, proof = LiteLLMJudge._parse_proof_payload(truncated_stage2)
    assert proof.get("salvaged_from_truncated_json") is True
    assert len(proof["claims"]) == 2
    assert score < 0.5


def test_w2_compound_meta_abstention_not_promoted() -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    payload = json.dumps(
        {
            "claims": [
                {
                    "claim": "The context does not mention the year and the tower was built in 1999.",
                    "verdict": "UNGROUNDED",
                }
            ]
        }
    )
    score, proof = LiteLLMJudge._parse_proof_payload(payload, mode="strict")
    assert score == 0.0
    assert proof["ungrounded_claims"] == 1


def test_w2_rate_limiter_coupled_rpm_tpm_no_double_burst() -> None:
    from kalibrag.core.rate_limiter import TokenBucketRateLimiter

    now = [0.0]
    limiter = TokenBucketRateLimiter(
        requests_per_minute=10.0,
        tokens_per_minute=100.0,
        clock=lambda: now[0],
        sleep_fn=lambda s: None,
    )
    fire_times = [now[0] + limiter.acquire(200 if i == 0 else 1) for i in range(10)]
    now[0] = 66.0
    fire_times += [now[0] + limiter.acquire(1) for _ in range(10)]
    in_window = [t for t in fire_times if 60.0 <= t < 120.0]
    assert len(in_window) <= 10


def test_w2_cache_fingerprint_scrubs_secrets_and_corrupt_proof_is_miss(tmp_path) -> None:
    from kalibrag.core.cache import CachingJudgeBackend, FileCache, cache_key
    from kalibrag.judges.dummy_judge import DummyJudgeBackend
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    j1 = LiteLLMJudge(
        model="gpt-4o-mini",
        openai_api_key="sk-secret-A",
        vertex_credentials='{"private_key":"k1"}',
        api_base="https://svc:PASS1@proxy.local/v1",
    )
    j2 = LiteLLMJudge(
        model="gpt-4o-mini",
        openai_api_key="sk-secret-B",
        vertex_credentials='{"private_key":"k2"}',
        api_base="https://svc:PASS2@proxy.local/v1",
    )
    fp_str = str(j1.cache_fingerprint)
    assert "sk-secret-A" not in fp_str
    assert "k1" not in fp_str
    assert "PASS1" not in fp_str
    assert cache_key("LiteLLMJudge", j1.model, "P", j1.cache_fingerprint) == cache_key(
        "LiteLLMJudge", j2.model, "P", j2.cache_fingerprint
    )
    # Delimiter collision eliminated via JSON encoding
    assert cache_key("LiteLLMJudge", "m", 'X|{"temperature": 0.7}', None) != cache_key(
        "LiteLLMJudge", "m", "X", {"temperature": 0.7}
    )

    fc = FileCache(tmp_path)
    backend = CachingJudgeBackend(DummyJudgeBackend(), fc, model="dummy")
    key = backend._key_for("prompt", call_kind="proof")
    (tmp_path / f"{key}.json").write_text('{"proof": {"claims": []}}', encoding="utf-8")
    score, _ = backend.score_with_proof("prompt")
    assert 0.0 <= score <= 1.0
    assert backend.misses == 1
    assert backend.hits == 0


def test_w2_response_format_kept_on_temperature_error_and_pricing_check() -> None:
    from types import SimpleNamespace
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    seen: list[dict] = []

    def fake_completion(**kwargs):
        seen.append(dict(kwargs))
        if "temperature" in kwargs:
            raise RuntimeError(
                "Error code: 400 - Unsupported parameter: 'temperature' is not supported with this model."
            )
        return {"choices": [{"message": {"content": '{"score": 0.9}'}}]}

    with patch.dict("sys.modules", {"litellm": SimpleNamespace(completion=fake_completion)}):
        assert LiteLLMJudge(model="o3-mini").score("Evaluate") == 0.9
    assert "response_format" in seen[1]

    ollama_mod = SimpleNamespace(
        model_cost={},
        get_model_info=lambda m: {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
    )
    none_mod = SimpleNamespace(
        model_cost={"nvidia_nim/unpriced": {"input_cost_per_token": None, "output_cost_per_token": None}},
    )
    assert LiteLLMJudge._model_has_known_token_pricing("ollama/qwen3.5", ollama_mod) is True
    assert LiteLLMJudge._model_has_known_token_pricing("nvidia_nim/unpriced", none_mod) is False


def test_w2_ensemble_empty_models_salvage_and_duplicate_pairs() -> None:
    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.judges.ensemble_judge import EnsembleJudge
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    with pytest.raises(ValueError, match="at least one model"):
        EnsembleJudge(models=[])

    class _Member(BaseJudgeBackend):
        def __init__(self, model: str, score: float, salvaged: bool = False):
            self.model, self._score, self._salvaged = model, score, salvaged

        def score(self, prompt: str) -> float:
            return self._score

        def score_with_proof(self, prompt: str):
            p = {"claims": [{"claim": "A.", "verdict": "SUPPORTED"}]}
            if self._salvaged:
                p["salvaged_from_truncated_json"] = True
            return self._score, p

    ens = EnsembleJudge(judges=[_Member("dup", 1.0, salvaged=True), _Member("dup", 0.0), _Member("other", 1.0)])
    _, proof = ens.score_with_proof("p")
    assert proof.get("salvaged_from_truncated_json") is True
    summary = ens.agreement_summary()
    assert len(summary["pairwise_cohens_kappa"]) == 3
    assert "dup#0_vs_other" in summary["pairwise_cohens_kappa"]
    assert LiteLLMJudge._parse_proof_payload('{"claims": []}') == (0.0, {"claims": []})
