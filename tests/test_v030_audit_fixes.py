"""Regression tests covering every v0.3.0 audit fix across judges, evaluators, core, CLI, and SDK."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kalibrag.adapters.graphrag_adapters import from_neo4j_records
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.api import _compute_framework_stats, compare
from kalibrag.cli import ConfigError, _build_run_info, _run_from_config, cmd_compare, cmd_run
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.cache import CachingJudgeBackend, FileCache
from kalibrag.core.calibration import ConformalCalibrator
from kalibrag.core.config import EvalConfig, ThresholdConfig
from kalibrag.core.dataset import EvalExample, to_eval_examples
from kalibrag.core.rate_limiter import TokenBucketRateLimiter, _Bucket
from kalibrag.core.report import HTMLReporter, JSONReporter, MarkdownReporter
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import EvalResult
from kalibrag.evaluators.generic import _FLUENCY_PROMPT, _QUALITY_PROMPT
from kalibrag.evaluators.rag import RagEvaluator
from kalibrag.evaluators.retrieval import RetrievalEvaluator
from kalibrag.evaluators.text_similarity import TextSimilarityEvaluator
from kalibrag.judges.ensemble_judge import EnsembleJudge
from kalibrag.judges.litellm_judge import LiteLLMJudge
from kalibrag.pytest_plugin import assert_faithful, assert_rag_quality


class _StubProofJudge(BaseJudgeBackend):
    def __init__(
        self,
        *,
        model: str = "stub-judge",
        faithfulness_mode: str = "strict",
        hallucination_penalty: float = 0.5,
        calls: list[dict[str, Any]] | None = None,
    ) -> None:
        self.model = model
        self.faithfulness_mode = faithfulness_mode
        self.hallucination_penalty = hallucination_penalty
        self.calls = calls if calls is not None else []

    def score(self, prompt: str) -> float:
        return 0.88

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        self.calls.append({"prompt": prompt})
        return 1.0, {
            "score": 1.0,
            "claim_support_ratio": 1.0,
            "supported_claims": 1,
            "ungrounded_claims": 0,
            "contradicted_claims": 0,
            "claims": [{"claim": "Claim", "verdict": "SUPPORTED"}],
        }


def test_litellm_judge_think_fences_redaction_and_penalty_validation() -> None:
    judge = LiteLLMJudge(
        model="gpt-4o-mini",
        api_key="super-secret-key",
        extra_headers={"Authorization": "Bearer secret"},
        temperature=0.0,
    )
    fp = judge.cache_fingerprint
    assert "api_key" not in fp
    assert "extra_headers" not in fp
    assert fp["temperature"] == 0.0

    # Think tags + markdown code fence inside _parse_proof_payload
    fenced_payload = (
        "<think>Deliberation about numeric 0.1 and claim 99.</think>\n"
        "```json\n"
        '{"claims": [{"claim": "Water boils at 100C.", "verdict": "SUPPORTED"}], '
        '"score": 1.0, "reason": "Verified"}\n'
        "```"
    )
    score, proof = judge._parse_proof_payload(fenced_payload, mode="strict", hallucination_penalty=0.5)
    assert score == 1.0
    assert proof["supported_claims"] == 1

    # Scalar _parse_score ignores numbers inside <think> and strips code fences
    raw_scalar = "<think>Not 0.1 or score: 0.2</think>\n```json\n{\"score\": 0.85}\n```"
    assert judge._parse_score(raw_scalar) == pytest.approx(0.85)

    # Truncated JSON salvage strips think block & fence before scanning claims array
    truncated = (
        '<think>Reasoning before JSON</think>\n```json\n'
        '{"claims": [{"claim": "Fact A", "verdict": "SUPPORTED"}, {"claim": "Partial'
    )
    salvaged = judge._salvage_truncated_claims(truncated)
    assert salvaged == [{"claim": "Fact A", "verdict": "SUPPORTED"}]
    sc_salv, pr_salv = judge._parse_proof_payload(
        truncated, mode="strict", hallucination_penalty=0.5
    )
    assert sc_salv == 1.0
    assert pr_salv["salvaged_from_truncated_json"] is True

    for bad in (float("nan"), -0.1, 1.1, True):
        with pytest.raises(ValueError, match="hallucination_penalty"):
            LiteLLMJudge(model="gpt-4o-mini", hallucination_penalty=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="hallucination_penalty"):
            LiteLLMJudge.compute_calibrated_score(1, 0, 0, mode="penalized", hallucination_penalty=bad)  # type: ignore[arg-type]


def test_ensemble_fingerprint_cache_replay_and_rag_claim_rates(tmp_path: Path) -> None:
    m1 = _StubProofJudge(model="m1")
    m2 = _StubProofJudge(model="m2")
    m1.cache_fingerprint = {"api_key": "secret1", "temperature": 0.0}  # type: ignore[attr-defined]
    m2.cache_fingerprint = {"token": "secret2", "temperature": 0.2}  # type: ignore[attr-defined]

    ens = EnsembleJudge(judges=[m1, m2])
    fp = ens.cache_fingerprint
    assert len(fp["member_fingerprints"]) == 2
    assert "api_key" not in fp["member_fingerprints"][0]
    assert "token" not in fp["member_fingerprints"][1]

    # Cache hit replays history into fresh EnsembleJudge
    cache = FileCache(str(tmp_path / "cache"))
    wrapped1 = CachingJudgeBackend(ens, cache, model="ensemble")
    sc1, pr1 = wrapped1.score_with_proof("Prompt X")
    assert sc1 == 1.0
    assert ens.agreement_summary()["num_items"] == 1

    ens2 = EnsembleJudge(judges=[_StubProofJudge(model="m1"), _StubProofJudge(model="m2")])
    wrapped2 = CachingJudgeBackend(ens2, cache, model="ensemble")
    sc2, pr2 = wrapped2.score_with_proof("Prompt X")
    assert sc2 == sc1
    assert pr2["ensemble"]["ordered_member_scores"] == [1.0, 1.0]
    assert ens2.agreement_summary()["num_items"] == 1

    # RagEvaluator computes averaged ensemble claim_support_ratio/contradiction_rate/ungrounded_rate
    class _MixedEnsJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            return 0.5

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return 0.5, {
                "score": 0.5,
                "claims": [],
                "ensemble": {
                    "member_claim_support_ratios": [1.0, 0.5],
                    "member_contradiction_rates": [0.0, 0.5],
                    "member_ungrounded_rates": [0.0, 0.0],
                },
            }

    rag = RagEvaluator(
        judge=_MixedEnsJudge(),
        metrics=["faithfulness", "claim_support_ratio", "contradiction_rate", "ungrounded_rate"],
    )
    scores = rag.evaluate("q", "a", None, ["ctx"], None)
    assert scores["faithfulness"] == 0.5
    assert scores["claim_support_ratio"] == pytest.approx(0.75)
    assert scores["contradiction_rate"] == pytest.approx(0.25)
    assert scores["ungrounded_rate"] == pytest.approx(0.0)


def test_conformal_calibrator_finite_sample_fallback_and_label_validation() -> None:
    cal = ConformalCalibrator(alpha=0.1)
    cal.fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])  # n_neg=2, n_pos=2 -> ceil(3*0.9)=3 > 2 -> q=1.0
    assert cal.predict_set(0.5) == {0, 1}

    with pytest.raises(ValueError, match="binary integer label"):
        ConformalCalibrator(alpha=0.1).fit([0.1, 0.9], [0.5, 1])  # type: ignore[list-item]


def test_rag_evaluator_async_contextvar_isolation_and_generic_prompts() -> None:
    assert "Respond with only the number." not in _QUALITY_PROMPT
    assert "Respond with only the number." not in _FLUENCY_PROMPT

    class _SlowProofJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            return 1.0

        async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            await asyncio.sleep(0.02 if "FIRST" in prompt else 0.005)
            tag = "first" if "FIRST" in prompt else "second"
            return 1.0, {
                "tag": tag,
                "score": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": tag, "verdict": "SUPPORTED"}],
            }

    ev = RagEvaluator(judge=_SlowProofJudge(), metrics=["faithfulness"])

    async def _run_pair() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        async def task(tag_text: str) -> dict[str, Any] | None:
            await ev.aevaluate("q", tag_text, None, ["ctx"], None)
            return ev.last_proof

        return await asyncio.gather(task("FIRST output"), task("SECOND output"))

    p1, p2 = asyncio.run(_run_pair())
    assert p1 is not None and p1["tag"] == "first"
    assert p2 is not None and p2["tag"] == "second"


def test_ragas_evaluator_aevaluate_active_loop_and_nan_guard() -> None:
    if importlib.util.find_spec("ragas") is None:
        pytest.skip("ragas extra not installed")

    from kalibrag.evaluators.ragas_backed import RagasEvaluator

    class _Val:
        def __init__(self, value: float) -> None:
            self.value = value

    with patch("openai.AsyncOpenAI") as mock_oai, patch(
        "kalibrag.evaluators.ragas_backed.llm_factory"
    ), patch("kalibrag.evaluators.ragas_backed.embedding_factory"), patch(
        "kalibrag.evaluators.ragas_backed.Faithfulness"
    ) as mock_f:
        mock_client = MagicMock()
        mock_client.close = AsyncMock()
        mock_oai.return_value = mock_client
        mock_f.return_value.ascore = AsyncMock(return_value=_Val(0.9))

        ev = RagasEvaluator(metrics=["faithfulness", "hallucination_rate"])

        async def _inside_loop() -> dict[str, float]:
            sync_scores = ev.evaluate("q", "a", None, ["ctx"], None)
            async_scores = await ev.aevaluate("q", "a", None, ["ctx"], None)
            assert sync_scores == async_scores == {"faithfulness": 0.9, "hallucination_rate": pytest.approx(0.1)}
            return async_scores

        asyncio.run(_inside_loop())

        mock_f.return_value.ascore = AsyncMock(return_value=_Val(float("nan")))
        with pytest.raises(RuntimeError, match="non-finite"):
            ev.evaluate("q", "a", None, ["ctx"], None)


def test_retrieval_and_text_similarity_defaults() -> None:
    ret = RetrievalEvaluator(metrics=["precision_at_k", "ndcg_at_k"], k=3)
    # Hyphen/symbol boundary checks + relevance_scores-only ndcg
    scores = ret.evaluate(
        "q",
        "o",
        None,
        ["We use C++ templates.", "Discussion on foo-bar-baz extension."],
        {"relevant_chunks": ["C++", "foo-bar"], "relevance_scores": {"c0": 3.0}},
    )
    assert scores["precision_at_k"] == pytest.approx(1 / 2)  # C++ matches chunk 0; foo-bar does NOT match foo-bar-baz
    assert 0.0 < scores["ndcg_at_k"] <= 1.0

    # Default TextSimilarityEvaluator uses offline exact_match + f1 only (no embedding calls)
    assert TextSimilarityEvaluator.DEFAULT_METRICS == ("exact_match", "f1")
    ts = TextSimilarityEvaluator()
    out = ts.evaluate("q", "Paris is nice", "Paris is nice", None, None)
    assert set(out.keys()) == {"exact_match", "f1"}
    assert out == {"exact_match": 1.0, "f1": 1.0}


def test_dataset_config_cache_runstore_and_report_fixes(tmp_path: Path) -> None:
    # 1. Volatile precomputed_output excluded from EvalExample ID + non-JSON-native metadata allowed
    e1 = EvalExample(
        input="What is 2+2?",
        metadata={"precomputed_output": "4", "path_obj": Path("foo.txt")},
    )
    e2 = EvalExample(
        input="What is 2+2?",
        metadata={"precomputed_output": "5", "path_obj": Path("foo.txt")},
    )
    assert e1.id == e2.id

    # 2. Single-dict "query" / "user_input" + list "context"
    ex_single = to_eval_examples({"query": "Hello?", "context": ["World"], "answer": "Hi"})
    assert len(ex_single) == 1
    assert ex_single[0].input == "Hello?"

    # 3. EvalConfig validation & relative dataset YAML resolution
    with pytest.raises(ValueError, match="max_concurrency"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", max_concurrency=0)
    with pytest.raises(ValueError, match="hallucination_penalty"):
        EvalConfig(track="rag", dataset="d.jsonl", adapter="static", hallucination_penalty=1.5)

    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "local_data.jsonl").write_text(
        json.dumps({"input": "q", "metadata": {"precomputed_output": "a"}}) + "\n",
        encoding="utf-8",
    )
    cfg_yaml = sub / "cfg.yaml"
    cfg_yaml.write_text(
        "track: rag\ndataset: local_data.jsonl\nadapter: static\n", encoding="utf-8"
    )
    loaded_cfg = EvalConfig.from_yaml(str(cfg_yaml))
    assert Path(str(loaded_cfg.dataset)).resolve() == (sub / "local_data.jsonl").resolve()

    # 4. Cache key separation: score() must not break subsequent score_with_proof()
    cache = FileCache(str(tmp_path / "split_cache"))
    inner = _StubProofJudge()
    backend = CachingJudgeBackend(inner, cache, model="stub")
    assert backend.score("Same prompt") == 0.88
    score_p, proof_p = backend.score_with_proof("Same prompt")
    assert score_p == 1.0 and proof_p["supported_claims"] == 1

    # 5. RunStore persists error_count, error_rate, ensemble_agreement + UTF-8
    res = EvalResult(
        loaded_cfg,
        [{"input": "q — ümlaut", "output": "a", "reference": None, "context": None, "scores": {"quality": 0.9}}],
        ensemble_agreement={"cohens_kappa": 0.9},
    )
    run_id = RunStore(str(tmp_path / "runs")).save(res, run_id="r1")
    loaded_run = RunStore(str(tmp_path / "runs")).load(run_id)
    assert loaded_run["error_count"] == 0
    assert loaded_run["ensemble_agreement"] == {"cohens_kappa": 0.9}

    # 6. Reports create nested directories, polarity-aware error rates, and full thresholds
    nested_dir = tmp_path / "a" / "b"
    rows = [{"input": "q", "output": "a", "reference": None, "context": None, "scores": {"contradiction_rate": 0.0, "faithfulness": 0.9}}]
    run_info = {
        "thresholds": [{"metric": "faithfulness", "worst_case_min": 0.95}],
    }
    MarkdownReporter().render(rows, str(nested_dir / "rep.md"), run_info=run_info)
    HTMLReporter().render(rows, str(nested_dir / "rep.html"), run_info=run_info)
    JSONReporter().render(rows, str(nested_dir / "rep.json"), run_info=run_info)

    md_text = (nested_dir / "rep.md").read_text(encoding="utf-8")
    html_text = (nested_dir / "rep.html").read_text(encoding="utf-8")
    assert "| contradiction_rate | 0.000 ✅ |" in md_text
    assert "| faithfulness | 0.900 | worst ≥ 0.95 | ❌ Fail |" in md_text
    assert '<td class="pass">0.00</td>' in html_text
    assert "FAIL (worst ≥ 0.95)" in html_text


def test_adapters_pytest_plugin_cli_and_api_compare_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    # 1. Tuple relationships in from_neo4j_records
    neo = from_neo4j_records(
        nodes=["Alice", "Acme", "Austin"],
        relationships=[("Alice", "WORKS_AT", "Acme"), ("Acme", "Austin")],
    )
    assert ("Alice", "WORKS_AT", "Acme") in neo["relations"]
    assert ("Acme", "RELATED_TO", "Austin") in neo["relations"]

    # 2. Async callable object + active event loop in PythonCallableAdapter
    class _AsyncCallableObj:
        async def __call__(self, query: str) -> str:
            await asyncio.sleep(0)
            return f"echo:{query}"

    adapter = PythonCallableAdapter(_AsyncCallableObj())

    async def _run_inside_loop() -> str:
        res_sync = adapter.run("hi")
        res_async = await adapter.arun("hi2")
        assert res_async.output == "echo:hi2"
        return res_sync.output

    assert asyncio.run(_run_inside_loop()) == "echo:hi"

    # 3. pytest_plugin: inherit judge mode/penalty, wire metrics, reject unknown kwargs
    pen_judge = _StubProofJudge(faithfulness_mode="penalized", hallucination_penalty=0.2)
    assert_faithful("q", "a", ["ctx"], judge=pen_judge)
    with patch("kalibrag.pytest_plugin.RagEvaluator") as mock_rag:
        mock_rag.return_value.evaluate.return_value = {"faithfulness": 1.0}
        assert_rag_quality(
            "q",
            "a",
            ["ctx"],
            judge=pen_judge,
            metrics=["faithfulness"],
        )
        _, kw = mock_rag.call_args
        assert kw["faithfulness_mode"] == "penalized"
        assert kw["hallucination_penalty"] == 0.2
        assert kw["metrics"] == ["faithfulness"]

    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        assert_faithful("q", "a", ["ctx"], judge=pen_judge, typo_kwarg=123)

    # 4. CLI: --concurrency 0 -> ConfigError, 100% failure -> exit 3 + report written, N/A in compare
    ds = tmp_path / "d.jsonl"
    ds.write_text(json.dumps({"input": "q1", "metadata": {"precomputed_output": "a1"}}) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        f"track: text_similarity\ndataset: {ds}\nadapter: static\nmetrics: [exact_match]\noutput: {tmp_path / 'out.json'}\nreporter: json\n",
        encoding="utf-8",
    )
    bad_args = argparse.Namespace(concurrency=0)
    with pytest.raises(ConfigError, match="max_concurrency"):
        _run_from_config(str(cfg_path), bad_args)

    cfg_a = tmp_path / "ca.yaml"
    cfg_b = tmp_path / "cb.yaml"
    cfg_a.write_text(
        f"track: text_similarity\ndataset: {ds}\nadapter: static\nmetrics: [exact_match]\ncache: false\nsave_run: false\n",
        encoding="utf-8",
    )
    cfg_b.write_text(
        f"track: rag\ndataset: {ds}\nadapter: static\nmetrics: [faithfulness]\njudge_backend: dummy\njudge_model: dummy\ncache: false\nsave_run: false\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert cmd_compare(argparse.Namespace(config_a=str(cfg_a), config_b=str(cfg_b), regression_threshold=0.1)) == 0
    cmp_out = capsys.readouterr().out
    assert "N/A" in cmp_out

    # 100% failing run still writes report but exits 3
    err_cfg = EvalConfig(
        track="text_similarity",
        dataset=str(ds),
        adapter="nonexistent_mod:Bad" if False else "static",
        reporter="json",
        output=str(tmp_path / "err_rep.json"),
        save_run=False,
    )
    run_info = _build_run_info(
        err_cfg.model_copy(
            update={"ensemble_models": ["m1", "m2"], "thresholds": [ThresholdConfig(metric="exact_match", worst_case_min=0.5)]}
        ),
        EvalResult(err_cfg, [], ensemble_agreement={"cohens_kappa": 1.0}),
    )
    assert run_info["thresholds"][0]["worst_case_min"] == 0.5
    assert "m1, m2" in str(run_info["judge_model"])

    with patch("kalibrag.cli._run_from_config") as mock_rfc:
        fail_res = EvalResult(
            err_cfg,
            [{"id": "1", "input": "q1", "output": "", "reference": None, "context": None, "scores": {}, "error": "Boom"}],
        )
        mock_rfc.return_value = (err_cfg, fail_res)
        rc = cmd_run(argparse.Namespace(config=str(cfg_path), no_save_run=True, run_id=None))
        assert rc == 3
        assert (tmp_path / "err_rep.json").exists()

    # 5. api.compare(): missing output raises ValueError, unlabeled precision/recall are None,
    #    skipped frameworks excluded from stats, openai/ not doubled, OPENAI_BASE_URL restored
    with pytest.raises(ValueError, match="precomputed output"):
        compare([{"id": "x", "input": "Missing output", "context": ["ctx"]}], frameworks=["kalibrag"])

    unlabeled_stats = _compute_framework_stats(
        [{"id": "1", "ground_truth_label": None, "kalibrag": {"faithfulness": 0.9, "latency": 0.1}}],
        "kalibrag",
    )
    assert unlabeled_stats["precision"] is None
    assert unlabeled_stats["recall"] is None

    monkeypatch.setenv("OPENAI_BASE_URL", "https://original.example/v1")
    seen_models: list[str] = []
    seen_prompts: list[str] = []

    class _MockJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_models.append(str(kwargs.get("model", "")))
            self.model = str(kwargs.get("model", ""))
            self.faithfulness_mode = "strict"
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            seen_prompts.append(prompt)
            return 1.0, {
                "score": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": "ok", "verdict": "SUPPORTED"}],
            }

    orig_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "deepeval":
            return None
        return orig_find_spec(name, *args, **kwargs)

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _MockJudge), patch(
        "importlib.util.find_spec", side_effect=_fake_find_spec
    ):
        comp = compare(
            [
                {
                    "id": "c1",
                    "input": "Where is Alice?",
                    "output": "Alice is in Paris.",
                    "context": ["Alice works in Paris."],
                    "metadata": {"graph_facts_retrieved": ["SECRET_ORACLE_TRIPLE"]},
                }
            ],
            frameworks=["kalibrag", "deepeval"],
            judge_model="openai/gpt-4o-mini",
            api_base="https://override.example/v1",
            no_cache=True,
        )
    assert seen_models == ["openai/gpt-4o-mini"]
    assert "SECRET_ORACLE_TRIPLE" not in seen_prompts[0]
    assert "deepeval" not in comp.metrics
    assert os.environ.get("OPENAI_BASE_URL") == "https://original.example/v1"
    if not math.isnan(comp.records[0]["kalibrag"]["faithfulness"]):
        assert comp.records[0]["kalibrag"]["faithfulness"] == 1.0


def test_adr029_ensemble_weights_rate_limiter_cache_and_pure_analysis(tmp_path: Path) -> None:
    """Verify ADR-029 fixes: EnsembleJudge validation, oversize _Bucket pacing, FileCache UTC metadata, and pure report analysis."""
    # 1. EnsembleJudge rejects negative/NaN/inf/bool weights, all-zero weights, and invalid thresholds
    m1 = _StubProofJudge(model="m1")
    m2 = _StubProofJudge(model="m2")
    for bad_w in (
        [2.0, -1.0],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [True, 1.0],
        [0.0, 0.0],
    ):
        with pytest.raises(ValueError, match="weights"):
            EnsembleJudge(judges=[m1, m2], weights=bad_w)  # type: ignore[arg-type]

    for bad_thr in (-0.1, 1.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="threshold"):
            EnsembleJudge(judges=[m1, m2], threshold=bad_thr)  # type: ignore[arg-type]

    # 2. RateLimiter _Bucket validates amount and paces oversize reservations by full deficit
    now = [0.0]
    slept: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    bucket = _Bucket(capacity=600.0, refill_rate_per_sec=10.0, clock=fake_clock)
    for bad_amt in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="amount"):
            bucket.reserve(bad_amt)  # type: ignore[arg-type]

    limiter = TokenBucketRateLimiter(
        requests_per_minute=6000.0,
        tokens_per_minute=600.0,  # capacity=600, rate=10 tok/s
        clock=fake_clock,
        sleep_fn=fake_sleep,
    )
    # Requesting 1000 tokens exceeds capacity=600 by 400 tokens -> must wait 40.0s (not 0.0s capped!)
    w_oversize = limiter.acquire(estimated_tokens=1000)
    assert w_oversize == pytest.approx(40.0, rel=1e-3)
    assert slept == [pytest.approx(40.0, rel=1e-3)]

    # 3. FileCache.set writes cached_at_utc (ISO-8601 UTC ending in 'Z') and prompt_sha256 alongside cached_at
    fc = FileCache(str(tmp_path / "fc"))
    fc.set("k1", 0.75, metadata={"prompt": "Evaluate faithfulness."})
    entry = fc.get_entry("k1")
    assert entry is not None
    assert entry["score"] == 0.75
    assert isinstance(entry["cached_at"], float)
    assert isinstance(entry["cached_at_utc"], str) and entry["cached_at_utc"].endswith("Z")
    assert len(entry["prompt_sha256"]) == 64


def test_rate_limiter_input_validation_hardening() -> None:
    """Verify constructor and estimated_tokens inputs reject NaN, +/-inf, booleans, and non-positive/negative values."""
    bad_positive: tuple[Any, ...] = (float("nan"), float("inf"), float("-inf"), True, False, 0, -1.0)
    for bad in bad_positive:
        with pytest.raises(ValueError, match="requests_per_minute"):
            TokenBucketRateLimiter(requests_per_minute=bad)
        with pytest.raises(ValueError, match="tokens_per_minute"):
            TokenBucketRateLimiter(tokens_per_minute=bad)
        with pytest.raises(ValueError, match="burst_capacity"):
            TokenBucketRateLimiter(requests_per_minute=60.0, burst_capacity=bad)
        with pytest.raises(ValueError, match="capacity"):
            _Bucket(capacity=bad, refill_rate_per_sec=1.0)
        with pytest.raises(ValueError, match="refill_rate_per_sec"):
            _Bucket(capacity=10.0, refill_rate_per_sec=bad)

    now = [0.0]
    rpm_tpm = TokenBucketRateLimiter(
        requests_per_minute=600.0,
        tokens_per_minute=600.0,
        clock=lambda: now[0],
        sleep_fn=lambda s: None,
    )
    rpm_only = TokenBucketRateLimiter(
        requests_per_minute=600.0,
        tokens_per_minute=None,
        clock=lambda: now[0],
        sleep_fn=lambda s: None,
    )
    for bad_tokens in (-1, -100, True, False, float("nan"), float("inf"), float("-inf")):
        for limiter in (rpm_tpm, rpm_only):
            with pytest.raises(ValueError, match="estimated_tokens"):
                limiter.acquire(estimated_tokens=bad_tokens)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="estimated_tokens"):
                asyncio.run(limiter.aacquire(estimated_tokens=bad_tokens))  # type: ignore[arg-type]

    assert rpm_tpm.acquire(estimated_tokens=0) == 0.0
    assert rpm_tpm.acquire(estimated_tokens=10) == 0.0
    assert asyncio.run(rpm_only.aacquire(estimated_tokens=0)) == 0.0
    assert asyncio.run(rpm_only.aacquire(estimated_tokens=10)) == 0.0


def test_rate_limiter_concurrent_virtual_scheduling() -> None:
    """Verify queued future reservations are preserved across oversize, normal, mid-wait, and concurrent arrivals."""
    import threading

    # 1. Direct _Bucket virtual-schedule preservation
    t = [0.0]
    bucket = _Bucket(capacity=600.0, refill_rate_per_sec=10.0, clock=lambda: t[0])
    assert bucket.reserve(1000) == pytest.approx(40.0, rel=1e-6)
    # Normal request arriving at t=0.0 must queue behind the 40.0s schedule (40.1s, not 0.1s)
    assert bucket.reserve(1) == pytest.approx(40.1, rel=1e-6)
    # Zero-token reservation must not consume or overwrite queued last_refill
    assert bucket.reserve(0) == 0.0
    assert bucket.last_refill == pytest.approx(40.1, rel=1e-6)

    # Arrival mid-wait (t=10.0 < 40.1) still queues at 40.1 + 0.1 = 40.2 -> wait 30.2s
    t[0] = 10.0
    assert bucket.reserve(1) == pytest.approx(30.2, rel=1e-6)

    # Arrival 10.0s after scheduled time (t=50.2 > 40.2): refilled 100.0 tokens
    t[0] = 50.2
    assert bucket.reserve(80) == 0.0
    assert bucket.reserve(50) == pytest.approx(3.0, rel=1e-6)
    assert bucket.last_refill == pytest.approx(53.2, rel=1e-6)

    # Multiple simultaneous oversize requests queue cumulatively
    fresh = _Bucket(capacity=600.0, refill_rate_per_sec=10.0, clock=lambda: 0.0)
    assert fresh.reserve(1000) == pytest.approx(40.0, rel=1e-6)
    assert fresh.reserve(1000) == pytest.approx(140.0, rel=1e-6)
    assert fresh.reserve(500) == pytest.approx(190.0, rel=1e-6)

    # 2. Concurrent synchronous threads: oversize followed by normal, and simultaneous oversize
    first_sleeping = threading.Event()
    release_sleep = threading.Event()

    def seq_sleep(seconds: float) -> None:
        if not first_sleeping.is_set():
            first_sleeping.set()
            release_sleep.wait(timeout=2.0)

    sync_seq = TokenBucketRateLimiter(
        requests_per_minute=6000.0,
        tokens_per_minute=600.0,
        clock=lambda: 0.0,
        sleep_fn=seq_sleep,
    )
    seq_results: dict[str, float] = {}

    def run_oversize() -> None:
        seq_results["first"] = sync_seq.acquire(estimated_tokens=1000)

    def run_normal() -> None:
        first_sleeping.wait(timeout=2.0)
        seq_results["second"] = sync_seq.acquire(estimated_tokens=1)
        release_sleep.set()

    th1 = threading.Thread(target=run_oversize)
    th2 = threading.Thread(target=run_normal)
    th1.start()
    th2.start()
    th1.join(timeout=5.0)
    th2.join(timeout=5.0)
    assert seq_results["first"] == pytest.approx(40.0, rel=1e-6)
    assert seq_results["second"] == pytest.approx(40.1, rel=1e-6)

    sync_conc = TokenBucketRateLimiter(
        requests_per_minute=6000.0,
        tokens_per_minute=600.0,
        clock=lambda: 0.0,
        sleep_fn=lambda s: None,
    )
    barrier = threading.Barrier(2)
    conc_waits: list[float] = []
    waits_lock = threading.Lock()

    def run_conc() -> None:
        barrier.wait(timeout=2.0)
        w = sync_conc.acquire(estimated_tokens=1000)
        with waits_lock:
            conc_waits.append(w)

    workers = [threading.Thread(target=run_conc) for _ in range(2)]
    for w_th in workers:
        w_th.start()
    for w_th in workers:
        w_th.join(timeout=5.0)
    assert sorted(conc_waits) == pytest.approx([40.0, 140.0], rel=1e-6)

    # 3. Concurrent asynchronous coroutines via asyncio.gather
    orig_sleep = asyncio.sleep

    async def _yield_sleep(_seconds: float) -> None:
        await orig_sleep(0)

    async def _run_async() -> None:
        with patch("asyncio.sleep", side_effect=_yield_sleep):
            async_seq = TokenBucketRateLimiter(
                requests_per_minute=6000.0,
                tokens_per_minute=600.0,
                clock=lambda: 0.0,
            )
            w_seq = await asyncio.gather(
                async_seq.aacquire(estimated_tokens=1000),
                async_seq.aacquire(estimated_tokens=1),
            )
            assert w_seq == pytest.approx([40.0, 40.1], rel=1e-6)

            async_dbl = TokenBucketRateLimiter(
                requests_per_minute=6000.0,
                tokens_per_minute=600.0,
                clock=lambda: 0.0,
            )
            w_dbl = await asyncio.gather(
                async_dbl.aacquire(estimated_tokens=1000),
                async_dbl.aacquire(estimated_tokens=1000),
            )
            assert w_dbl == pytest.approx([40.0, 140.0], rel=1e-6)

            async_rpm = TokenBucketRateLimiter(
                requests_per_minute=30.0,
                burst_capacity=1.0,
                clock=lambda: 0.0,
            )
            w_rpm = await asyncio.gather(
                async_rpm.aacquire(),
                async_rpm.aacquire(),
                async_rpm.aacquire(),
            )
            assert w_rpm == pytest.approx([0.0, 2.0, 4.0], rel=1e-6)

    asyncio.run(_run_async())

