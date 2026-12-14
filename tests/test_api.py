"""Unit tests for the high-level Python SDK in `kalibrag.api` and CLI v0.2 flags:
`evaluate()`, `aevaluate()`, `EvaluationResult`, `compare()`, `ComparisonResult`, `_compute_framework_stats()`, and `cli._run_from_config`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any
from unittest.mock import patch

import pytest

from kalibrag.api import (
    ComparisonResult,
    EvaluationResult,
    _compute_framework_stats,
    aevaluate,
    compare,
    evaluate,
)
from kalibrag.cli import _run_from_config


def test_evaluate_and_aevaluate_sdk_and_evaluation_result_methods() -> None:
    res = evaluate(
        [
            {"id": "1", "input": "What is 2+2?", "output": "4", "reference": "4"},
            {"id": "2", "input": "What is 3+3?", "output": "7", "reference": "6"},
        ],
        track="text_similarity",
        metrics=["exact_match", "f1"],
        no_cache=True,
        faithfulness_mode="proportional",
        hallucination_penalty=0.25,
        requests_per_minute=120.0,
        tokens_per_minute=60000.0,
    )
    assert isinstance(res, EvaluationResult)
    assert res.scores["exact_match"] == 0.5

    as_dict = res.to_dict()
    assert as_dict["total_examples"] == 2
    assert as_dict["aggregate_scores"]["exact_match"] == 0.5
    assert len(as_dict["per_example"]) == 2

    summary_text = res.summary()
    assert "KALIBRAG EVALUATION SUMMARY" in summary_text
    assert "exact_match" in summary_text
    assert "EvaluationResult" in repr(res)

    async_res = asyncio.run(
        aevaluate(
            [{"id": "1", "input": "What is 2+2?", "output": "4", "reference": "4"}],
            track="text_similarity",
            metrics=["exact_match"],
            no_cache=True,
            concurrency=2,
        )
    )
    assert async_res.scores["exact_match"] == 1.0


def test_cli_v02_flags_faithfulness_mode_rpm_tpm_and_async(tmp_path) -> None:
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "input": "When was it built?",
                "context": ["It was built in 1889."],
                "metadata": {"precomputed_output": "It was built in 1889."},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"track: rag\ndataset: {dataset}\nadapter: static\nmetrics: [faithfulness]\njudge_backend: dummy\njudge_model: dummy\n",
        encoding="utf-8",
    )

    args = argparse.Namespace(
        isolated=True,
        no_cache=True,
        no_save_run=True,
        concurrency=2,
        faithfulness_mode="penalized",
        hallucination_penalty=0.25,
        rpm=60.0,
        tpm=30000.0,
        use_async=True,
    )
    cfg, result = _run_from_config(str(cfg_file), args)
    assert cfg.faithfulness_mode == "penalized"
    assert cfg.hallucination_penalty == 0.25
    assert cfg.requests_per_minute == 60.0
    assert cfg.tokens_per_minute == 30000.0
    assert "faithfulness" in result.aggregate()


def test_compute_framework_stats_labeled_unlabeled_and_empty() -> None:
    # 1. All-failed or empty records
    empty_stats = _compute_framework_stats(
        [{"id": "1", "kalibrag": {"faithfulness": None, "error": "timeout"}}],
        "kalibrag",
    )
    assert empty_stats["evaluated"] == 0
    assert empty_stats["accuracy"] is None
    assert empty_stats["error_rate"] == 1.0

    # 2. Labeled records (TP=1, TN=1, FP=1, FN=0 -> acc = 2/3)
    labeled_records = [
        {"id": "1", "ground_truth_label": 1, "kalibrag": {"faithfulness": 0.9, "latency": 1.0}},
        {"id": "2", "ground_truth_label": 0, "kalibrag": {"faithfulness": 0.1, "latency": 2.0}},
        {"id": "3", "ground_truth_label": 0, "kalibrag": {"faithfulness": 0.8, "latency": 3.0}},
        {"id": "4", "ground_truth_label": 1, "kalibrag": {"faithfulness": None, "error": "err"}},
    ]
    stats = _compute_framework_stats(labeled_records, "kalibrag")
    assert stats["evaluated"] == 3
    assert stats["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert stats["precision"] == 0.5
    assert stats["recall"] == 1.0
    assert stats["faithful_mean"] == 0.9
    assert stats["hallu_mean"] == 0.45
    assert stats["separation_gap"] == 0.45
    assert stats["mean_latency"] == 2.0
    assert stats["error_rate"] == 0.25

    # 3. Unlabeled records
    unlabeled_stats = _compute_framework_stats(
        [{"id": "1", "kalibrag": {"faithfulness": 0.8, "latency": 1.5}}],
        "kalibrag",
    )
    assert unlabeled_stats["evaluated"] == 1
    assert unlabeled_stats["accuracy"] is None
    assert unlabeled_stats["mean_latency"] == 1.5


def test_comparison_result_formatting_and_compare_sdk() -> None:
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    class _FakeLiteLLMJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = "fake"
            self.faithfulness_mode = "strict"
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            if "hallucinated" in prompt:
                return 0.0, {
                    "score": 0.0,
                    "claim_support_ratio": 0.0,
                    "supported_claims": 0,
                    "ungrounded_claims": 1,
                    "contradicted_claims": 0,
                    "claims": [{"claim": "hallucinated fact", "verdict": "UNGROUNDED"}],
                }
            return 1.0, {
                "score": 1.0,
                "claim_support_ratio": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": "Paris is in France", "verdict": "SUPPORTED"}],
            }

    dataset = [
        {
            "id": "g1",
            "input": "Where is Paris?",
            "output": "Paris is in France.",
            "context": ["[graph] (:Paris)-[:IN]->(:France)"],
            "ground_truth_label": 1,
            "metadata": {"graph_facts_retrieved": ["(:Paris)-[:IN]->(:France)"]},
        },
        {
            "id": "g2",
            "input": "Where is Paris?",
            "output": "Paris has a hallucinated fact.",
            "context": ["Paris is in France."],
            "ground_truth_label": 0,
        },
    ]

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _FakeLiteLLMJudge):
        comp = compare(
            dataset,
            frameworks=["kalibrag"],
            judge_model="fake-judge",
            no_cache=True,
        )

    assert isinstance(comp, ComparisonResult)
    assert comp.metrics["kalibrag"]["evaluated"] == 2
    assert comp.metrics["kalibrag"]["accuracy"] == 1.0
    assert "graph_scores" in comp.records[0]["kalibrag"]

    md = comp.to_markdown()
    assert "| **`kalibrag`** | 100.0% |" in md
    assert comp.to_dict()["total_records"] == 2
    assert "ComparisonResult" in repr(comp)
    try:
        import pandas  # noqa: F401  # pyright: ignore[reportMissingImports]

        df = comp.to_dataframe()
        assert len(df) == 1
        assert df["framework"].iloc[0] == "kalibrag"
    except ImportError:
        pass


def test_evaluate_api_exposes_error_counts_and_on_error_raise() -> None:
    from kalibrag.contracts.adapter import BaseAdapter
    from kalibrag.core.registry import registry

    class _PartialFailAdapter(BaseAdapter):
        def run(self, example_input: str, metadata: dict[str, Any] | None = None) -> str:
            if "fail" in example_input:
                raise ValueError("adapter exploded")
            return "4"

    registry.register_adapter("test_api_err:PartialFailAdapter", _PartialFailAdapter)
    rows = [
        {"id": "1", "input": "ok", "reference": "4"},
        {"id": "2", "input": "fail me", "reference": "4"},
    ]
    res = evaluate(
        rows,
        track="text_similarity",
        metrics=["exact_match"],
        adapter="test_api_err:PartialFailAdapter",
        on_error="record",
    )
    assert res.error_count == 1
    assert res.error_rate == pytest.approx(0.5)
    assert res.to_dict()["error_count"] == 1
    assert "Errors        : 1 (50.0%)" in res.summary()

    with pytest.raises(ValueError, match="adapter exploded"):
        evaluate(
            rows,
            track="text_similarity",
            metrics=["exact_match"],
            adapter="test_api_err:PartialFailAdapter",
            on_error="raise",
        )


def test_compare_default_model_and_gateway_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """compare() defaults to gpt-4o-mini with native LiteLLM routing unless api_base is explicitly provided."""
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    for key in ("OPENAI_API_BASE", "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    captured_kwargs: list[dict[str, Any]] = []

    class _CaptureJudge(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_kwargs.append(dict(kwargs))
            self.model = str(kwargs.get("model", ""))
            self.faithfulness_mode = "strict"
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            return 1.0, {
                "score": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": "ok", "verdict": "SUPPORTED"}],
            }

    sample = [{"id": "1", "input": "Q", "output": "A", "context": ["A"], "ground_truth_label": 1}]

    with patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _CaptureJudge):
        compare(sample, frameworks=["kalibrag"], no_cache=True)
        compare(
            sample,
            frameworks=["kalibrag"],
            judge_model="meta/llama-3",
            api_base="https://custom.gateway/v1",
            api_key="test-key",
            no_cache=True,
        )

    assert len(captured_kwargs) == 2
    default_call, custom_call = captured_kwargs
    assert default_call["model"] == "gpt-4o-mini"
    assert "api_base" not in default_call
    assert "api_key" not in default_call
    assert custom_call["model"] == "openai/meta/llama-3"
    assert custom_call["api_base"] == "https://custom.gateway/v1"
    assert custom_call["api_key"] == "test-key"


def test_sdk_thresholds_save_run_and_save_report(tmp_path) -> None:
    import kalibrag
    from kalibrag.core.run_store import RunStore

    assert kalibrag.EvalConfig is not None
    assert kalibrag.ThresholdConfig is not None

    rows = [
        {"id": "1", "input": "2+2?", "output": "4", "reference": "4"},
        {"id": "2", "input": "3+3?", "output": "7", "reference": "6"},
    ]
    failing = evaluate(
        rows,
        track="text_similarity",
        metrics=["exact_match"],
        thresholds=[{"metric": "exact_match", "min": 0.8}],
    )
    assert failing.passed is False
    assert len(failing.threshold_failures) == 1
    assert failing.to_dict()["passed"] is False

    passing = asyncio.run(
        aevaluate(
            rows,
            track="text_similarity",
            metrics=["exact_match"],
            thresholds=[kalibrag.ThresholdConfig(metric="exact_match", min=0.4)],
            save_run=True,
            run_id="sdk-parity-run",
            runs_dir=str(tmp_path / "runs"),
        )
    )
    assert passing.passed is True
    assert passing.threshold_failures == []
    assert passing.run_id == "sdk-parity-run"
    assert passing.to_dict()["run_id"] == "sdk-parity-run"
    assert RunStore(str(tmp_path / "runs")).load("sdk-parity-run")["aggregate"]["exact_match"] == 0.5

    html_out = passing.save_report(str(tmp_path / "report.html"), reporter="html")
    md_out = passing.save_report(str(tmp_path / "report.md"), reporter="markdown")
    json_out = passing.save_report(str(tmp_path / "report.json"), reporter="json")
    assert (tmp_path / "report.html").is_file() and html_out.endswith(".html")
    assert (tmp_path / "report.md").is_file() and md_out.endswith(".md")
    assert len(json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))) == 2

    # Fail-closed error gate exposed via EvaluationResult.passed
    from kalibrag.contracts.adapter import BaseAdapter
    from kalibrag.core.registry import registry

    class _SdkErrAdapter(BaseAdapter):
        def run(self, example_input: str, metadata: dict[str, Any] | None = None) -> str:
            if "fail" in example_input:
                raise RuntimeError("boom")
            return "4"

    registry.register_adapter("test_sdk_err:Adapter", _SdkErrAdapter)
    err_rows = [
        {"id": "1", "input": "ok", "reference": "4"},
        {"id": "2", "input": "fail", "reference": "4"},
    ]
    strict_res = evaluate(
        err_rows, track="text_similarity", metrics=["exact_match"], adapter="test_sdk_err:Adapter"
    )
    assert strict_res.passed is False
    assert "error_rate" in strict_res.threshold_failures[0]

    tolerant_res = evaluate(
        err_rows,
        track="text_similarity",
        metrics=["exact_match"],
        adapter="test_sdk_err:Adapter",
        max_error_rate=0.5,
    )
    assert tolerant_res.passed is True


def test_compare_rich_stats_pairwise_zeroshot_and_deepeval_v2() -> None:
    from kalibrag.evaluators.baseline_harnesses import ZeroShotFaithfulnessAdapter
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    # 1. Verify rich failure/coverage/calibration/AUC metrics on mixed-outcome records
    mixed_records = [
        {"id": "1", "ground_truth_label": 1, "kalibrag": {"faithfulness": 0.95, "latency": 1.0}},
        {"id": "2", "ground_truth_label": 1, "kalibrag": {"faithfulness": 0.85, "latency": 1.0}},
        {"id": "3", "ground_truth_label": 0, "kalibrag": {"faithfulness": 0.15, "latency": 1.0}},
        {"id": "4", "ground_truth_label": 0, "kalibrag": {"faithfulness": None, "error": "Reasoning block truncated before closing </think> tag."}},
    ]
    rich = _compute_framework_stats(mixed_records, "kalibrag")
    assert rich["total"] == 4
    assert rich["evaluated"] == 3
    assert rich["coverage"] == 0.75
    assert rich["accuracy"] == 1.0
    assert rich["itt_accuracy"] == 0.75
    assert rich["roc_auc"] == 1.0
    assert rich["ece"] is not None and rich["ece"] < 0.2
    assert rich["brier_score"] is not None and rich["brier_score"] < 0.05
    assert len(rich["accuracy_ci_95"]) == 2
    assert rich["failure_counts"] == {"thinking_truncation": 1}

    # 2. Verify kalibrag vs zero_shot pairwise shadow metrics in compare()
    class _StubLitellm(LiteLLMJudge):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.model = "fake"
            self.faithfulness_mode = "strict"
            self.hallucination_penalty = 0.5

        def score(self, prompt: str) -> float:
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
            if "unsupported" in prompt:
                return 0.0, {
                    "score": 0.0,
                    "supported_claims": 0,
                    "ungrounded_claims": 1,
                    "contradicted_claims": 0,
                    "claims": [{"claim": "unsupported claim", "verdict": "UNGROUNDED"}],
                }
            return 1.0, {
                "score": 1.0,
                "supported_claims": 1,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claims": [{"claim": "grounded claim", "verdict": "SUPPORTED"}],
            }

    def _fake_zs_eval(self: ZeroShotFaithfulnessAdapter, question: str, output: str, retrieval_context: Any) -> dict[str, Any]:
        score = 0.1 if "unsupported" in output else 0.9
        return {
            "faithfulness": score,
            "verdict": "FAITHFUL" if score >= 0.5 else "HALLUCINATED",
            "llm_call_count": 1,
            "adapter_version": "zeroshot_faithfulness_thinking_safe_v1",
            "error": None,
        }

    ds = [
        {"id": "a", "input": "Q1?", "output": "grounded claim", "context": ["grounded claim"], "ground_truth_label": 1},
        {"id": "b", "input": "Q2?", "output": "unsupported claim", "context": ["grounded claim"], "ground_truth_label": 0},
    ]

    with (
        patch("kalibrag.judges.litellm_judge.LiteLLMJudge", _StubLitellm),
        patch.object(ZeroShotFaithfulnessAdapter, "evaluate_item", _fake_zs_eval),
    ):
        comp = compare(ds, frameworks=["kalibrag", "zero_shot"], no_cache=True)

    assert "kalibrag_vs_zero_shot" in comp.pairwise
    pair = comp.pairwise["kalibrag_vs_zero_shot"]
    assert pair["common_evaluated"] == 2
    assert pair["pearson_r"] == 1.0
    assert pair["spearman_rho"] == 1.0
    assert pair["agreement"] == 1.0
    assert pair["cohens_kappa"] == 1.0
    assert pair["accuracy_delta"] == 0.0
    assert pair["mcnemar_p_value"] == 1.0

    md = comp.to_markdown()
    assert "Pairwise Comparison (Matched Completions)" in md
    assert "`kalibrag_vs_zero_shot`" in md
    assert "pairwise" in comp.to_dict()
