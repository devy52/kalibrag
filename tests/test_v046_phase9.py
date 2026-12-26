"""Tests for v0.4.6 Phase 9 features — BF-021 per-stage judge latency telemetry."""

from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from kalibrag import EvalConfig, EvalExample, evaluate
from kalibrag.cli import cmd_run
from kalibrag.core.judge_usage import (
    capture_judge_usage,
    combine_judge_latency,
    judge_stage_scope,
    record_judge_usage,
    summarize_judge_latency,
)
from kalibrag.core.regression import detect_regressions
from kalibrag.core.report import (
    HTMLReporter,
    JSONReporter,
    MarkdownReporter,
    build_run_info,
)
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import Runner


def _chat_response(content: str, prompt_tokens: int = 12, completion_tokens: int = 6) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _rag_dataset(tmp_path) -> str:
    path = tmp_path / "rag.jsonl"
    rows = [
        {
            "id": "doc-1",
            "input": "What is the refund window?",
            "output": "Refunds are accepted within 30 days.",
            "context": ["Customers can request refunds within 30 days."],
        },
        {
            "id": "doc-2",
            "input": "What is the warranty?",
            "output": "The warranty lasts 2 years.",
            "context": ["Hardware carries a 2-year warranty."],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def _decoupled_config(tmp_path, *, cache: bool = False, extraction_mode: str = "decoupled", metrics: list[str] | None = None) -> EvalConfig:
    return EvalConfig(
        track="rag",
        dataset=_rag_dataset(tmp_path),
        adapter="static",
        judge_backend="litellm",
        judge_model="gpt-4o-mini",
        cache=cache,
        cache_dir=str(tmp_path / "cache"),
        runs_dir=str(tmp_path / "runs"),
        output=str(tmp_path / "report.md"),
        metrics=metrics or ["faithfulness"],
        evaluator_config={"extraction_mode": extraction_mode},
    )


def test_invalid_judge_latencies_are_ignored() -> None:
    with capture_judge_usage() as collector:
        for bad in (None, True, False, -1.0, float("nan"), float("inf"), "bad"):
            record_judge_usage(
                model="gpt-4o-mini",
                usage_reported=True,
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                cost_usd=0.0,
                latency_ms=bad,  # type: ignore[arg-type]
                stage="extraction",
            )
    assert collector.latency_summary() is None
    assert summarize_judge_latency([]) is None
    assert combine_judge_latency([None, {"calls": 0, "total_ms": 10.0}, {"calls": 1, "total_ms": -5.0}]) is None


def test_stage_scope_nests_and_resets_cleanly() -> None:
    with capture_judge_usage() as collector:
        with judge_stage_scope("extraction"):
            record_judge_usage(model="m", usage_reported=True, latency_ms=10.5)
            with judge_stage_scope("verification"):
                record_judge_usage(model="m", usage_reported=True, latency_ms=25.0)
            record_judge_usage(model="m", usage_reported=True, latency_ms=5.0)
        record_judge_usage(model="m", usage_reported=True, latency_ms=2.5)

    summary = collector.latency_summary()
    assert summary is not None
    assert summary["calls"] == 4
    assert summary["total_ms"] == pytest.approx(43.0)
    assert summary["stages"]["extraction"] == {"calls": 2, "total_ms": 15.5, "mean_ms": 7.75}
    assert summary["stages"]["verification"] == {"calls": 1, "total_ms": 25.0, "mean_ms": 25.0}
    assert summary["stages"]["default"] == {"calls": 1, "total_ms": 2.5, "mean_ms": 2.5}


@pytest.mark.parametrize("use_async", [False, True])
def test_decoupled_rag_records_extraction_and_verification_latency(tmp_path, use_async: bool) -> None:
    # Deterministic monotonic clock steps (seconds) around each provider call:
    # doc-1: extraction = 100ms, verification = 250ms (total 350ms)
    # doc-2: extraction = 200ms, verification = 500ms (total 700ms)
    ticks = iter([10.000, 10.100, 11.000, 11.250, 12.000, 12.200, 13.000, 13.500])

    def fake_perf_counter() -> float:
        return next(ticks)

    def completion(**kwargs: Any) -> dict[str, Any]:
        prompt = kwargs["messages"][0]["content"]
        if "extracting atomic factual claims" in prompt.lower():
            if "refund" in prompt.lower():
                return _chat_response(json.dumps({"claims": [{"claim_id": "1", "claim": "Refunds are accepted within 30 days."}]}))
            return _chat_response(json.dumps({"claims": [{"claim_id": "1", "claim": "The warranty lasts 2 years."}]}))
        return _chat_response(
            json.dumps(
                {
                    "claims": [
                        {
                            "claim_id": "1",
                            "claim": "Refunds are accepted within 30 days." if "refund" in prompt.lower() else "The warranty lasts 2 years.",
                            "verdict": "SUPPORTED",
                            "evidence_quote": "Customers can request refunds within 30 days." if "refund" in prompt.lower() else "Hardware carries a 2-year warranty.",
                        }
                    ]
                }
            )
        )

    async def acompletion(**kwargs: Any) -> dict[str, Any]:
        return completion(**kwargs)

    fake_litellm = SimpleNamespace(
        completion=completion,
        acompletion=acompletion,
        cost_per_token=lambda **_: (0.0, 0.0),
    )

    cfg = _decoupled_config(tmp_path)
    with (
        patch.dict("sys.modules", {"litellm": fake_litellm}),
        patch("kalibrag.judges.litellm_judge.time.perf_counter", side_effect=fake_perf_counter),
    ):
        runner = Runner(cfg)
        result = asyncio.run(runner.arun()) if use_async else runner.run()

    assert result.error_count == 0
    by_id = {row["id"]: row for row in result.per_example}
    d1 = by_id["doc-1"]["metadata"]["judge_latency"]
    d2 = by_id["doc-2"]["metadata"]["judge_latency"]
    assert d1["stages"]["extraction"]["total_ms"] == pytest.approx(100.0)
    assert d1["stages"]["verification"]["total_ms"] == pytest.approx(250.0)
    assert d2["stages"]["extraction"]["total_ms"] == pytest.approx(200.0)
    assert d2["stages"]["verification"]["total_ms"] == pytest.approx(500.0)

    # judge_usage schema remains backwards compatible (no latency keys mixed in).
    assert result.judge_usage is not None
    assert set(result.judge_usage.keys()) == {
        "calls",
        "responses_with_usage",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cost_usd",
        "unpriced_calls",
        "models",
    }
    assert "judge_latency" not in result.aggregate()
    assert by_id["doc-1"]["scores"]["latency_ms"] < 50.0  # static adapter latency untouched

    lat = result.judge_latency
    assert lat is not None
    assert lat["docs"] == 2
    assert lat["calls"] == 4
    assert lat["total_ms"] == pytest.approx(1050.0)
    assert lat["mean_ms"] == pytest.approx(525.0)
    assert lat["p50_ms"] == pytest.approx(525.0)
    assert lat["p95_ms"] == pytest.approx(682.5)
    assert lat["stages"]["extraction"]["mean_ms"] == pytest.approx(150.0)
    assert lat["stages"]["verification"]["mean_ms"] == pytest.approx(375.0)

    # Reporters & RunStore surface judge_latency cleanly.
    run_info = build_run_info(cfg, result)
    md_path = tmp_path / "r.md"
    html_path = tmp_path / "r.html"
    json_path = tmp_path / "r.json"
    MarkdownReporter().render(result.per_example, str(md_path), run_info=run_info)
    HTMLReporter().render(result.per_example, str(html_path), run_info=run_info)
    JSONReporter().render(result.per_example, str(json_path), run_info=run_info)

    md_text = md_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")
    assert "Live judge latency (uncached):" in md_text
    assert "extraction: mean 150.0ms" in md_text
    assert "**Judge latency:** 350.0ms total (2 call(s)) — extraction: 100.0ms, verification: 250.0ms" in md_text
    assert "Live judge latency (uncached):" in html_text
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["metadata"]["judge_latency"]

    run_id = RunStore(str(tmp_path / "runs")).save(result, run_id="lat-test")
    stored = RunStore(str(tmp_path / "runs")).load(run_id)
    assert stored["judge_latency"]["total_ms"] == pytest.approx(1050.0)


def test_single_pass_stage_names_cache_hit_and_cli_and_sdk(tmp_path, capsys) -> None:
    calls = 0

    def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        prompt = kwargs["messages"][0]["content"]
        if "claims" in prompt.lower():
            return _chat_response(
                json.dumps({"claims": [{"claim": "Refunds are accepted within 30 days.", "verdict": "SUPPORTED", "evidence_quote": "Customers can request refunds within 30 days."}]})
            )
        return _chat_response("0.9")

    fake_litellm = SimpleNamespace(completion=completion, cost_per_token=lambda **_: (0.0, 0.0))
    cfg_path = tmp_path / "cfg.yaml"
    data_path = tmp_path / "one.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "id": "one",
                "input": "What is the refund window?",
                "output": "Refunds are accepted within 30 days.",
                "context": ["Customers can request refunds within 30 days."],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_path.write_text(
        f"track: rag\ndataset: {data_path}\nadapter: static\njudge_backend: litellm\n"
        f"judge_model: gpt-4o-mini\ncache: true\ncache_dir: {tmp_path / 'cache'}\n"
        f"output: {tmp_path / 'out.md'}\nmetrics: [faithfulness, context_precision, answer_relevancy]\n",
        encoding="utf-8",
    )

    ns = argparse.Namespace(
        config=str(cfg_path),
        save_run=False,
        no_save_run=False,
        run_id=None,
        isolated=False,
        no_cache=False,
        concurrency=None,
        faithfulness_mode=None,
        hallucination_penalty=None,
        rpm=None,
        tpm=None,
        use_async=False,
    )
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        assert cmd_run(ns) == 0
        first_out = capsys.readouterr().out
        assert calls == 3
        assert "Judge latency (live, uncached):" in first_out
        assert "faithfulness:" in first_out
        assert "context_precision:" in first_out
        assert "answer_relevancy:" in first_out

        # Second run hits cache -> zero live judge calls -> no phantom judge_latency.
        assert cmd_run(ns) == 0
        second_out = capsys.readouterr().out
        assert calls == 3
        assert "Judge latency (live, uncached):" not in second_out

        # SDK EvaluationResult.to_dict() includes judge_latency when live calls occur.
        sdk_res = evaluate(
            [
                {
                    "input": "What is the warranty?",
                    "output": "The warranty lasts 2 years.",
                    "context": ["Hardware carries a 2-year warranty."],
                }
            ],
            track="rag",
            judge_backend="litellm",
            judge_model="gpt-4o-mini",
            metrics=["faithfulness"],
            no_cache=True,
        )
        assert sdk_res.judge_latency is not None
        assert "faithfulness" in sdk_res.judge_latency["stages"]
        assert sdk_res.to_dict()["judge_latency"] == sdk_res.judge_latency


def test_judge_latency_excluded_from_auto_id_and_regression_diff() -> None:
    ex1 = EvalExample(input="Q?", metadata={"precomputed_output": "A", "judge_latency": {"calls": 1, "total_ms": 100.0}})
    ex2 = EvalExample(input="Q?", metadata={"precomputed_output": "A", "judge_latency": {"calls": 1, "total_ms": 950.0}})
    assert ex1.id == ex2.id
    regs = detect_regressions(
        [{"id": ex1.id, "input": "Q?", "scores": {"faithfulness": 1.0}, "metadata": ex1.metadata}],
        [{"id": ex2.id, "input": "Q?", "scores": {"faithfulness": 1.0}, "metadata": ex2.metadata}],
    )
    assert regs == []
