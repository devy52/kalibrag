"""Tests for v0.5.0 Phase 10 features — BF-007 variance-aware diffing."""

from __future__ import annotations

import argparse
import asyncio
import json
import math

import pytest

from kalibrag import EvalConfig, EvalExample, aevaluate, evaluate
from kalibrag.cli import cmd_compare, cmd_diff
from kalibrag.core.regression import (
    classify_regressions,
    detect_regressions,
    summarize_metric_significance,
)
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import Runner


def test_eval_config_rejects_invalid_repeats() -> None:
    for bad in (0, -2, True, False):
        with pytest.raises(ValueError, match="repeats"):
            EvalConfig(
                track="text_similarity",
                dataset=[{"input": "Q", "output": "A", "reference": "A"}],
                adapter="static",
                repeats=bad,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("use_async", [False, True])
def test_repeats_measure_variance_bypass_cache_and_persist(tmp_path, use_async: bool) -> None:
    call_count = 0

    def flaky_fn(question: str) -> str:
        nonlocal call_count
        call_count += 1
        # Returns "exact" on trials 1 & 2, "wrong" on trial 3 -> mean=2/3, std=0.57735
        return "exact" if call_count % 3 != 0 else "wrong"

    data = [{"input": "Q1", "reference": "exact"}]
    if use_async:
        res = asyncio.run(
            aevaluate(
                data,
                track="text_similarity",
                metrics=["exact_match"],
                adapter="callable",
                adapter_config={"fn": flaky_fn},
                no_cache=False,
                cache_dir=str(tmp_path / "cache"),
                repeats=3,
                save_run=True,
                run_id="rep-async",
                runs_dir=str(tmp_path / "runs"),
            )
        )
    else:
        res = evaluate(
            data,
            track="text_similarity",
            metrics=["exact_match"],
            adapter="callable",
            adapter_config={"fn": flaky_fn},
            no_cache=False,
            cache_dir=str(tmp_path / "cache"),
            repeats=3,
            save_run=True,
            run_id="rep-sync",
            runs_dir=str(tmp_path / "runs"),
        )

    assert call_count == 3
    row = res.per_example[0]
    assert row["scores"]["exact_match"] == pytest.approx(2.0 / 3.0)
    rstat = row["metadata"]["repeat_stats"]["exact_match"]
    assert rstat["repeats"] == 3
    assert rstat["min"] == 0.0
    assert rstat["max"] == 1.0
    assert rstat["values"] == [1.0, 1.0, 0.0]
    assert rstat["std"] == pytest.approx(math.sqrt(1.0 / 3.0), abs=1e-5)

    assert res.repeat_summary is not None
    assert res.repeat_summary["repeats"] == 3
    assert res.repeat_summary["metrics"]["exact_match"]["examples"] == 1
    assert res.to_dict()["repeat_summary"] == res.repeat_summary

    assert res.run_id is not None
    stored = RunStore(str(tmp_path / "runs")).load(res.run_id)
    assert stored["repeat_summary"] == res.repeat_summary

    # Auto-ID must match a single-pass run (repeat_stats excluded from hashing).
    ex1 = EvalExample(input="Q1", metadata={"repeat_stats": {"exact_match": {"std": 0.1}}})
    ex2 = EvalExample(input="Q1")
    assert ex1.id == ex2.id

    # repeats=1 keeps repeat_summary absent and skips repeat_stats bloat.
    single = Runner(
        EvalConfig(
            track="text_similarity",
            dataset=[{"input": "Q1", "output": "exact", "reference": "exact"}],
            adapter="static",
            metrics=["exact_match"],
            repeats=1,
        )
    ).run()
    assert single.repeat_summary is None
    assert "repeat_stats" not in single.per_example[0]["metadata"]


def test_classify_regressions_noise_tolerance_and_empirical_variance() -> None:
    rows_a = [
        {
            "id": "r1",
            "input": "Q1",
            "scores": {"faithfulness": 0.90},
            "metadata": {"repeat_stats": {"faithfulness": {"std": 0.05}}},
        },
        {
            "id": "r2",
            "input": "Q2",
            "scores": {"faithfulness": 0.90},
            "metadata": {"repeat_stats": {"faithfulness": {"std": 0.01}}},
        },
    ]
    rows_b = [
        {
            "id": "r1",
            "input": "Q1",
            "scores": {"faithfulness": 0.78},  # -0.12: within 2*hypot(0.05, 0.05)=0.1414
            "metadata": {"repeat_stats": {"faithfulness": {"std": 0.05}}},
        },
        {
            "id": "r2",
            "input": "Q2",
            "scores": {"faithfulness": 0.78},  # -0.12: exceeds 2*hypot(0.01, 0.01)=0.0283
            "metadata": {"repeat_stats": {"faithfulness": {"std": 0.01}}},
        },
    ]
    classified = classify_regressions(rows_a, rows_b, threshold=0.1)
    assert [r["id"] for r in classified["regressions"]] == ["r2"]
    assert [r["id"] for r in classified["within_noise"]] == ["r1"]
    assert classified["within_noise"][0]["status"] == "within_noise"
    assert [r["id"] for r in detect_regressions(rows_a, rows_b, threshold=0.1)] == ["r2"]

    # Explicit noise_tolerance suppresses 0.12 drop but catches 0.25 drop.
    rows_c = [
        {"id": "r1", "input": "Q1", "scores": {"faithfulness": 0.78}},
        {"id": "r2", "input": "Q2", "scores": {"faithfulness": 0.65}},
    ]
    exp = classify_regressions(
        [{"id": "r1", "input": "Q1", "scores": {"faithfulness": 0.90}}, {"id": "r2", "input": "Q2", "scores": {"faithfulness": 0.90}}],
        rows_c,
        threshold=0.1,
        noise_tolerance=0.15,
    )
    assert [r["id"] for r in exp["within_noise"]] == ["r1"]
    assert [r["id"] for r in exp["regressions"]] == ["r2"]

    # New example_error and finite->NaN are never suppressed even with huge noise_tolerance.
    fail_rows = classify_regressions(
        [
            {"id": "e1", "input": "E1", "scores": {"faithfulness": 1.0}},
            {"id": "n1", "input": "N1", "scores": {"faithfulness": 0.9}},
        ],
        [
            {"id": "e1", "input": "E1", "error": "boom", "scores": {}},
            {"id": "n1", "input": "N1", "scores": {"faithfulness": float("nan")}},
        ],
        threshold=0.1,
        noise_tolerance=10.0,
    )
    assert fail_rows["within_noise"] == []
    assert {r["id"] for r in fail_rows["regressions"]} == {"e1", "n1"}

    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="noise_tolerance"):
            classify_regressions(rows_a, rows_b, noise_tolerance=bad)  # type: ignore[arg-type]


def test_summarize_metric_significance_and_cli_diff_compare(tmp_path, capsys) -> None:
    rows_a = [{"id": f"i{i}", "input": f"Q{i}", "scores": {"faithfulness": 0.9}} for i in range(10)]
    rows_b_sig = [{"id": f"i{i}", "input": f"Q{i}", "scores": {"faithfulness": 0.3}} for i in range(10)]
    sig = summarize_metric_significance(rows_a, rows_b_sig, n_boot=300, seed=7)
    assert sig["faithfulness"]["delta"] == pytest.approx(-0.6)
    assert sig["faithfulness"]["status"] == "significant"

    rows_b_noisy = [
        {"id": f"i{i}", "input": f"Q{i}", "scores": {"faithfulness": 0.89 if i % 2 == 0 else 0.91}}
        for i in range(10)
    ]
    noisy = summarize_metric_significance(rows_a, rows_b_noisy, n_boot=300, seed=7)
    assert noisy["faithfulness"]["status"] == "within_noise"

    # CLI diff --noise-tolerance --bootstrap
    runs_dir = tmp_path / "runs"
    store = RunStore(str(runs_dir))
    r_base = Runner(
        EvalConfig(
            track="text_similarity",
            dataset=[
                {"id": "d1", "input": "Q1", "output": "ok", "reference": "ok"},
                {"id": "d2", "input": "Q2", "output": "ok", "reference": "ok"},
            ],
            adapter="static",
            metrics=["exact_match"],
        )
    ).run()
    r_cand = Runner(
        EvalConfig(
            track="text_similarity",
            dataset=[
                {"id": "d1", "input": "Q1", "output": "bad", "reference": "ok"},
                {"id": "d2", "input": "Q2", "output": "ok", "reference": "ok"},
            ],
            adapter="static",
            metrics=["exact_match"],
        )
    ).run()
    store.save(r_base, run_id="base")
    store.save(r_cand, run_id="cand")
    rc = cmd_diff(
        argparse.Namespace(
            run_a="base",
            run_b="cand",
            runs_dir=str(runs_dir),
            regression_threshold=0.1,
            noise_tolerance=1.0,
            bootstrap=True,
        )
    )
    assert rc == 0
    diff_out = capsys.readouterr().out
    assert "suppressed as within_noise" in diff_out
    assert "Paired bootstrap significance" in diff_out

    # CLI compare --config-a --config-b --noise-tolerance --bootstrap
    data_a = tmp_path / "a.jsonl"
    data_b = tmp_path / "b.jsonl"
    data_a.write_text(json.dumps({"id": "c1", "input": "Q1", "output": "ok", "reference": "ok"}) + "\n", encoding="utf-8")
    data_b.write_text(json.dumps({"id": "c1", "input": "Q1", "output": "nope", "reference": "ok"}) + "\n", encoding="utf-8")
    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"
    cfg_a.write_text(f"track: text_similarity\ndataset: {data_a}\nadapter: static\nmetrics: [exact_match]\ncache: false\n", encoding="utf-8")
    cfg_b.write_text(f"track: text_similarity\ndataset: {data_b}\nadapter: static\nmetrics: [exact_match]\ncache: false\n", encoding="utf-8")
    rc2 = cmd_compare(
        argparse.Namespace(
            dataset=None,
            config_a=str(cfg_a),
            config_b=str(cfg_b),
            regression_threshold=0.1,
            noise_tolerance=1.0,
            bootstrap=True,
        )
    )
    assert rc2 == 0
    cmp_out = capsys.readouterr().out
    assert "suppressed as within_noise" in cmp_out
    assert "Paired bootstrap significance" in cmp_out
