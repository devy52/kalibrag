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


# ---------------------------------------------------------------------------
# BF-009 — Temporal / superseded-context contradiction breakdown (ADR-020)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_async", [False, True])
def test_bf009_temporal_vs_direct_contradiction_breakdown(tmp_path, use_async: bool) -> None:
    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.core.report import MarkdownReporter
    from kalibrag.evaluators.rag import RagEvaluator, classify_contradiction_claims

    class _StubJudge(BaseJudgeBackend):
        def __init__(self, claim: str, verdict: str, quote: str | None) -> None:
            self._claim = claim
            self._verdict = verdict
            self._quote = quote

        def score(self, prompt: str) -> float:
            return 0.0

        def score_with_proof(self, prompt: str):
            return 0.0, {
                "claims": [
                    {
                        "claim": self._claim,
                        "verdict": self._verdict,
                        "evidence_quote": self._quote,
                    }
                ]
            }

    chunks = [
        "Refund window is 14 days for standard orders.",
        "Refund window is 30 days for standard orders.",
    ]
    base_meta = {
        "context_metadata": [
            {"as_of": "2024-01-01"},
            {"as_of": "2026-01-01"},
        ]
    }

    # 1. Answer echoes superseded 14-day policy -> stale_context_conflict
    from typing import Any

    stale_meta: dict[str, Any] = {**base_meta}
    ev_stale = RagEvaluator(
        judge=_StubJudge("Refund window is 14 days.", "CONTRADICTED", "Refund window is 30 days for standard orders."),
        metrics=["faithfulness", "contradiction_rate"],
    )
    scores_stale = (
        asyncio.run(ev_stale.aevaluate("Refund window?", "Refund window is 14 days.", None, chunks, stale_meta))
        if use_async
        else ev_stale.evaluate("Refund window?", "Refund window is 14 days.", None, chunks, stale_meta)
    )
    assert scores_stale["contradiction_rate"] == 1.0
    diag_stale = stale_meta["rag_diagnostics"]
    assert diag_stale["stale_contradiction_rate"] == 1.0
    assert diag_stale["direct_contradiction_rate"] == 0.0
    assert diag_stale["contradiction_breakdown"]["stale_context_conflict"] == 1
    assert diag_stale["contradiction_breakdown"]["direct_fabrication_or_conflict"] == 0
    assert diag_stale["contradiction_breakdown"]["claims"][0]["reason"] == "answer_aligned_with_superseded_chunk"

    # 2. Pure fabrication ("90 days") -> direct_fabrication_or_conflict
    direct_meta: dict[str, Any] = {**base_meta}
    ev_direct = RagEvaluator(
        judge=_StubJudge("Refund window is 90 days.", "CONTRADICTED", "Refund window is 30 days for standard orders."),
        metrics=["faithfulness", "contradiction_rate"],
    )
    scores_direct = (
        asyncio.run(ev_direct.aevaluate("Refund window?", "Refund window is 90 days.", None, chunks, direct_meta))
        if use_async
        else ev_direct.evaluate("Refund window?", "Refund window is 90 days.", None, chunks, direct_meta)
    )
    assert scores_direct["contradiction_rate"] == 1.0
    diag_direct = direct_meta["rag_diagnostics"]
    assert diag_direct["stale_contradiction_rate"] == 0.0
    assert diag_direct["direct_contradiction_rate"] == 1.0
    assert diag_direct["contradiction_breakdown"]["direct_fabrication_or_conflict"] == 1

    # 3. Expired chunk via valid_until < reference_date & explicit status/superseded_by
    exp_cb = classify_contradiction_claims(
        [{"claim": "Fee is waived.", "verdict": "CONTRADICTED", "evidence_quote": "Fee is waived under promo."}],
        ["Fee is waived under promo.", "Fee is $25."],
        {
            "reference_date": "2026-06-01",
            "context_metadata": [{"valid_until": "2025-12-31"}, {"status": "active"}],
        },
    )
    assert exp_cb is not None and exp_cb["stale_context_conflict"] == 1
    assert exp_cb["claims"][0]["reason"] == "cited_stale_or_expired_chunk"

    sup_cb = classify_contradiction_claims(
        [{"claim": "Old SLA is 5 days.", "verdict": "CONTRADICTED", "evidence_quote": "SLA is 5 days."}],
        ["SLA is 5 days.", "SLA is 2 days."],
        {"context_metadata": [{"status": "superseded", "superseded_by": "v2"}, {}]},
    )
    assert sup_cb is not None and sup_cb["stale_context_conflict"] == 1

    # 4. No temporal metadata -> zero false positives
    plain_cb = classify_contradiction_claims(
        [{"claim": "Refund window is 14 days.", "verdict": "CONTRADICTED", "evidence_quote": "Refund window is 30 days."}],
        chunks,
        {},
    )
    assert plain_cb is not None
    assert plain_cb["stale_context_conflict"] == 0
    assert plain_cb["direct_fabrication_or_conflict"] == 1

    # 5. MarkdownReporter emits temporal breakdown only when stale conflicts > 0
    rows_with_stale = [
        {"input": "Refund?", "output": "14 days", "scores": scores_stale, "metadata": stale_meta},
        {"input": "Refund?", "output": "90 days", "scores": scores_direct, "metadata": direct_meta},
    ]
    md_stale = tmp_path / "temporal.md"
    MarkdownReporter().render(rows_with_stale, str(md_stale), run_info={"track": "rag"})
    text_stale = md_stale.read_text(encoding="utf-8")
    assert "Temporal contradiction breakdown:" in text_stale
    assert "1 stale-context conflict(s), 1 direct fabrication/conflict(s)" in text_stale
    assert "Temporal conflict breakdown:" in text_stale

    md_direct = tmp_path / "direct_only.md"
    MarkdownReporter().render(
        [{"input": "Refund?", "output": "90 days", "scores": scores_direct, "metadata": direct_meta}],
        str(md_direct),
        run_info={"track": "rag"},
    )
    assert "Temporal contradiction breakdown:" not in md_direct.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# BF-010 — GraphRAG entity-bridging hop coverage (ADR-021)
# ---------------------------------------------------------------------------


def test_bf010_bridge_hop_coverage_and_graph_evaluator_parity() -> None:
    import kalibrag
    from kalibrag.evaluators.graph import GraphEvaluator, compute_bridge_hop_coverage

    assert kalibrag.compute_bridge_hop_coverage is compute_bridge_hop_coverage
    assert "compute_bridge_hop_coverage" in kalibrag.__all__
    assert "bridge_hop_coverage" in GraphEvaluator.ALL_METRICS

    # 1. Endpoint entities mentioned lexically, but bridge hop is broken -> 0.0
    ev = GraphEvaluator(
        metrics=["entity_coverage", "multi_hop_path_coverage", "bridge_hop_coverage"]
    )
    broken_meta = {
        "gold_entities": ["Alice", "Project Orion"],
        "subgraph_edges": [("Alice", "LEADS", "Team Alpha")],
        "gold_paths": [["Alice", "Team Alpha", "Project Orion"]],
    }
    broken_sync = ev.evaluate("Q?", "Alice works on Project Orion.", None, None, broken_meta)
    broken_async = asyncio.run(
        ev.aevaluate("Q?", "Alice works on Project Orion.", None, None, broken_meta)
    )
    assert broken_sync == broken_async
    assert broken_sync["entity_coverage"] == 1.0
    assert broken_sync["multi_hop_path_coverage"] == 0.0
    assert broken_sync["bridge_hop_coverage"] == 0.0

    # 2. Partial 3-hop chain: B bridged on both sides, C missing (C, D) -> 0.5 vs whole-path 0.0
    partial_meta = {
        "subgraph_edges": [("A", "r", "B"), ("B", "r", "C")],
        "gold_paths": [["A", "B", "C", "D"]],
    }
    partial_scores = ev.evaluate("Q?", "A -> B -> C", None, None, partial_meta)
    assert partial_scores["multi_hop_path_coverage"] == 0.0
    assert partial_scores["bridge_hop_coverage"] == 0.5

    # 3. Full connected paths with 0-indexed int IDs and dict {"from", "to"} edges -> 1.0
    assert (
        compute_bridge_hop_coverage(
            retrieved_edges=[
                {"from": 0, "to": 1},
                {"from": 1, "to": 2},
                {"from": 2, "to": 3},
            ],
            gold_paths=[[0, 1, 2], [1, 2, 3]],
        )
        == 1.0
    )

    # 4. Absent, empty, blank, or 1-hop-only gold_paths -> None / omitted
    for empty_paths in (None, [], [["   "]], [["A", "B"]], [[""]]):
        assert compute_bridge_hop_coverage([("A", "r", "B")], empty_paths) is None
    omitted = ev.evaluate(
        "Q?",
        "A and B",
        None,
        None,
        {"subgraph_edges": [("A", "r", "B")], "gold_paths": [["A", "B"]]},
    )
    assert "bridge_hop_coverage" not in omitted
