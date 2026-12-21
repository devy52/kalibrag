"""Offline regressions from the pre-0.4 audit (A01–A21)."""

import asyncio
import json
from unittest.mock import patch

import pytest
import kalibrag as k
from kalibrag.api import _compute_framework_stats
from kalibrag.core.runner import Runner
from kalibrag.core.regression import detect_regressions
from kalibrag.contracts.adapter import AdapterResponse
from kalibrag.evaluators.retrieval import RetrievalEvaluator
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_decoupled_dropped_claim():
    # Extraction found two statements. The verifier silently drops the false one.
    first = {
        "claims": [{"claim": "Paris is in France."}, {"claim": "Rome is in France."}]
    }
    second = {
        "claims": [
            {
                "claim": "Paris is in France.",
                "verdict": "SUPPORTED",
                "evidence_quote": "Paris is in France.",
            }
        ]
    }
    judge = LiteLLMJudge(model="offline")
    ev = k.RagEvaluator(
        judge=judge, metrics=["faithfulness"], extraction_mode="decoupled"
    )
    responses = [judge._parse_proof_payload(json.dumps(x)) for x in (first, second)]
    with patch.object(judge, "score_with_proof", side_effect=responses):
        with pytest.raises(ValueError, match="Incomplete verification"):
            ev.evaluate(
                "Where are these cities?",
                "Paris is in France. Rome is in France.",
                None,
                ["Paris is in France. Rome is in Italy."],
                {},
            )


def test_extra_score_field_does_not_erase_contradiction():
    payload = {
        "claims": [
            {"claim": "A", "verdict": "SUPPORTED"},
            {"claim": "B", "verdict": "CONTRADICTED", "score": 0},
        ]
    }
    for response in (json.dumps(payload), json.dumps(payload)[:-2]):
        score, proof = LiteLLMJudge._parse_proof_payload(response)
        assert score < 0.5
        assert proof["contradicted_claims"] == 1
        assert proof["total_claims"] == 2


def test_failure_does_not_vanish_from_diff():
    old = dict(id="a", input="Q", scores={"faithfulness": 1.0})
    new = dict(id="a", input="Q", scores={}, error="judge timeout")
    assert detect_regressions([old], [new])


def test_duplicate_ids_do_not_hide_drops():
    old = dict(id="a", input="Q", scores={"faithfulness": 1.0})
    bad = dict(old, scores={"faithfulness": 0.0})
    for before, after in [([old], [bad, old]), ([old, old], [bad])]:
        with pytest.raises(ValueError, match="Duplicate comparison key"):
            detect_regressions(before, after)


def test_cost_change_does_not_break_pairing():
    a, b = [k.EvalExample(input="Q", metadata={"cost": v}) for v in (0.01, 0.02)]
    assert a.id == b.id


def test_replaced_context_drops_stale_ids():
    ex = k.EvalExample(
        input="Q",
        context=["old text"],
        metadata={
            "context_metadata": [{"id": "doc-42"}],
            "relevant_chunks": ["doc-42"],
        },
    )
    _, ctx, _, meta, _ = Runner._unpack_adapter_response(
        ex, AdapterResponse(output="ok", context=["other text"]), 1
    )
    assert (
        RetrievalEvaluator(metrics=["recall_at_k"]).evaluate(
            "Q", "ok", None, ctx, meta
        )["recall_at_k"]
        == 0
    )


def test_empty_retrieval_does_not_disappear():
    rows = [
        dict(
            input=f"Q{i}", output="A", context=c, metadata={"relevant_chunks": ["abc"]}
        )
        for i, c in enumerate([["abc"], []])
    ]
    run = k.evaluate(
        rows,
        track="retrieval",
        judge_backend="dummy",
        metrics=["ndcg_at_k"],
        thresholds=[dict(metric="ndcg_at_k", min=0.9)],
    )
    assert run.scores["ndcg_at_k"] == 0.5
    assert not run.passed, run.scores


@pytest.mark.parametrize(
    "kw",
    [
        {"min": float("nan")},
        {"tail_percentile": 200, "tail_min": 0.5},
        {"max_failure_rate": 2, "failure_below": 0.5},
    ],
)
def test_invalid_gate_rejected(kw):
    with pytest.raises(ValueError):
        k.ThresholdConfig(metric="faithfulness", **kw)


def test_empty_run_cannot_pass():
    with pytest.raises(ValueError, match="no examples"):
        k.evaluate(
            [], track="text_similarity", judge_backend="dummy", metrics=["exact_match"]
        )


def test_empty_tracks_rejected():
    with pytest.raises(ValueError):
        k.EvalConfig(
            track=[], dataset=[{"input": "Q", "output": "A"}], adapter="static"
        )


def test_unequal_columns_rejected():
    with pytest.raises(ValueError):
        k.to_eval_examples({"output": ["A"], "input": ["Q1", "Q2"]})


def test_raw_jsonl_with_url():
    raw = json.dumps({"input": "source?", "output": "https://example.com/doc"})
    assert len(k.load_dataset(raw)) == 1


def test_f1_when_all_predictions_wrong():
    rows = [dict(ground_truth_label=i, fw={"faithfulness": 1 - i}) for i in [0, 1]]
    assert _compute_framework_stats(rows, "fw")["f1"] == 0


def test_missing_only_framework_explicit():
    with patch("kalibrag.api.importlib.util.find_spec", return_value=None):
        with pytest.raises(ValueError, match="No requested framework"):
            k.compare([dict(input="Q", output="A")], frameworks=["ragas"])


def test_numeric_graded_ids():
    score = RetrievalEvaluator(metrics=["ndcg_at_k"]).evaluate(
        "Q", "A", None, ["42"], {"relevance_scores": {42: 3}}
    )
    assert score["ndcg_at_k"] == 1.0


def test_saved_ensemble_backend(tmp_path):
    from kalibrag.core.run_store import RunStore

    config = k.EvalConfig(
        track="text_similarity",
        metrics=["exact_match"],
        cache=False,
        adapter="static",
        dataset=[{"input": "Q", "reference": "A", "output": "A"}],
        ensemble_models=["offline-a", "offline-b"],
    )
    runner = Runner(config)
    assert isinstance(runner._prepare_components()[2], k.EnsembleJudge)
    history = RunStore(str(tmp_path))
    saved = history.load(history.save(runner.run()))
    assert saved["judge_backend"] == "ensemble"
    assert saved["judge_config"]["models"] == ["offline-a", "offline-b"]
    assert saved["judge_config"]["aggregation"] == "mean"


def test_blank_path_is_not_covered():
    assert k.compute_multi_hop_path_coverage([], [["   "]]) != 1.0


def test_config_validate_rejects_invalid_extraction(tmp_path):
    import argparse
    from kalibrag.cli import cmd_validate, ConfigError

    path = tmp_path / "config.yaml"
    path.write_text(
        json.dumps(
            dict(
                track="rag",
                judge_backend="dummy",
                adapter="static",
                dataset=[dict(input="Q", output="A")],
                evaluator_config={"extraction_mode": "typo"},
            )
        )
    )
    with pytest.raises(ValueError):
        Runner(k.EvalConfig.from_yaml(str(path))).run()
    with pytest.raises(ConfigError):
        cmd_validate(argparse.Namespace(config=str(path)))


def test_nested_label_is_normalized_like_top_level():
    a, b = k.to_eval_examples(
        [
            dict(input="Q", ground_truth_label="faithful"),
            dict(input="Q", metadata={"ground_truth_label": "faithful"}),
        ]
    )
    assert a.metadata["ground_truth_label"] == b.metadata["ground_truth_label"]


def test_nan_does_not_pass_pytest_helper():
    judge = k.DummyJudgeBackend()
    with patch.object(judge, "score_with_proof", return_value=(float("nan"), {})):
        with pytest.raises((AssertionError, ValueError)):
            k.assert_faithful("Q", "A", ["A"], judge=judge)


def test_extraction_mode_forwarded_to_pytest_evaluator():
    judge = k.DummyJudgeBackend()
    with patch.object(
        judge,
        "score_with_proof",
        return_value=(1.0, {"claims": [{"claim": "A", "verdict": "SUPPORTED"}]}),
    ) as calls:
        k.assert_faithful("Q", "A", ["A"], judge=judge, extraction_mode="decoupled")
    assert calls.call_count == 2


@pytest.mark.parametrize("reporter", ["markdown", "html"])
@pytest.mark.parametrize("case", ["repeated", "missing", "zero_percentile"])
def test_report_agrees_with_gate(case, reporter, tmp_path):
    rows = [
        dict(input="Q1", output="A", reference="A"),
        dict(input="Q2", output="B", reference="A"),
    ]
    if case == "repeated":
        rules = [dict(min=0.9), dict(max=1)]
    elif case == "missing":
        del rows[1]["reference"]
        rules = [dict(worst_case_min=0.9)]
    else:
        rules = [dict(tail_min=0.02, tail_percentile=0)]
    result = k.evaluate(
        rows,
        track="text_similarity",
        metrics=["exact_match"],
        judge_backend="dummy",
        thresholds=[dict(metric="exact_match", **rule) for rule in rules],
    )
    assert not result.passed
    path = tmp_path / "report.txt"
    result.save_report(str(path), reporter)
    report = path.read_text(encoding="utf-8")
    assert ("❌ Fail" if reporter == "markdown" else "FAIL (") in report


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "variant", ["reordered", "missing", "extra", "changed", "duplicate", "invalid"]
)
def test_locked_claim_identity(variant, asynchronous):
    extraction = {"claims": [{"claim": "A"}, {"claim": "B"}]}
    a = {"claim_id": "1", "claim": "A", "verdict": "SUPPORTED"}
    b = {"claim_id": "2", "claim": "B", "verdict": "SUPPORTED"}
    variants = {
        "reordered": [b, a],
        "missing": [a],
        "extra": [a, b, b],
        "changed": [a, dict(b, claim="C")],
        "duplicate": [a, a],
        "invalid": [a, dict(b, verdict="UNKNOWN")],
    }
    judge = k.DummyJudgeBackend()
    ev = k.RagEvaluator(
        judge=judge, metrics=["faithfulness"], extraction_mode="decoupled"
    )

    def run():
        args = ("Q", "A and B", None, ["A and B"], {})
        if asynchronous:
            return asyncio.run(ev.aevaluate(*args))
        return ev.evaluate(*args)

    method = "ascore_with_proof" if asynchronous else "score_with_proof"
    with patch.object(
        judge,
        method,
        side_effect=[(1.0, extraction), (1.0, {"claims": variants[variant]})],
    ):
        if variant == "reordered":
            assert run()["faithfulness"] == 1.0
        else:
            with pytest.raises(ValueError, match="verification|locked claim"):
                run()


def test_incomplete_ensemble_member_rejected_on_cache_replay(tmp_path):
    from kalibrag.core.cache import CachingJudgeBackend, FileCache

    first, second = k.DummyJudgeBackend(), k.DummyJudgeBackend()
    ensemble = k.EnsembleJudge(judges=[first, second])
    judge = CachingJudgeBackend(ensemble, FileCache(str(tmp_path)))
    ev = k.RagEvaluator(
        judge=judge, metrics=["faithfulness"], extraction_mode="decoupled"
    )
    extracted = {"claims": [{"claim": "A"}, {"claim": "B"}]}
    verified = {"claims": [{"claim": v, "verdict": "SUPPORTED"} for v in ("A", "B")]}
    bad = {"claims": verified["claims"][:1]}
    with (
        patch.object(
            first, "score_with_proof", side_effect=[(1.0, extracted), (1.0, verified)]
        ),
        patch.object(
            second, "score_with_proof", side_effect=[(1.0, extracted), (1.0, bad)]
        ),
    ):
        for _ in range(2):
            with pytest.raises(ValueError, match="Incomplete verification"):
                ev.evaluate("Q", "A and B", None, ["A and B"], {})
    assert judge.hits == 2


def test_cli_comparison_reports_lost_coverage(capsys):
    from kalibrag.cli import _compare_rows

    old = dict(id="a", input="Q", scores={"faithfulness": 1.0})
    _compare_rows(
        [old, dict(old, id="b")], [dict(old, scores={}, error="timeout")], 0.1
    )
    output = capsys.readouterr().out
    assert "baseline only: 1" in output
    assert "missing metric values: 1" in output
    assert "example_error" in output


def test_empty_retrieval_distinct_from_unknown_labels():
    ev = RetrievalEvaluator(metrics=["precision_at_k", "ndcg_at_k"])
    assert ev.evaluate("Q", "A", None, [], {}) == {}
    assert ev.evaluate("Q", "A", None, [], {"relevant_chunks": ["a"]}) == {
        "precision_at_k": 0.0,
        "ndcg_at_k": 0.0,
    }
