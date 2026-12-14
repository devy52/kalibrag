"""Regression tests for kalibrag v0.3.6 fixes surfaced by RepoSage evaluation."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from kalibrag.adapters.http import HttpAdapter
from kalibrag.api import evaluate
from kalibrag.core.config import EvalConfig
from kalibrag.core.context import normalize_context
from kalibrag.core.regression import detect_regressions
from kalibrag.core.runner import Runner, validate_metrics_for_tracks
from kalibrag.evaluators.graph import GraphEvaluator
from kalibrag.evaluators.retrieval import RetrievalEvaluator
from kalibrag.judges.litellm_judge import LiteLLMJudge


def test_normalize_context_excerpt_snippet_and_extra_text_fields() -> None:
    texts, metas = normalize_context(
        [
            {"excerpt": "FastAPI supports path params.", "chunkId": "c1"},
            {"snippet": "Query params follow the ?.", "source": "docs"},
        ]
    )
    assert texts == ["FastAPI supports path params.", "Query params follow the ?."]
    assert metas == [{"chunkId": "c1"}, {"source": "docs"}]

    custom_texts, custom_metas = normalize_context(
        [{"body": "Preferred custom body", "text": "Fallback text", "id": "b1"}],
        extra_text_fields=("body",),
    )
    assert custom_texts == ["Preferred custom body"]
    assert custom_metas == [{"text": "Fallback text", "id": "b1"}]


def test_http_adapter_output_key_sequence_context_text_key_and_trust_env_false() -> None:
    adapter = HttpAdapter(
        "http://127.0.0.1:8099/v1/ask",
        output_key=["text", "reason", "question"],
        context_key="citations",
        context_text_key="body",
        trust_env=False,
    )
    assert adapter.output_key == "text"
    assert adapter.output_keys == ("text", "reason", "question")

    # Union-typed responses: answer uses `text`, refusal uses `reason`, clarify uses `question`.
    refusal = adapter._parse_response(
        json.dumps(
            {
                "reason": "Request blocked by output policy.",
                "citations": [{"body": "Allowed citation body", "chunkId": "c-1"}],
                "traceId": "t-1",
            }
        ).encode("utf-8"),
        latency_ms=12.0,
    )
    assert refusal.output == "Request blocked by output policy."
    assert refusal.context == ["Allowed citation body"]
    assert refusal.metadata is not None
    assert refusal.metadata["traceId"] == "t-1"
    assert refusal.metadata["context_metadata"] == [{"chunkId": "c-1"}]

    clarify = adapter._parse_response(
        json.dumps({"question": "Which FastAPI version?", "citations": []}).encode("utf-8"),
        latency_ms=8.0,
    )
    assert clarify.output == "Which FastAPI version?"
    assert clarify.context == []

    # Empty output_key is rejected.
    with pytest.raises(ValueError, match="output_key"):
        HttpAdapter("http://127.0.0.1:8099/v1/ask", output_key=[])

    # trust_env=False uses build_opener(ProxyHandler({})) instead of default urlopen.
    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps({"text": "ok", "citations": []}).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False
    fake_opener = MagicMock()
    fake_opener.open.return_value = fake_resp

    with patch("urllib.request.build_opener", return_value=fake_opener) as mock_build_opener, patch(
        "urllib.request.ProxyHandler"
    ) as mock_proxy_handler, patch("urllib.request.urlopen") as mock_urlopen:
        res = adapter.run("hello")

    assert res.output == "ok"
    mock_proxy_handler.assert_called_once_with({})
    mock_build_opener.assert_called_once()
    fake_opener.open.assert_called_once()
    mock_urlopen.assert_not_called()


def test_retrieval_evaluator_falls_through_chunk_uuid_to_slug_match() -> None:
    evaluator = RetrievalEvaluator()
    context = [
        "[chunk: 8b9c1a2d-0001] (tutorial/path-params) Path parameters are declared with curly braces.",
        "[chunk: 8b9c1a2d-0002] (tutorial/query-params) Query parameters are function args.",
    ]

    slug_scores = evaluator.evaluate(
        "How do path params work?",
        "Declare path parameters with curly braces.",
        reference=None,
        context=context,
        metadata={"relevant_chunks": ["tutorial/path-params"]},
    )
    assert slug_scores["recall_at_k"] == 1.0
    assert slug_scores["mrr"] == 1.0

    # When relevant_chunks contains the UUID itself, Pattern 1 still matches it directly.
    uuid_scores = evaluator.evaluate(
        "How do query params work?",
        "Query parameters are function args.",
        reference=None,
        context=context,
        metadata={"relevant_chunks": ["8b9c1a2d-0002"]},
    )
    assert uuid_scores["recall_at_k"] == 1.0
    assert uuid_scores["mrr"] == 0.5


@pytest.mark.parametrize(
    "refusal_text",
    [
        "I do not have sufficient information to answer this question.",
        "Request refused because supporting evidence is missing.",
        "Response blocked by output policy due to unverified external link.",
        "Confidence score is below threshold to answer safely.",
    ],
)
def test_graph_evaluator_detects_production_refusal_markers(refusal_text: str) -> None:
    evaluator = GraphEvaluator()
    scores = evaluator.evaluate(
        "Unanswerable question",
        refusal_text,
        reference=None,
        context=["unrelated chunk"],
        metadata={"answerable": False},
    )
    assert scores["abstained"] == 1.0
    assert scores["abstention_correct"] == 1.0


def test_detect_regressions_ranks_quality_drops_ahead_of_latency_noise() -> None:
    rows_a = [
        {
            "id": f"ex-{i}",
            "input": f"query {i}",
            "scores": {"latency_ms": 20.0, "faithfulness": 1.0},
        }
        for i in range(25)
    ]
    rows_b = [
        {
            "id": f"ex-{i}",
            "input": f"query {i}",
            "scores": {
                "latency_ms": 350.0,
                "faithfulness": 0.0 if i == 24 else 1.0,
            },
        }
        for i in range(25)
    ]
    regressions = detect_regressions(rows_a, rows_b)
    assert len(regressions) == 26
    assert regressions[0]["metric"] == "faithfulness"
    assert regressions[0]["delta"] == -1.0
    assert all(r["metric"] == "latency_ms" for r in regressions[1:])


def test_multitrack_track_name_collision_and_per_track_metrics_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg_dir = tmp_path / "custom_tracks"
    pkg_dir.mkdir()
    (pkg_dir / "aliased_eval.py").write_text(
        textwrap.dedent(
            """
            from kalibrag.contracts.evaluator import BaseEvaluator

            class DomainEvaluator(BaseEvaluator):
                TRACK_NAME = "domain"
                ALL_METRICS = ("citation_validity", "refusal_accuracy")

                def __init__(self, judge=None, metrics=None):
                    self.metrics = metrics or list(self.ALL_METRICS)

                def evaluate(self, example_input, output, reference, context, metadata):
                    out = {}
                    if "citation_validity" in self.metrics:
                        out["citation_validity"] = 1.0
                    if "refusal_accuracy" in self.metrics:
                        out["refusal_accuracy"] = 0.5
                    return out

            class OtherAliasEvaluator(BaseEvaluator):
                TRACK_NAME = "domain"

                def __init__(self, judge=None, metrics=None):
                    self.metrics = metrics

                def evaluate(self, example_input, output, reference, context, metadata):
                    return {"other": 1.0}
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(pkg_dir))

    dataset = [{"input": "q1", "context": ["ctx"], "metadata": {"precomputed_output": "ans"}}]

    # Concise TRACK_NAME prefix + per-track metrics dict scoping.
    res = evaluate(
        dataset,
        track=["retrieval", "aliased_eval:DomainEvaluator"],
        metrics={
            "retrieval": ["chunk_utilization"],
            "aliased_eval:DomainEvaluator": ["citation_validity"],
        },
        adapter="static",
        judge_backend="dummy",
    )
    scores = res.per_example[0]["scores"]
    assert "domain.citation_validity" in scores
    assert "domain.refusal_accuracy" not in scores
    assert "aliased_eval:DomainEvaluator.citation_validity" not in scores
    assert "retrieval.chunk_utilization" in scores
    assert "retrieval.mrr" not in scores

    # Validation still catches typos on built-in tracks even alongside a custom evaluator lacking ALL_METRICS.
    with pytest.raises(ValueError, match="Unknown metric"):
        validate_metrics_for_tracks(
            {"retrieval": ["nonexistent_metric"], "aliased_eval:OtherAliasEvaluator": ["other"]},
            [
                ("retrieval", RetrievalEvaluator),
                ("aliased_eval:OtherAliasEvaluator", __import__("aliased_eval").OtherAliasEvaluator),
            ],
        )

    # Unknown track key in metrics dict raises ValueError.
    with pytest.raises(ValueError, match="Unknown track"):
        validate_metrics_for_tracks({"bogus": ["mrr"]}, [("retrieval", RetrievalEvaluator)])

    # Colliding TRACK_NAME aliases fall back to raw track names so scores don't overwrite.
    cfg = EvalConfig(
        track=["aliased_eval:DomainEvaluator", "aliased_eval:OtherAliasEvaluator"],
        dataset=dataset,
        adapter="static",
        judge_backend="dummy",
    )
    collided = Runner(cfg).run().per_example[0]["scores"]
    assert "aliased_eval:DomainEvaluator.citation_validity" in collided
    assert "aliased_eval:OtherAliasEvaluator.other" in collided


def test_litellm_judge_suppresses_debug_info_banners() -> None:
    fake_litellm = SimpleNamespace(
        suppress_debug_info=False,
        exceptions=SimpleNamespace(),
        completion=MagicMock(
            return_value={
                "choices": [{"message": {"content": '{"score": 0.9, "reasoning": "ok"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        ),
        cost_per_token=MagicMock(return_value=(0.0, 0.0)),
    )
    judge = LiteLLMJudge(model="gpt-4o-mini")
    with patch.dict("sys.modules", {"litellm": fake_litellm}):
        score = judge.score("Evaluate quality")
    assert score == 0.9
    assert fake_litellm.suppress_debug_info is True


def test_http_adapter_multi_context_keys_and_retrieval_context_metadata_ids() -> None:
    adapter = HttpAdapter(
        "http://127.0.0.1:8099/v1/ask",
        output_key=["text", "reason"],
        context_key=["citations", "similar"],
        trust_env=False,
    )
    payload = json.dumps(
        {
            "text": "Use Path() for path parameters.",
            "citations": [
                {"excerpt": "Path parameters use curly braces.", "chunkId": "c-101", "url": "tutorial/path-params"}
            ],
            "similar": [
                {"excerpt": "Query parameters follow ?.", "chunkId": "c-202", "url": "tutorial/query-params"}
            ],
        }
    ).encode("utf-8")
    resp = adapter._parse_response(payload, latency_ms=5.0)
    assert resp.context == [
        "Path parameters use curly braces.",
        "Query parameters follow ?.",
    ]
    assert "similar" not in (resp.metadata or {})
    assert (resp.metadata or {})["context_metadata"] == [
        {"chunkId": "c-101", "url": "tutorial/path-params"},
        {"chunkId": "c-202", "url": "tutorial/query-params"},
    ]

    evaluator = RetrievalEvaluator()
    slug_scores = evaluator.evaluate(
        "How do query params work?",
        resp.output,
        reference=None,
        context=resp.context,
        metadata={**(resp.metadata or {}), "relevant_chunks": ["tutorial/query-params"]},
    )
    assert slug_scores["recall_at_k"] == 1.0
    assert slug_scores["mrr"] == 0.5

    uuid_scores = evaluator.evaluate(
        "How do path params work?",
        resp.output,
        reference=None,
        context=resp.context,
        metadata={**(resp.metadata or {}), "relevant_chunks": ["c-101"]},
    )
    assert uuid_scores["recall_at_k"] == 1.0
    assert uuid_scores["mrr"] == 1.0


def test_cli_print_regressions_splits_quality_and_latency_counts(capsys: pytest.CaptureFixture[str]) -> None:
    from kalibrag.cli import _print_regressions

    mixed = [
        {"metric": "faithfulness", "before": 1.0, "after": 0.0, "delta": -1.0, "input": "q1"},
        {"metric": "latency_ms", "before": 20.0, "after": 300.0, "delta": 280.0, "input": "q1"},
        {"metric": "latency_ms", "before": 25.0, "after": 280.0, "delta": 255.0, "input": "q2"},
    ]
    _print_regressions(mixed, threshold=0.1)
    out = capsys.readouterr().out
    assert "1 quality regression(s) found (threshold: 0.1):" in out
    assert "2 latency/cost regression(s) found" in out

    latency_only = [
        {"metric": "latency_ms", "before": 20.0, "after": 300.0, "delta": 280.0, "input": "q1"},
    ]
    _print_regressions(latency_only, threshold=0.1)
    out2 = capsys.readouterr().out
    assert "No quality regressions found (threshold: 0.1)." in out2
    assert "1 latency/cost regression(s) found" in out2
