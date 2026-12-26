"""Native pytest assertion helpers for RAG and GraphRAG regression suites.

Purpose:
    Provides drop-in sync and async Python/pytest assertion gates
    (``assert_faithful``, ``assert_rag_quality``, ``assert_graph_grounded`` and
    ``aassert_*`` counterparts) that raise diagnostic ``AssertionError``
    messages without pulling heavy test-runner frameworks.
Inputs:
    Question, generated answer, retrieved context/metadata, threshold cutoffs,
    and an optional ``BaseJudgeBackend`` (defaults to ``LiteLLMJudge``).
Outputs:
    Returns the computed metric dictionary on pass; raises ``AssertionError``
    containing exact scores, thresholds, and failure diagnostics on fail.
Architecture fit:
    Lightweight CI testing interface over ``RagEvaluator`` and ``GraphEvaluator``.
    Note: public functions intentionally avoid the ``test_`` prefix so pytest does
    not collect library helpers as test cases.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.context import normalize_context
from kalibrag.evaluators.graph import GraphEvaluator
from kalibrag.evaluators.rag import RagEvaluator


def _resolve_rag_judge(
    judge: Optional[BaseJudgeBackend],
    eval_kwargs: dict[str, Any],
) -> tuple[BaseJudgeBackend, dict[str, Any]]:
    """Build or reuse a judge backend and split evaluator-specific kwargs."""
    remaining = dict(eval_kwargs)
    default_mode = getattr(judge, "faithfulness_mode", "strict") if judge is not None else "strict"
    default_penalty = getattr(judge, "hallucination_penalty", 0.5) if judge is not None else 0.5
    faithfulness_mode = str(remaining.pop("faithfulness_mode", default_mode))
    hallucination_penalty = float(remaining.pop("hallucination_penalty", default_penalty))
    metrics = remaining.pop("metrics", None)
    extraction_mode = remaining.pop("extraction_mode", "single_pass")

    if judge is None:
        from kalibrag.judges.litellm_judge import LiteLLMJudge

        model = str(remaining.pop("model", "gpt-4o-mini"))
        judge = LiteLLMJudge(
            model=model,
            faithfulness_mode=faithfulness_mode,
            hallucination_penalty=hallucination_penalty,
            **remaining,
        )
    elif remaining:
        raise TypeError(
            f"Unexpected keyword argument(s): {', '.join(sorted(remaining))}"
        )
    return judge, {
        "faithfulness_mode": faithfulness_mode,
        "hallucination_penalty": hallucination_penalty,
        "metrics": metrics,
        "extraction_mode": extraction_mode,
    }


def _build_faithful_evaluator(
    judge: Optional[BaseJudgeBackend],
    eval_kwargs: dict[str, Any],
) -> RagEvaluator:
    resolved_judge, ev_kwargs = _resolve_rag_judge(judge, eval_kwargs)
    metrics = list(
        ev_kwargs["metrics"]
        or ["faithfulness", "claim_support_ratio", "contradiction_rate", "ungrounded_rate"]
    )
    return RagEvaluator(
        judge=resolved_judge,
        metrics=metrics,
        faithfulness_mode=ev_kwargs["faithfulness_mode"],
        hallucination_penalty=ev_kwargs["hallucination_penalty"],
        extraction_mode=ev_kwargs["extraction_mode"],
    )


def _below(score: float, threshold: float) -> bool:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Quality threshold must be finite and in [0, 1]")
    if not math.isfinite(score):
        raise AssertionError("Judge returned a non-finite score")
    return score < threshold


def _check_faithful_scores(
    scores: dict[str, float],
    meta: dict[str, Any],
    threshold: float,
) -> dict[str, float]:
    score = float(scores.get("faithfulness", 0.0))
    if _below(score, threshold):
        diag = meta.get("rag_diagnostics") or {}
        failure_mode = diag.get("failure_mode", "unknown")
        proof = meta.get("faithfulness_proof") or {}
        reasoning = proof.get("reasoning", "")
        raise AssertionError(
            f"Faithfulness {score:.4f} < threshold {threshold:.4f} "
            f"(failure_mode={failure_mode}). {reasoning}".strip()
        )
    return scores


def _build_rag_quality_evaluator(
    judge: Optional[BaseJudgeBackend],
    eval_kwargs: dict[str, Any],
) -> tuple[RagEvaluator, list[str]]:
    resolved_judge, ev_kwargs = _resolve_rag_judge(judge, eval_kwargs)
    metrics = list(
        ev_kwargs["metrics"]
        or [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "contradiction_rate",
            "ungrounded_rate",
        ]
    )
    evaluator = RagEvaluator(
        judge=resolved_judge,
        metrics=metrics,
        faithfulness_mode=ev_kwargs["faithfulness_mode"],
        hallucination_penalty=ev_kwargs["hallucination_penalty"],
        extraction_mode=ev_kwargs["extraction_mode"],
    )
    return evaluator, metrics


def _check_rag_quality_scores(
    scores: dict[str, float],
    meta: dict[str, Any],
    metrics: list[str],
    min_faithfulness: float,
    min_relevancy: float,
) -> dict[str, float]:
    failures: list[str] = []
    metric_set = set(metrics)
    if not ({"faithfulness", "answer_relevancy"} & metric_set):
        failures.append("neither faithfulness nor answer_relevancy requested in metrics")
    else:
        if "faithfulness" in metric_set:
            faith = float(scores.get("faithfulness", 0.0))
            if _below(faith, min_faithfulness):
                failures.append(f"faithfulness {faith:.4f} < {min_faithfulness:.4f}")
        if "answer_relevancy" in metric_set:
            relevancy = float(scores.get("answer_relevancy", 0.0))
            if _below(relevancy, min_relevancy):
                failures.append(f"answer_relevancy {relevancy:.4f} < {min_relevancy:.4f}")

    if failures:
        diag = meta.get("rag_diagnostics") or {}
        mode = diag.get("failure_mode", "unknown")
        raise AssertionError(
            f"RAG quality assertion failed [{'; '.join(failures)}] (failure_mode={mode})."
        )
    return scores


def _build_graph_evaluator(judge: Optional[BaseJudgeBackend]) -> GraphEvaluator:
    requested = ["graph_utilization_rate", "abstained", "subgraph_connectivity"]
    return GraphEvaluator(judge=judge, metrics=requested)


def _check_graph_scores(
    scores: dict[str, float],
    min_utilization: float,
    min_connectivity: Optional[float],
) -> dict[str, float]:
    failures: list[str] = []
    util = scores.get("graph_utilization_rate")
    if util is None or _below(float(util), min_utilization):
        failures.append(
            f"graph_utilization_rate={util} < min_utilization {min_utilization:.4f}"
        )

    if min_connectivity is not None:
        conn = scores.get("subgraph_connectivity")
        if conn is None or _below(float(conn), min_connectivity):
            failures.append(
                f"subgraph_connectivity={conn} < min_connectivity {min_connectivity:.4f}"
            )

    if failures:
        raise AssertionError(
            f"Graph grounding assertion failed: {'; '.join(failures)}."
        )
    return scores


def assert_faithful(
    question: str,
    answer: str,
    context: list[str],
    threshold: float = 0.9,
    judge: Optional[BaseJudgeBackend] = None,
    metadata: Optional[dict[str, Any]] = None,
    **eval_kwargs: Any,
) -> dict[str, float]:
    """Assert that a RAG answer achieves faithfulness >= ``threshold`` against ``context``."""
    evaluator = _build_faithful_evaluator(judge, eval_kwargs)
    norm_ctx, ctx_meta = normalize_context(context)
    meta: dict[str, Any] = dict(metadata or {})
    if any(ctx_meta):
        meta.setdefault("context_metadata", ctx_meta)
    scores = evaluator.evaluate(
        example_input=question,
        output=answer,
        reference=None,
        context=norm_ctx,
        metadata=meta,
    )
    return _check_faithful_scores(scores, meta, threshold)


async def aassert_faithful(
    question: str,
    answer: str,
    context: list[str],
    threshold: float = 0.9,
    judge: Optional[BaseJudgeBackend] = None,
    metadata: Optional[dict[str, Any]] = None,
    **eval_kwargs: Any,
) -> dict[str, float]:
    """Asynchronously assert that a RAG answer achieves faithfulness >= ``threshold``."""
    evaluator = _build_faithful_evaluator(judge, eval_kwargs)
    norm_ctx, ctx_meta = normalize_context(context)
    meta: dict[str, Any] = dict(metadata or {})
    if any(ctx_meta):
        meta.setdefault("context_metadata", ctx_meta)
    scores = await evaluator.aevaluate(
        example_input=question,
        output=answer,
        reference=None,
        context=norm_ctx,
        metadata=meta,
    )
    return _check_faithful_scores(scores, meta, threshold)


def assert_rag_quality(
    question: str,
    answer: str,
    context: list[str],
    reference: Optional[str] = None,
    min_faithfulness: float = 0.9,
    min_relevancy: float = 0.7,
    judge: Optional[BaseJudgeBackend] = None,
    metadata: Optional[dict[str, Any]] = None,
    **eval_kwargs: Any,
) -> dict[str, float]:
    """Assert multi-dimensional RAG quality (``faithfulness`` and ``answer_relevancy``)."""
    evaluator, metrics = _build_rag_quality_evaluator(judge, eval_kwargs)
    norm_ctx, ctx_meta = normalize_context(context)
    meta: dict[str, Any] = dict(metadata or {})
    if any(ctx_meta):
        meta.setdefault("context_metadata", ctx_meta)
    scores = evaluator.evaluate(
        example_input=question,
        output=answer,
        reference=reference,
        context=norm_ctx,
        metadata=meta,
    )
    return _check_rag_quality_scores(scores, meta, metrics, min_faithfulness, min_relevancy)


async def aassert_rag_quality(
    question: str,
    answer: str,
    context: list[str],
    reference: Optional[str] = None,
    min_faithfulness: float = 0.9,
    min_relevancy: float = 0.7,
    judge: Optional[BaseJudgeBackend] = None,
    metadata: Optional[dict[str, Any]] = None,
    **eval_kwargs: Any,
) -> dict[str, float]:
    """Asynchronously assert multi-dimensional RAG quality (``faithfulness`` and ``answer_relevancy``)."""
    evaluator, metrics = _build_rag_quality_evaluator(judge, eval_kwargs)
    norm_ctx, ctx_meta = normalize_context(context)
    meta: dict[str, Any] = dict(metadata or {})
    if any(ctx_meta):
        meta.setdefault("context_metadata", ctx_meta)
    scores = await evaluator.aevaluate(
        example_input=question,
        output=answer,
        reference=reference,
        context=norm_ctx,
        metadata=meta,
    )
    return _check_rag_quality_scores(scores, meta, metrics, min_faithfulness, min_relevancy)


def assert_graph_grounded(
    question: str,
    answer: str,
    context: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
    min_utilization: float = 0.5,
    min_connectivity: Optional[float] = None,
    judge: Optional[BaseJudgeBackend] = None,
) -> dict[str, float]:
    """Assert GraphRAG grounding utilization and optional subgraph connectivity."""
    evaluator = _build_graph_evaluator(judge)
    scores = evaluator.evaluate(
        example_input=question,
        output=answer,
        reference=None,
        context=context,
        metadata=metadata,
    )
    return _check_graph_scores(scores, min_utilization, min_connectivity)


async def aassert_graph_grounded(
    question: str,
    answer: str,
    context: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
    min_utilization: float = 0.5,
    min_connectivity: Optional[float] = None,
    judge: Optional[BaseJudgeBackend] = None,
) -> dict[str, float]:
    """Asynchronously assert GraphRAG grounding utilization and optional subgraph connectivity."""
    evaluator = _build_graph_evaluator(judge)
    scores = await evaluator.aevaluate(
        example_input=question,
        output=answer,
        reference=None,
        context=context,
        metadata=metadata,
    )
    return _check_graph_scores(scores, min_utilization, min_connectivity)
