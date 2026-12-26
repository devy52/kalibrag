"""OpenInference-compatible JSONL span exporter for kalibrag evaluations.

Purpose:
    Formats per-example kalibrag evaluation rows into OpenInference / Arize Phoenix
    compliant evaluator span records and writes them as newline-delimited JSON.
Inputs:
    `EvalResult`, `EvaluationResult`, or a list of per-example dictionaries with
    `input`, `output`, `context`, `scores`, and `metadata`.
Outputs:
    Structured OpenInference span dictionaries and `.jsonl` trace files on disk.
Architecture fit:
    Zero-dependency observability module under `kalibrag.core`, invoked lazily by
    `Runner` when `EvalConfig.telemetry_output` is set or directly via public API.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional
import uuid

from kalibrag.core.context import normalize_context


def _make_span_id(trace_id: str, index: int, example_id: Any) -> str:
    """Create a deterministic 16-char lowercase hex span ID."""
    seed = f"{trace_id}:{index}:{example_id}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def _get_threshold_attr(threshold: Any, key: str) -> Any:
    if isinstance(threshold, dict):
        return threshold.get(key)
    return getattr(threshold, key, None)


def evaluate_thresholds_for_row(
    scores: dict[str, Any],
    thresholds: Iterable[Any],
) -> tuple[Optional[bool], list[str]]:
    """Evaluate a single row's score dictionary against per-example bounds only.

    Only ``worst_case_min`` and ``worst_case_max`` apply to individual rows.
    Aggregate bounds (``min``, ``max``, ``tail_min``, ``tail_max``, and
    ``max_failure_rate`` / ``failure_below``) belong to run-level evaluation
    (``eval.run_passed`` / ``eval.run_threshold_failures``) and return ``None``
    at row scope when no per-example bound is configured.
    """
    failures: list[str] = []
    has_per_example_bound = False
    for threshold in thresholds:
        metric = _get_threshold_attr(threshold, "metric")
        if not metric:
            continue
        wmin = _get_threshold_attr(threshold, "worst_case_min")
        wmax = _get_threshold_attr(threshold, "worst_case_max")
        if wmin is None and wmax is None:
            continue
        has_per_example_bound = True
        if metric not in scores:
            failures.append(f"{metric}: missing score")
            continue
        try:
            val = float(scores[metric])
        except (TypeError, ValueError):
            failures.append(f"{metric}: non-numeric score {scores[metric]!r}")
            continue
        if isinstance(scores[metric], bool) or not math.isfinite(val):
            failures.append(f"{metric}: non-finite score {scores[metric]!r}")
            continue

        if wmin is not None:
            bound_val = float(wmin)
            if val < bound_val:
                failures.append(f"{metric}: {val:.3f} < {bound_val} (worst_case_min)")
        if wmax is not None:
            bound_val = float(wmax)
            if val > bound_val:
                failures.append(f"{metric}: {val:.3f} > {bound_val} (worst_case_max)")

    if not has_per_example_bound:
        return None, []
    return len(failures) == 0, failures


def evaluate_row_diagnostics(
    scores: dict[str, Any],
    thresholds: Iterable[Any],
) -> list[str]:
    """Return advisory per-row diagnostics (e.g. ``failure_below``) without failing ``eval.passed``."""
    diagnostics: list[str] = []
    for threshold in thresholds:
        metric = _get_threshold_attr(threshold, "metric")
        failure_below = _get_threshold_attr(threshold, "failure_below")
        if not metric or failure_below is None or metric not in scores:
            continue
        try:
            val = float(scores[metric])
        except (TypeError, ValueError):
            continue
        if isinstance(scores[metric], bool) or not math.isfinite(val):
            continue
        bound_val = float(failure_below)
        if val < bound_val:
            diagnostics.append(f"{metric}: {val:.3f} < {bound_val} (below failure_below)")
    return diagnostics


def format_openinference_span(
    row: dict[str, Any],
    index: int = 0,
    trace_id: Optional[str] = None,
    thresholds: Optional[Iterable[Any]] = None,
    run_passed: Optional[bool] = None,
    run_threshold_failures: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Convert one kalibrag per-example evaluation row into an OpenInference span dict."""
    resolved_trace_id = trace_id or uuid.uuid4().hex
    example_id = row.get("id", index)
    span_id = _make_span_id(resolved_trace_id, index, example_id)

    scores: dict[str, Any] = dict(row.get("scores") or {})
    metadata: dict[str, Any] = dict(row.get("metadata") or {})
    error_msg = row.get("error")

    raw_context = row.get("context")
    norm_texts, norm_metas = normalize_context(raw_context if raw_context is not None else [])
    retrieval_docs: list[dict[str, Any]] = []
    for doc_text, doc_meta in zip(norm_texts or [], norm_metas):
        entry: dict[str, Any] = {"document.content": doc_text}
        if doc_meta:
            entry["document.metadata"] = doc_meta
        retrieval_docs.append(entry)

    # Resolution priority:
    # 1. Recorded row error -> False
    # 2. Explicit boolean metadata["eval_passed"]
    # 3. Configured per-example bounds (worst_case_min/worst_case_max); aggregate-only
    #    or empty thresholds omit eval.passed and report run outcome via eval.run_passed
    # 4. Standalone row without threshold context -> legacy faithfulness >= 0.5 fallback
    faith_score = scores.get("faithfulness", scores.get("rag.faithfulness"))
    passed_flag = metadata.get("eval_passed")
    threshold_failures: list[str] = []
    row_diagnostics: list[str] = []
    resolved_passed: Optional[bool]

    if error_msg:
        resolved_passed = False
    elif thresholds is not None:
        threshold_list = list(thresholds)
        if threshold_list:
            resolved_passed, threshold_failures = evaluate_thresholds_for_row(
                scores, threshold_list
            )
            row_diagnostics = evaluate_row_diagnostics(scores, threshold_list)
        elif isinstance(passed_flag, bool):
            resolved_passed = passed_flag
        else:
            resolved_passed = None
    elif isinstance(passed_flag, bool):
        resolved_passed = passed_flag
    elif faith_score is not None and not isinstance(faith_score, bool):
        try:
            fv = float(faith_score)
            resolved_passed = (fv >= 0.5) if math.isfinite(fv) else None
        except (TypeError, ValueError):
            resolved_passed = None
    else:
        resolved_passed = None

    attributes: dict[str, Any] = {
        "input.value": row.get("input", ""),
        "output.value": row.get("output", ""),
        "retrieval.documents": retrieval_docs,
        "eval.example_id": str(example_id),
        "eval.scores": scores,
    }
    if resolved_passed is not None:
        attributes["eval.passed"] = resolved_passed
    if run_passed is not None:
        attributes["eval.run_passed"] = bool(run_passed)
    if threshold_failures:
        attributes["eval.threshold_failures"] = threshold_failures
    if row_diagnostics:
        attributes["eval.row_diagnostics"] = row_diagnostics
    run_failures_list = (
        [str(item) for item in run_threshold_failures]
        if run_threshold_failures is not None
        else []
    )
    if run_failures_list:
        attributes["eval.run_threshold_failures"] = run_failures_list
    if error_msg:
        attributes["eval.error"] = str(error_msg)

    if row.get("reference") is not None:
        attributes["reference.value"] = row.get("reference")
    if "latency_ms" in scores:
        attributes["latency_ms"] = scores["latency_ms"]
    if "faithfulness_proof" in metadata:
        attributes["eval.faithfulness_proof"] = metadata["faithfulness_proof"]
    if "rag_diagnostics" in metadata:
        attributes["eval.rag_diagnostics"] = metadata["rag_diagnostics"]

    for key, value in scores.items():
        attributes[f"eval.scores.{key}"] = value

    return {
        "name": "kalibrag.evaluate_example",
        "span_kind": "EVALUATOR",
        "context": {
            "trace_id": resolved_trace_id,
            "span_id": span_id,
        },
        "status_code": "ERROR" if error_msg else "OK",
        "attributes": attributes,
    }


def export_openinference_jsonl(
    result: Any,
    output_path: str | Path,
    trace_id: Optional[str] = None,
) -> Path:
    """Export per-example evaluation results as OpenInference JSONL spans.

    Args:
        result: `EvalResult`, `EvaluationResult`, or iterable of row dicts.
        output_path: Destination `.jsonl` file path.
        trace_id: Optional shared 32-char hex trace ID across all exported rows.

    Returns:
        Resolved `Path` to the written `.jsonl` file.
    """
    rows: Iterable[dict[str, Any]]
    if hasattr(result, "per_example"):
        rows = result.per_example
    else:
        rows = result

    raw_res = getattr(result, "raw", result)
    cfg = getattr(raw_res, "config", None)
    thresholds: Optional[list[Any]] = (
        list(cfg.thresholds) if (cfg is not None and hasattr(cfg, "thresholds")) else None
    )
    failed_fn = getattr(raw_res, "failed_thresholds", None)
    run_passed: Optional[bool] = None
    run_threshold_failures: Optional[list[str]] = None
    if callable(failed_fn):
        failed_out = failed_fn()
        if isinstance(failed_out, (list, tuple, set)):
            run_threshold_failures = [str(item) for item in failed_out]
            run_passed = len(run_threshold_failures) == 0

    resolved_trace_id = trace_id or uuid.uuid4().hex
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        return obj

    with dest.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows):
            span = format_openinference_span(
                row,
                index=idx,
                trace_id=resolved_trace_id,
                thresholds=thresholds,
                run_passed=run_passed,
                run_threshold_failures=run_threshold_failures,
            )
            fh.write(json.dumps(_sanitize_json(span), default=str, allow_nan=False) + "\n")

    return dest
