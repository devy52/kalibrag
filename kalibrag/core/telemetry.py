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
from pathlib import Path
from typing import Any, Iterable, Optional
import uuid

from kalibrag.core.context import normalize_context


def _make_span_id(trace_id: str, index: int, example_id: Any) -> str:
    """Create a deterministic 16-char lowercase hex span ID."""
    seed = f"{trace_id}:{index}:{example_id}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:16]


def format_openinference_span(
    row: dict[str, Any],
    index: int = 0,
    trace_id: Optional[str] = None,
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

    # Derive pass/fail only when established by an error, explicit flag, or faithfulness;
    # omit eval.passed when indeterminate (e.g. generic/retrieval/graph tracks without eval_passed).
    faith_score = scores.get("faithfulness", scores.get("rag.faithfulness"))
    passed_flag = metadata.get("eval_passed")
    resolved_passed: Optional[bool]
    if error_msg:
        resolved_passed = False
    elif isinstance(passed_flag, bool):
        resolved_passed = passed_flag
    elif faith_score is not None:
        try:
            resolved_passed = float(faith_score) >= 0.5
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

    resolved_trace_id = trace_id or uuid.uuid4().hex
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with dest.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows):
            span = format_openinference_span(row, index=idx, trace_id=resolved_trace_id)
            fh.write(json.dumps(span, default=str) + "\n")

    return dest
