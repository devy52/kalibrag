"""Programmatic Python SDK for evaluating and comparing RAG pipelines.

Purpose:
    Provides ``evaluate``, ``aevaluate``, and multi-framework ``compare`` helpers.
Inputs / Outputs:
    Accepts datasets, adapters/callables, and tracks; returns ``EvaluationResult`` or ``ComparisonResult``.
Architecture Fit:
    High-level library API sitting over ``EvalConfig``, ``Dataset``, and ``Runner``.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import logging
import math
import os
import time
from typing import Any, Dict, List, Literal, Optional, Union

logger = logging.getLogger(__name__)

_SUPPORTED_COMPARE_FRAMEWORKS = (
    "kalibrag",
    "zero_shot",
    "deepeval",
    "ragas",
    "trulens",
    "ragchecker",
)
_NON_OPENAI_LITELLM_PREFIXES = (
    "anthropic/",
    "gemini/",
    "vertex_ai/",
    "bedrock/",
    "cohere/",
    "ollama/",
    "huggingface/",
    "mistral/",
    "groq/",
    "together_ai/",
    "fireworks_ai/",
    "nvidia_nim/",
)


def _is_non_openai_litellm_model(model: str) -> bool:
    low = model.strip().lower()
    return any(low.startswith(prefix) for prefix in _NON_OPENAI_LITELLM_PREFIXES)

from kalibrag.core.calibration import compute_brier_score, compute_ece
from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import EvalExample, to_eval_examples
from kalibrag.core.report import build_run_info, render_report
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import Runner
from kalibrag.core.stats import (
    classify_baseline_error,
    cohens_kappa,
    mcnemar_test,
    pearson_r,
    roc_auc_score,
    spearman_rho,
    wilson_ci,
)


class EvaluationResult:
    """Rich evaluation outcome returned by kalibrag.evaluate() and kalibrag.aevaluate()."""

    def __init__(self, raw_result: Any, examples: List[EvalExample], run_id: Optional[str] = None):
        self.raw = raw_result
        self.examples = examples
        self.run_id: Optional[str] = run_id
        self.scores: Dict[str, float] = raw_result.aggregate()
        self.per_example: List[Dict[str, Any]] = raw_result.per_example
        self.error_count: int = int(getattr(raw_result, "error_count", 0))
        self.error_rate: float = float(getattr(raw_result, "error_rate", 0.0))
        self.cache_stats = raw_result.cache_stats
        self.judge_usage: Optional[Dict[str, Any]] = getattr(raw_result, "judge_usage", None)
        self.judge_latency: Optional[Dict[str, Any]] = getattr(raw_result, "judge_latency", None)
        self.repeat_summary: Optional[Dict[str, Any]] = getattr(raw_result, "repeat_summary", None)
        self.ensemble_agreement: Optional[Dict[str, Any]] = getattr(
            raw_result, "ensemble_agreement", None
        )
        self.threshold_failures: List[str] = list(raw_result.failed_thresholds())

    @property
    def passed(self) -> bool:
        """Return True when the error gate and all configured thresholds pass."""
        return len(self.threshold_failures) == 0

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "passed": self.passed,
            "threshold_failures": list(self.threshold_failures),
            "aggregate_scores": self.scores,
            "total_examples": len(self.per_example),
            "error_count": self.error_count,
            "error_rate": self.error_rate,
            "per_example": self.per_example,
        }
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        if self.judge_usage is not None:
            payload["judge_usage"] = self.judge_usage
        if self.judge_latency is not None:
            payload["judge_latency"] = self.judge_latency
        if self.repeat_summary is not None:
            payload["repeat_summary"] = self.repeat_summary
        if self.ensemble_agreement is not None:
            payload["ensemble_agreement"] = self.ensemble_agreement
        return payload

    def save_report(self, output_path: str, reporter: str = "markdown") -> str:
        """Render and save this evaluation result to ``output_path`` using ``reporter``."""
        run_info = build_run_info(self.raw.config, self.raw)
        return render_report(self.per_example, output_path, reporter=reporter, run_info=run_info)

    def to_dataframe(self):
        try:
            import pandas as pd  # pyright: ignore[reportMissingImports]

            rows = []
            for item in self.per_example:
                scores = item.get("scores", {})
                row = {
                    "id": item.get("id"),
                    "input": item.get("input"),
                    "output": item.get("output"),
                    "error": item.get("error"),
                    "latency_ms": item.get("latency_ms", scores.get("latency_ms")),
                }
                for m, score in scores.items():
                    row[m] = score
                rows.append(row)
            return pd.DataFrame(rows)
        except ImportError:
            raise ImportError("pandas is required to convert to a DataFrame. Run: pip install pandas")

    def summary(self) -> str:
        lines = [
            "=" * 60,
            " KALIBRAG EVALUATION SUMMARY",
            f" Total Examples: {len(self.per_example)}",
        ]
        if self.error_count > 0:
            lines.append(f" Errors        : {self.error_count} ({self.error_rate:.1%})")
        lines.append("=" * 60)
        for m, score in self.scores.items():
            lines.append(f"  • {m:<28}: {score:.4f}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<EvaluationResult examples={len(self.per_example)} errors={self.error_count} scores={self.scores}>"


def _build_eval_config(
    examples: List[EvalExample],
    track: Union[str, List[str]] = "rag",
    metrics: Optional[Union[List[str], Dict[str, List[str]]]] = None,
    adapter: str = "static",
    adapter_config: Optional[Dict[str, Any]] = None,
    judge_backend: str = "litellm",
    judge_model: str = "gpt-4o-mini",
    judge_config: Optional[Dict[str, Any]] = None,
    no_cache: bool = True,
    concurrency: int = 1,
    faithfulness_mode: str = "strict",
    hallucination_penalty: float = 0.5,
    requests_per_minute: Optional[float] = None,
    tokens_per_minute: Optional[float] = None,
    ensemble_models: Optional[List[str]] = None,
    ensemble_aggregation: str = "mean",
    telemetry_output: Optional[str] = None,
    on_error: Literal["record", "raise"] = "record",
    max_error_rate: Optional[float] = None,
    evaluator_config: Optional[Dict[str, Any]] = None,
    cache_dir: str = ".kalibrag/cache",
    save_run: bool = False,
    runs_dir: str = ".kalibrag/runs",
    thresholds: Optional[List[Any]] = None,
    repeats: int = 1,
) -> EvalConfig:
    return EvalConfig(
        track=track,
        dataset=examples,
        adapter=adapter,
        adapter_config=adapter_config or {},
        evaluator_config=evaluator_config or {},
        metrics=metrics if metrics is not None else [],
        judge_backend=judge_backend,
        judge_model=judge_model,
        judge_config=judge_config or {},
        cache=not no_cache,
        cache_dir=cache_dir,
        save_run=save_run,
        runs_dir=runs_dir,
        max_concurrency=concurrency,
        repeats=repeats,
        faithfulness_mode=faithfulness_mode,
        hallucination_penalty=hallucination_penalty,
        requests_per_minute=requests_per_minute,
        tokens_per_minute=tokens_per_minute,
        ensemble_models=ensemble_models,
        ensemble_aggregation=ensemble_aggregation,
        telemetry_output=telemetry_output,
        on_error=on_error,
        max_error_rate=max_error_rate,
        thresholds=thresholds or [],
    )


def evaluate(
    data: Any,
    track: Union[str, List[str]] = "rag",
    metrics: Optional[Union[List[str], Dict[str, List[str]]]] = None,
    adapter: str = "static",
    adapter_config: Optional[Dict[str, Any]] = None,
    judge_backend: str = "litellm",
    judge_model: str = "gpt-4o-mini",
    judge_config: Optional[Dict[str, Any]] = None,
    no_cache: bool = True,
    concurrency: int = 1,
    faithfulness_mode: str = "strict",
    hallucination_penalty: float = 0.5,
    requests_per_minute: Optional[float] = None,
    tokens_per_minute: Optional[float] = None,
    ensemble_models: Optional[List[str]] = None,
    ensemble_aggregation: str = "mean",
    telemetry_output: Optional[str] = None,
    on_error: Literal["record", "raise"] = "record",
    max_error_rate: Optional[float] = None,
    evaluator_config: Optional[Dict[str, Any]] = None,
    cache_dir: str = ".kalibrag/cache",
    save_run: bool = False,
    run_id: Optional[str] = None,
    runs_dir: str = ".kalibrag/runs",
    thresholds: Optional[List[Any]] = None,
    repeats: int = 1,
) -> EvaluationResult:
    """Evaluates a dataset synchronously across one or more tracks with zero friction."""
    examples = to_eval_examples(data)
    config = _build_eval_config(
        examples=examples,
        track=track,
        metrics=metrics,
        adapter=adapter,
        adapter_config=adapter_config,
        judge_backend=judge_backend,
        judge_model=judge_model,
        judge_config=judge_config,
        no_cache=no_cache,
        concurrency=concurrency,
        faithfulness_mode=faithfulness_mode,
        hallucination_penalty=hallucination_penalty,
        requests_per_minute=requests_per_minute,
        tokens_per_minute=tokens_per_minute,
        ensemble_models=ensemble_models,
        ensemble_aggregation=ensemble_aggregation,
        telemetry_output=telemetry_output,
        on_error=on_error,
        max_error_rate=max_error_rate,
        evaluator_config=evaluator_config,
        cache_dir=cache_dir,
        save_run=save_run,
        runs_dir=runs_dir,
        thresholds=thresholds,
        repeats=repeats,
    )
    runner = Runner(config)
    result = runner.run()
    effective_save_run = save_run or (run_id is not None)
    saved_run_id = RunStore(config.runs_dir).save(result, run_id=run_id) if effective_save_run else None
    return EvaluationResult(result, examples, run_id=saved_run_id)


async def aevaluate(
    data: Any,
    track: Union[str, List[str]] = "rag",
    metrics: Optional[Union[List[str], Dict[str, List[str]]]] = None,
    adapter: str = "static",
    adapter_config: Optional[Dict[str, Any]] = None,
    judge_backend: str = "litellm",
    judge_model: str = "gpt-4o-mini",
    judge_config: Optional[Dict[str, Any]] = None,
    no_cache: bool = True,
    concurrency: int = 1,
    faithfulness_mode: str = "strict",
    hallucination_penalty: float = 0.5,
    requests_per_minute: Optional[float] = None,
    tokens_per_minute: Optional[float] = None,
    ensemble_models: Optional[List[str]] = None,
    ensemble_aggregation: str = "mean",
    telemetry_output: Optional[str] = None,
    on_error: Literal["record", "raise"] = "record",
    max_error_rate: Optional[float] = None,
    evaluator_config: Optional[Dict[str, Any]] = None,
    cache_dir: str = ".kalibrag/cache",
    save_run: bool = False,
    run_id: Optional[str] = None,
    runs_dir: str = ".kalibrag/runs",
    thresholds: Optional[List[Any]] = None,
    repeats: int = 1,
) -> EvaluationResult:
    """Evaluates a dataset asynchronously via `Runner.arun()` with bounded concurrency and rate limiting."""
    examples = to_eval_examples(data)
    config = _build_eval_config(
        examples=examples,
        track=track,
        metrics=metrics,
        adapter=adapter,
        adapter_config=adapter_config,
        judge_backend=judge_backend,
        judge_model=judge_model,
        judge_config=judge_config,
        no_cache=no_cache,
        concurrency=concurrency,
        faithfulness_mode=faithfulness_mode,
        hallucination_penalty=hallucination_penalty,
        requests_per_minute=requests_per_minute,
        tokens_per_minute=tokens_per_minute,
        ensemble_models=ensemble_models,
        ensemble_aggregation=ensemble_aggregation,
        telemetry_output=telemetry_output,
        on_error=on_error,
        max_error_rate=max_error_rate,
        evaluator_config=evaluator_config,
        cache_dir=cache_dir,
        save_run=save_run,
        runs_dir=runs_dir,
        thresholds=thresholds,
        repeats=repeats,
    )
    runner = Runner(config)
    result = await runner.arun()
    effective_save_run = save_run or (run_id is not None)
    saved_run_id = RunStore(config.runs_dir).save(result, run_id=run_id) if effective_save_run else None
    return EvaluationResult(result, examples, run_id=saved_run_id)


class ComparisonResult:
    """Rich cross-framework benchmark comparison results."""

    def __init__(
        self,
        metrics: Dict[str, Dict[str, Any]],
        records: List[Dict[str, Any]],
        pairwise: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.skipped_frameworks: Dict[str, str] = {}
        self.metrics = metrics
        self.records = records
        self.pairwise: Dict[str, Dict[str, Any]] = pairwise or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "framework_metrics": self.metrics,
            "skipped_frameworks": self.skipped_frameworks,
            "pairwise": self.pairwise,
            "total_records": len(self.records),
            "records": self.records,
        }

    def to_markdown(self) -> str:
        lines = [
            "| Framework | Accuracy | Precision | Recall | F1 Score | Faithful Mean | Hallu Mean | Sep Gap (Δ) | Mean Latency | Error Rate | ITT Acc | ROC-AUC | ECE | Coverage |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for fw, m in self.metrics.items():
            acc_str = f"{m['accuracy'] * 100:.1f}%" if m.get("accuracy") is not None else "N/A"
            prec_str = f"{m['precision'] * 100:.1f}%" if m.get("precision") is not None else "N/A"
            rec_str = f"{m['recall'] * 100:.1f}%" if m.get("recall") is not None else "N/A"
            f1_str = f"{m['f1'] * 100:.1f}%" if m.get("f1") is not None else "N/A"
            f_mean = f"{m['faithful_mean']:.3f}" if m.get("faithful_mean") is not None else "N/A"
            h_mean = f"{m['hallu_mean']:.3f}" if m.get("hallu_mean") is not None else "N/A"
            gap_str = f"{m['separation_gap']:+.3f}" if m.get("separation_gap") is not None else "N/A"
            lat_str = f"{m['mean_latency']:.2f}s" if m.get("mean_latency") is not None else "N/A"
            err_str = f"{m['error_rate'] * 100:.1f}%"
            itt_str = f"{m['itt_accuracy'] * 100:.1f}%" if m.get("itt_accuracy") is not None else "N/A"
            auc_str = f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "N/A"
            ece_str = f"{m['ece']:.3f}" if m.get("ece") is not None else "N/A"
            cov_str = f"{m['coverage'] * 100:.1f}%" if m.get("coverage") is not None else "N/A"

            lines.append(
                f"| **`{fw}`** | {acc_str} | {prec_str} | {rec_str} | {f1_str} | {f_mean} | {h_mean} | {gap_str} | {lat_str} | {err_str} | {itt_str} | {auc_str} | {ece_str} | {cov_str} |"
            )

        for name, reason in self.skipped_frameworks.items():
            lines.extend(["", f"Skipped {name} ({reason})"])
        if self.pairwise:
            lines.extend(
                [
                    "",
                    "### Pairwise Comparison (Matched Completions)",
                    "",
                    "| Pair | Common | Pearson r | Spearman ρ | Agreement | Cohen's κ | Matched Acc Δ | McNemar p |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for pair_name, p in self.pairwise.items():
                pr_str = f"{p['pearson_r']:.3f}" if p.get("pearson_r") is not None else "N/A"
                sr_str = f"{p['spearman_rho']:.3f}" if p.get("spearman_rho") is not None else "N/A"
                ag_str = f"{p['agreement'] * 100:.1f}%" if p.get("agreement") is not None else "N/A"
                kp_str = f"{p['cohens_kappa']:.3f}" if p.get("cohens_kappa") is not None else "N/A"
                delta_str = f"{p['accuracy_delta'] * 100:+.1f}%" if p.get("accuracy_delta") is not None else "N/A"
                mc_str = f"{p['mcnemar_p_value']:.4f}" if p.get("mcnemar_p_value") is not None else "N/A"
                lines.append(
                    f"| `{pair_name}` | {p.get('common_evaluated', 0)} | {pr_str} | {sr_str} | {ag_str} | {kp_str} | {delta_str} | {mc_str} |"
                )

        return "\n".join(lines)

    def to_dataframe(self):
        try:
            import pandas as pd  # pyright: ignore[reportMissingImports]

            rows = []
            for fw, m in self.metrics.items():
                row = {"framework": fw, **m}
                rows.append(row)
            return pd.DataFrame(rows)
        except ImportError:
            raise ImportError("pandas is required. Run: pip install pandas")

    def __repr__(self) -> str:
        return f"<ComparisonResult frameworks={list(self.metrics.keys())} records={len(self.records)}>"


def _compute_framework_stats(records: List[Dict[str, Any]], framework_key: str) -> Dict[str, Any]:
    total_records = len(records)
    total_labeled = sum(1 for r in records if r.get("ground_truth_label") is not None)
    has_labels = total_labeled > 0

    valid: List[Dict[str, Any]] = []
    failure_counts: Dict[str, int] = {}
    for r in records:
        entry = r.get(framework_key)
        if isinstance(entry, dict) and entry.get("faithfulness") is not None:
            valid.append(r)
        else:
            err_msg = entry.get("error") if isinstance(entry, dict) else None
            bucket = classify_baseline_error(err_msg)
            failure_counts[bucket] = failure_counts.get(bucket, 0) + 1

    if not valid:
        return {
            "total": total_records,
            "evaluated": 0,
            "coverage": 0.0,
            "accuracy": None,
            "itt_accuracy": 0.0 if has_labels else None,
            "accuracy_ci_95": None,
            "roc_auc": None,
            "ece": None,
            "brier_score": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "faithful_mean": None,
            "hallu_mean": None,
            "separation_gap": None,
            "mean_latency": 0.0,
            "error_rate": 1.0 if total_records > 0 else 0.0,
            "failure_counts": failure_counts,
        }

    tp = fp = tn = fn = 0
    faithful_scores: List[float] = []
    hallu_scores: List[float] = []
    latencies: List[float] = []
    labeled_y: List[int] = []
    labeled_scores: List[float] = []

    for r in valid:
        score = float(r[framework_key]["faithfulness"])
        lat = float(r[framework_key].get("latency", 0.0))
        latencies.append(lat)

        gold = r.get("ground_truth_label")
        if gold is not None:
            gold_int = int(gold)
            labeled_y.append(gold_int)
            labeled_scores.append(min(max(score, 0.0), 1.0))
            pred_faithful = 1 if score >= 0.5 else 0
            if gold_int == 1:
                faithful_scores.append(score)
                if pred_faithful == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                hallu_scores.append(score)
                if pred_faithful == 0:
                    tn += 1
                else:
                    fp += 1

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else None
    itt_acc = (tp + tn) / total_labeled if total_labeled > 0 else None
    ci_95 = list(wilson_ci(tp + tn, total)) if total > 0 else None
    if ci_95 is not None:
        ci_95 = [round(ci_95[0], 4), round(ci_95[1], 4)]
    auc_val = roc_auc_score(labeled_y, labeled_scores) if labeled_y else None
    ece_val = compute_ece(labeled_y, labeled_scores) if labeled_y else None
    brier_val = compute_brier_score(labeled_y, labeled_scores) if labeled_y else None

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp > 0 else 0.0 if has_labels else None)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp > 0 else 0.0 if has_labels else None)
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else None

    mean_f = sum(faithful_scores) / len(faithful_scores) if faithful_scores else None
    mean_h = sum(hallu_scores) / len(hallu_scores) if hallu_scores else None
    gap = (mean_f - mean_h) if (mean_f is not None and mean_h is not None) else None
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    err_rate = (total_records - len(valid)) / total_records if total_records else 0.0
    coverage = len(valid) / total_records if total_records else 0.0

    return {
        "total": total_records,
        "evaluated": len(valid),
        "coverage": round(coverage, 4),
        "accuracy": round(acc, 4) if acc is not None else None,
        "itt_accuracy": round(itt_acc, 4) if itt_acc is not None else None,
        "accuracy_ci_95": ci_95,
        "roc_auc": round(auc_val, 4) if auc_val is not None else None,
        "ece": round(ece_val, 4) if ece_val is not None else None,
        "brier_score": round(brier_val, 4) if brier_val is not None else None,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "faithful_mean": round(mean_f, 4) if mean_f is not None else None,
        "hallu_mean": round(mean_h, 4) if mean_h is not None else None,
        "separation_gap": round(gap, 4) if gap is not None else None,
        "mean_latency": round(mean_lat, 3),
        "error_rate": round(err_rate, 4),
        "failure_counts": failure_counts,
    }


def _compute_pairwise_comparisons(
    records: List[Dict[str, Any]],
    framework_keys: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute matched-completion head-to-head metrics against the primary framework."""
    if len(framework_keys) < 2:
        return {}
    ref = "kalibrag" if "kalibrag" in framework_keys else framework_keys[0]
    pairwise: Dict[str, Dict[str, Any]] = {}

    for other in framework_keys:
        if other == ref:
            continue
        matched = [
            r
            for r in records
            if isinstance(r.get(ref), dict)
            and r[ref].get("faithfulness") is not None
            and isinstance(r.get(other), dict)
            and r[other].get("faithfulness") is not None
        ]
        pair_key = f"{ref}_vs_{other}"
        if not matched:
            pairwise[pair_key] = {
                "ref": ref,
                "other": other,
                "common_evaluated": 0,
                "pearson_r": None,
                "spearman_rho": None,
                "agreement": None,
                "cohens_kappa": None,
                "ref_accuracy": None,
                "other_accuracy": None,
                "accuracy_delta": None,
                "mcnemar_p_value": None,
                "ref_roc_auc": None,
                "other_roc_auc": None,
            }
            continue

        scores_ref = [float(r[ref]["faithfulness"]) for r in matched]
        scores_other = [float(r[other]["faithfulness"]) for r in matched]
        pred_ref = [1 if s >= 0.5 else 0 for s in scores_ref]
        pred_other = [1 if s >= 0.5 else 0 for s in scores_other]
        kappa_info = cohens_kappa(pred_ref, pred_other)

        labeled = [r for r in matched if r.get("ground_truth_label") is not None]
        ref_acc: Optional[float] = None
        other_acc: Optional[float] = None
        acc_delta: Optional[float] = None
        mcnemar_p: Optional[float] = None
        ref_auc: Optional[float] = None
        other_auc: Optional[float] = None
        if labeled:
            y_true = [int(r["ground_truth_label"]) for r in labeled]
            lscores_ref = [float(r[ref]["faithfulness"]) for r in labeled]
            lscores_other = [float(r[other]["faithfulness"]) for r in labeled]
            corr_ref = [(1 if s >= 0.5 else 0) == y for s, y in zip(lscores_ref, y_true)]
            corr_other = [(1 if s >= 0.5 else 0) == y for s, y in zip(lscores_other, y_true)]
            ref_acc = round(sum(corr_ref) / len(corr_ref), 4)
            other_acc = round(sum(corr_other) / len(corr_other), 4)
            acc_delta = round(ref_acc - other_acc, 4)
            mcnemar_p = mcnemar_test(corr_ref, corr_other)["p_value"]
            raw_ref_auc = roc_auc_score(y_true, lscores_ref)
            raw_other_auc = roc_auc_score(y_true, lscores_other)
            ref_auc = round(raw_ref_auc, 4) if raw_ref_auc is not None else None
            other_auc = round(raw_other_auc, 4) if raw_other_auc is not None else None

        pairwise[pair_key] = {
            "ref": ref,
            "other": other,
            "common_evaluated": len(matched),
            "pearson_r": pearson_r(scores_ref, scores_other),
            "spearman_rho": spearman_rho(scores_ref, scores_other),
            "agreement": kappa_info["agreement"],
            "cohens_kappa": kappa_info["kappa"],
            "ref_accuracy": ref_acc,
            "other_accuracy": other_acc,
            "accuracy_delta": acc_delta,
            "mcnemar_p_value": mcnemar_p,
            "ref_roc_auc": ref_auc,
            "other_roc_auc": other_auc,
        }

    return pairwise


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


async def _score_ragas_faithfulness_once(
    *,
    api_key: Optional[str],
    api_base: Optional[str],
    judge_model: str,
    user_input: str,
    response: str,
    retrieved_contexts: List[str],
) -> float:
    import instructor  # pyright: ignore[reportMissingImports]
    from openai import AsyncOpenAI
    from ragas.llms.base import InstructorLLM, InstructorModelArgs  # pyright: ignore[reportMissingImports]
    from ragas.metrics.collections import Faithfulness  # pyright: ignore[reportMissingImports]

    client_kwargs: Dict[str, Any] = {}
    if api_key:
        client_kwargs["api_key"] = api_key
    if api_base:
        client_kwargs["base_url"] = api_base
    rg_client = AsyncOpenAI(**client_kwargs)
    try:
        rg_patched = instructor.from_openai(rg_client, mode=instructor.Mode.MD_JSON)
        rg_llm = InstructorLLM(
            client=rg_patched,
            model=judge_model,
            provider="openai",
            model_args=InstructorModelArgs(max_tokens=4000),
        )
        metric = Faithfulness(llm=rg_llm)
        raw = await metric.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=retrieved_contexts or ["None"],
        )
        val = getattr(raw, "value", raw)
        if val is None:
            raise ValueError("Ragas Faithfulness returned None")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Ragas Faithfulness returned non-finite value: {val!r}")
        return fval
    finally:
        await rg_client.close()


def compare(
    data: Any,
    frameworks: Optional[List[str]] = None,
    judge_model: str = "gpt-4o-mini",
    api_base: Optional[str] = None,
    api_key: Optional[str] = None,
    no_cache: bool = True,
    reasoning_effort: Optional[str] = None,
    faithfulness_mode: str = "strict",
    max_tokens: Optional[int] = None,
) -> ComparisonResult:
    """Evaluates and compares the given dataset live across multiple frameworks."""
    from kalibrag.evaluators.rag import build_normalized_context
    from kalibrag.judges.litellm_judge import VALID_FAITHFULNESS_MODES

    if faithfulness_mode not in VALID_FAITHFULNESS_MODES:
        raise ValueError(
            f"faithfulness_mode must be one of {VALID_FAITHFULNESS_MODES}; got {faithfulness_mode!r}"
        )

    target_fws = list(frameworks or ["kalibrag", "zero_shot", "deepeval", "ragas", "trulens"])
    unknown_fws = [fw for fw in target_fws if fw not in _SUPPORTED_COMPARE_FRAMEWORKS]
    if unknown_fws:
        raise ValueError(
            f"Unknown comparison framework(s): {unknown_fws}. "
            f"Supported frameworks: {list(_SUPPORTED_COMPARE_FRAMEWORKS)}"
        )

    examples = to_eval_examples(data)
    if not examples:
        raise ValueError("Comparison dataset contained no examples")

    resolved_api_base: Optional[str] = (
        api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or None
    )
    resolved_api_key: Optional[str] = api_key or os.environ.get("OPENAI_API_KEY") or None
    non_openai_without_base = resolved_api_base is None and _is_non_openai_litellm_model(judge_model)

    harnesses: Dict[str, Any] = {}
    skipped_fws: set[str] = set()
    init_errors: Dict[str, str] = {}
    _SENTINEL = object()
    prev_openai_base_url: Any = _SENTINEL

    try:
        if "kalibrag" in target_fws:
            from kalibrag.core.cache import CachingJudgeBackend, FileCache
            from kalibrag.evaluators.graph import GraphEvaluator
            from kalibrag.evaluators.rag import RagEvaluator
            from kalibrag.judges.litellm_judge import LiteLLMJudge

            if resolved_api_base is not None:
                litellm_model = (
                    judge_model
                    if judge_model.startswith("openai/")
                    else f"openai/{judge_model}"
                )
            else:
                litellm_model = judge_model
            judge_kwargs: Dict[str, Any] = {
                "model": litellm_model,
                "temperature": 0.0,
                "faithfulness_mode": faithfulness_mode,
            }
            if resolved_api_base is not None:
                judge_kwargs["api_base"] = resolved_api_base
            if resolved_api_key:
                judge_kwargs["api_key"] = resolved_api_key
            if max_tokens is not None:
                judge_kwargs["max_tokens"] = max_tokens
            ek_judge: Any = LiteLLMJudge(**judge_kwargs)
            if not no_cache:
                ek_judge = CachingJudgeBackend(
                    ek_judge, FileCache(), model=litellm_model
                )
            harnesses["kalibrag"] = RagEvaluator(
                judge=ek_judge,
                metrics=["faithfulness"],
                faithfulness_mode=faithfulness_mode,
            )
            harnesses["kalibrag_graph"] = GraphEvaluator(
                judge=ek_judge,
                metrics=["graph_utilization_rate", "global_diversity", "abstained"],
            )

        if "zero_shot" in target_fws:
            from kalibrag.evaluators.baseline_harnesses import ZeroShotFaithfulnessAdapter

            zs_model = (
                judge_model
                if (resolved_api_base is None or not judge_model.startswith("openai/"))
                else judge_model.removeprefix("openai/")
            )
            harnesses["zero_shot"] = ZeroShotFaithfulnessAdapter(
                raw_model=zs_model,
                api_key=resolved_api_key,
                api_base=resolved_api_base,
            )

        if "deepeval" in target_fws:
            if importlib.util.find_spec("deepeval") is None:
                logger.info("Optional package 'deepeval' is not installed; skipping DeepEval.")
                skipped_fws.add("deepeval")
            elif non_openai_without_base:
                msg = (
                    f"DeepEval requires an OpenAI-compatible model or explicit `api_base`; "
                    f"got non-OpenAI LiteLLM model {judge_model!r} without `api_base`."
                )
                logger.warning(msg)
                init_errors["deepeval"] = msg
            else:
                try:
                    from kalibrag.evaluators.baseline_harnesses import (
                        DEEPEVAL_EXTENDED_MAX_TOKENS,
                        ThinkingSafeDeepEvalLLM,
                    )

                    harnesses["deepeval"] = ThinkingSafeDeepEvalLLM(
                        model=judge_model,
                        api_key=resolved_api_key,
                        api_base=resolved_api_base,
                        max_tokens=DEEPEVAL_EXTENDED_MAX_TOKENS,
                        allow_truncated_array_salvage=True,
                        reasoning_effort=reasoning_effort,
                    )
                except Exception as e:
                    logger.warning("DeepEval could not be initialized: %s", e)
                    init_errors["deepeval"] = str(e)

        if "ragas" in target_fws:
            if importlib.util.find_spec("ragas") is None:
                logger.info("Optional package 'ragas' is not installed; skipping Ragas.")
                skipped_fws.add("ragas")
            elif non_openai_without_base:
                msg = (
                    f"Ragas in compare() requires an OpenAI-compatible model or explicit `api_base`; "
                    f"got non-OpenAI LiteLLM model {judge_model!r} without `api_base`."
                )
                logger.warning(msg)
                init_errors["ragas"] = msg
            else:
                try:
                    import instructor  # noqa: F401  # pyright: ignore[reportMissingImports]
                    from openai import AsyncOpenAI  # noqa: F401
                    from ragas.llms.base import InstructorLLM, InstructorModelArgs  # noqa: F401  # pyright: ignore[reportMissingImports]
                    from ragas.metrics.collections import Faithfulness  # noqa: F401  # pyright: ignore[reportMissingImports]

                    harnesses["ragas"] = {
                        "api_key": resolved_api_key,
                        "api_base": resolved_api_base,
                        "judge_model": judge_model.removeprefix("openai/"),
                    }
                except Exception as e:
                    logger.warning("Ragas could not be initialized: %s", e)
                    init_errors["ragas"] = str(e)

        if "trulens" in target_fws:
            if importlib.util.find_spec("trulens") is None and importlib.util.find_spec("trulens_providers_openai") is None:
                logger.info("Optional package 'trulens' is not installed; skipping TruLens.")
                skipped_fws.add("trulens")
            elif non_openai_without_base:
                msg = (
                    f"TruLens in compare() requires an OpenAI-compatible model or explicit `api_base`; "
                    f"got non-OpenAI LiteLLM model {judge_model!r} without `api_base`."
                )
                logger.warning(msg)
                init_errors["trulens"] = msg
            else:
                try:
                    from trulens.providers.openai import OpenAI  # pyright: ignore[reportMissingImports]

                    if resolved_api_base is not None:
                        prev_openai_base_url = os.environ.get("OPENAI_BASE_URL")
                        os.environ["OPENAI_BASE_URL"] = resolved_api_base
                    tru_cls: Any = OpenAI
                    tru_kwargs: Dict[str, Any] = {"model_engine": judge_model.removeprefix("openai/")}
                    if resolved_api_key is not None:
                        tru_kwargs["api_key"] = resolved_api_key
                    if resolved_api_base is not None:
                        tru_kwargs["base_url"] = resolved_api_base
                    harnesses["trulens"] = tru_cls(**tru_kwargs)
                except Exception as e:
                    logger.warning("TruLens could not be initialized: %s", e)
                    init_errors["trulens"] = str(e)

        if "ragchecker" in target_fws:
            if importlib.util.find_spec("ragchecker") is None:
                logger.info("Optional package 'ragchecker' is not installed; skipping RAGChecker.")
                skipped_fws.add("ragchecker")
            else:
                try:
                    from kalibrag.evaluators.baseline_harnesses import OfficialRAGCheckerAdapter

                    harnesses["ragchecker"] = OfficialRAGCheckerAdapter(
                        raw_model=judge_model,
                        api_key=resolved_api_key,
                        api_base=resolved_api_base,
                    )
                except Exception as e:
                    logger.warning("RAGChecker could not be initialized: %s", e)
                    init_errors["ragchecker"] = str(e)

        if not harnesses and skipped_fws and not init_errors:
            raise ValueError(f"No requested framework installed: {', '.join(sorted(skipped_fws))}")
        records: List[Dict[str, Any]] = []

        for ex in examples:
            if "precomputed_output" not in ex.metadata:
                raise ValueError(
                    f"Example {ex.id!r} is missing a precomputed output "
                    "('output' / 'answer' / 'metadata.precomputed_output'); "
                    "compare() requires model outputs for each example."
                )

            q = ex.input
            ctx = ex.context or []
            out = str(ex.metadata["precomputed_output"])
            ref = ex.reference or ""
            lbl = ex.metadata.get("ground_truth_label")
            meta_copy = dict(ex.metadata) if isinstance(ex.metadata, dict) else {}
            shared_ctx = build_normalized_context(ctx, meta_copy, graph_evidence="none")

            rec: Dict[str, Any] = {
                "id": ex.id,
                "input": q,
                "context": shared_ctx,
                "output": out,
                "reference": ref,
                "ground_truth_label": lbl,
            }

            for init_fw, err_msg in init_errors.items():
                rec[init_fw] = {"faithfulness": None, "latency": 0.0, "error": err_msg}

            if "kalibrag" in harnesses:
                t0 = time.time()
                try:
                    rag_meta = dict(meta_copy)
                    rag_meta.setdefault("include_graph_facts_in_prompt", False)
                    scores = harnesses["kalibrag"].evaluate(
                        example_input=q,
                        output=out,
                        reference=ref,
                        context=shared_ctx,
                        metadata=rag_meta,
                    )
                    ek_entry: Dict[str, Any] = {
                        "faithfulness": scores.get("faithfulness", 0.0),
                        "proof": rag_meta.get(
                            "faithfulness_proof", harnesses["kalibrag"].last_proof
                        ),
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                    if "kalibrag_graph" in harnesses and (
                        any(c.lstrip().startswith("[graph]") or "(:" in c for c in ctx)
                        or "graph_facts_retrieved" in meta_copy
                    ):
                        g_scores = harnesses["kalibrag_graph"].evaluate(
                            example_input=q,
                            output=out,
                            reference=ref,
                            context=ctx,
                            metadata=meta_copy,
                        )
                        ek_entry["graph_scores"] = g_scores
                    rec["kalibrag"] = ek_entry
                except Exception as e:
                    rec["kalibrag"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            if "zero_shot" in harnesses:
                t0 = time.time()
                try:
                    zs_res = harnesses["zero_shot"].evaluate_item(
                        question=q,
                        output=out,
                        retrieval_context=shared_ctx,
                    )
                    rec["zero_shot"] = {
                        "faithfulness": zs_res["faithfulness"],
                        "verdict": zs_res.get("verdict"),
                        "adapter_version": zs_res.get("adapter_version"),
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                except Exception as e:
                    rec["zero_shot"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            if "deepeval" in harnesses:
                t0 = time.time()
                try:
                    from kalibrag.evaluators.baseline_harnesses import evaluate_deepeval_thinking_safe

                    de_res = evaluate_deepeval_thinking_safe(
                        model=harnesses["deepeval"],
                        question=q,
                        output=out,
                        retrieval_context=shared_ctx or ["None"],
                    )
                    rec["deepeval"] = {
                        "faithfulness": de_res["faithfulness"],
                        "adapter_version": de_res.get("adapter_version"),
                        "salvaged_truncated_json_calls": de_res.get("salvaged_truncated_json_calls", 0),
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                except Exception as e:
                    rec["deepeval"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            if "ragas" in harnesses:
                t0 = time.time()
                try:
                    rg_cfg = harnesses["ragas"]
                    score = _run_coro_sync(
                        _score_ragas_faithfulness_once(
                            api_key=rg_cfg["api_key"],
                            api_base=rg_cfg["api_base"],
                            judge_model=rg_cfg["judge_model"],
                            user_input=q,
                            response=out,
                            retrieved_contexts=list(shared_ctx) if shared_ctx else ["None"],
                        )
                    )
                    rec["ragas"] = {
                        "faithfulness": score,
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                except Exception as e:
                    rec["ragas"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            if "trulens" in harnesses:
                t0 = time.time()
                try:
                    join_ctx = "\n\n".join(shared_ctx) if shared_ctx else "None"
                    score, reasons = harnesses["trulens"].groundedness_measure_with_cot_reasons(
                        source=join_ctx, statement=out
                    )
                    if score is None:
                        raise ValueError("TruLens returned None")
                    tru_val = float(score)
                    if not math.isfinite(tru_val):
                        raise ValueError(f"TruLens returned non-finite score: {score!r}")
                    rec["trulens"] = {
                        "faithfulness": tru_val,
                        "reasons": reasons,
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                except Exception as e:
                    rec["trulens"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            if "ragchecker" in harnesses:
                t0 = time.time()
                try:
                    rc_res = harnesses["ragchecker"].evaluate_item(
                        item_id=str(ex.id),
                        question=q,
                        output=out,
                        retrieval_context=shared_ctx or ["None"],
                        reference=ref,
                    )
                    rec["ragchecker"] = {
                        "faithfulness": rc_res["faithfulness"],
                        "claim_count": rc_res.get("claim_count"),
                        "adapter_version": rc_res.get("adapter_version"),
                        "latency": round(time.time() - t0, 3),
                        "error": None,
                    }
                except Exception as e:
                    rec["ragchecker"] = {"faithfulness": None, "latency": round(time.time() - t0, 3), "error": str(e)}

            records.append(rec)

        stats: Dict[str, Dict[str, Any]] = {}
        active_fws: List[str] = []
        for fw in target_fws:
            if fw in skipped_fws:
                continue
            active_fws.append(fw)
            stats[fw] = _compute_framework_stats(records, fw)

        pairwise = _compute_pairwise_comparisons(records, active_fws)
        comparison = ComparisonResult(stats, records, pairwise=pairwise)
        comparison.skipped_frameworks = {fw: "optional package missing" for fw in sorted(skipped_fws)}
        return comparison
    finally:
        if prev_openai_base_url is not _SENTINEL:
            if prev_openai_base_url is None:
                os.environ.pop("OPENAI_BASE_URL", None)
            else:
                os.environ["OPENAI_BASE_URL"] = prev_openai_base_url
