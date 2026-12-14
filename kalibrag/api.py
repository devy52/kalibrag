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
import math
import os
import time
from typing import Any, Dict, List, Literal, Optional, Union

from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import EvalExample, to_eval_examples
from kalibrag.core.report import build_run_info, render_report
from kalibrag.core.run_store import RunStore
from kalibrag.core.runner import Runner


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
    metrics: Optional[List[str]] = None,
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
) -> EvalConfig:
    return EvalConfig(
        track=track,
        dataset=examples,
        adapter=adapter,
        adapter_config=adapter_config or {},
        evaluator_config=evaluator_config or {},
        metrics=metrics or [],
        judge_backend=judge_backend,
        judge_model=judge_model,
        judge_config=judge_config or {},
        cache=not no_cache,
        cache_dir=cache_dir,
        save_run=save_run,
        runs_dir=runs_dir,
        max_concurrency=concurrency,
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
    metrics: Optional[List[str]] = None,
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
    )
    runner = Runner(config)
    result = runner.run()
    saved_run_id = RunStore(config.runs_dir).save(result, run_id=run_id) if save_run else None
    return EvaluationResult(result, examples, run_id=saved_run_id)


async def aevaluate(
    data: Any,
    track: Union[str, List[str]] = "rag",
    metrics: Optional[List[str]] = None,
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
    )
    runner = Runner(config)
    result = await runner.arun()
    saved_run_id = RunStore(config.runs_dir).save(result, run_id=run_id) if save_run else None
    return EvaluationResult(result, examples, run_id=saved_run_id)


class ComparisonResult:
    """Rich cross-framework benchmark comparison results."""

    def __init__(self, metrics: Dict[str, Dict[str, Any]], records: List[Dict[str, Any]]):
        self.metrics = metrics
        self.records = records

    def to_dict(self) -> Dict[str, Any]:
        return {
            "framework_metrics": self.metrics,
            "total_records": len(self.records),
            "records": self.records,
        }

    def to_markdown(self) -> str:
        lines = [
            "| Framework | Accuracy | Precision | Recall | F1 Score | Faithful Mean | Hallu Mean | Sep Gap (Δ) | Mean Latency | Error Rate |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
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

            lines.append(
                f"| **`{fw}`** | {acc_str} | {prec_str} | {rec_str} | {f1_str} | {f_mean} | {h_mean} | {gap_str} | {lat_str} | {err_str} |"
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
    valid = [r for r in records if r.get(framework_key) and r[framework_key].get("faithfulness") is not None]
    if not valid:
        return {
            "evaluated": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "faithful_mean": None,
            "hallu_mean": None,
            "separation_gap": None,
            "mean_latency": 0.0,
            "error_rate": 1.0,
        }

    has_labels = any(r.get("ground_truth_label") is not None for r in records)
    tp = fp = tn = fn = 0
    faithful_scores = []
    hallu_scores = []
    latencies = []

    for r in valid:
        score = float(r[framework_key]["faithfulness"])
        lat = float(r[framework_key].get("latency", 0.0))
        latencies.append(lat)

        gold = r.get("ground_truth_label")
        if gold is not None:
            pred_faithful = 1 if score >= 0.5 else 0
            if gold == 1:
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
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp > 0 else 0.0 if has_labels else None)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp > 0 else 0.0 if has_labels else None)
    f1 = 2 * (prec * rec) / (prec + rec) if (prec is not None and rec is not None and (prec + rec) > 0) else None

    mean_f = sum(faithful_scores) / len(faithful_scores) if faithful_scores else None
    mean_h = sum(hallu_scores) / len(hallu_scores) if hallu_scores else None
    gap = (mean_f - mean_h) if (mean_f is not None and mean_h is not None) else None
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    err_rate = (len(records) - len(valid)) / len(records) if records else 0.0

    return {
        "evaluated": len(valid),
        "accuracy": round(acc, 4) if acc is not None else None,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "faithful_mean": round(mean_f, 4) if mean_f is not None else None,
        "hallu_mean": round(mean_h, 4) if mean_h is not None else None,
        "separation_gap": round(gap, 4) if gap is not None else None,
        "mean_latency": round(mean_lat, 3),
        "error_rate": round(err_rate, 4),
    }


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
) -> ComparisonResult:
    """Evaluates and compares the given dataset live across multiple frameworks."""
    from kalibrag.evaluators.rag import build_normalized_context

    examples = to_eval_examples(data)
    target_fws = list(frameworks or ["kalibrag", "deepeval", "ragas", "trulens"])

    resolved_api_base: Optional[str] = (
        api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or None
    )
    resolved_api_key: Optional[str] = api_key or os.environ.get("OPENAI_API_KEY") or None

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
            }
            if resolved_api_base is not None:
                judge_kwargs["api_base"] = resolved_api_base
            if resolved_api_key:
                judge_kwargs["api_key"] = resolved_api_key
            ek_judge: Any = LiteLLMJudge(**judge_kwargs)
            if not no_cache:
                ek_judge = CachingJudgeBackend(
                    ek_judge, FileCache(), model=litellm_model
                )
            harnesses["kalibrag"] = RagEvaluator(judge=ek_judge, metrics=["faithfulness"])
            harnesses["kalibrag_graph"] = GraphEvaluator(
                judge=ek_judge,
                metrics=["graph_utilization_rate", "global_diversity", "abstained"],
            )

        if "deepeval" in target_fws:
            if importlib.util.find_spec("deepeval") is None:
                print("[INFO] Optional package 'deepeval' is not installed; skipping DeepEval.")
                skipped_fws.add("deepeval")
            else:
                try:
                    from deepeval.metrics import FaithfulnessMetric  # pyright: ignore[reportMissingImports]
                    from deepeval.models import OpenAIModel  # pyright: ignore[reportMissingImports]

                    de_kwargs: Dict[str, Any] = {
                        "model": judge_model,
                        "temperature": 0.0,
                        "timeout": 180.0,
                    }
                    if resolved_api_base is not None:
                        de_kwargs["base_url"] = resolved_api_base
                    if resolved_api_key is not None:
                        de_kwargs["api_key"] = resolved_api_key
                    de_model = OpenAIModel(**de_kwargs)
                    harnesses["deepeval"] = FaithfulnessMetric(
                        threshold=0.5,
                        model=de_model,
                        include_reason=False,
                        async_mode=False,
                    )
                except Exception as e:
                    print(f"[WARN] DeepEval could not be initialized: {e}")
                    init_errors["deepeval"] = str(e)

        if "ragas" in target_fws:
            if importlib.util.find_spec("ragas") is None:
                print("[INFO] Optional package 'ragas' is not installed; skipping Ragas.")
                skipped_fws.add("ragas")
            else:
                try:
                    import instructor  # noqa: F401  # pyright: ignore[reportMissingImports]
                    from openai import AsyncOpenAI  # noqa: F401
                    from ragas.llms.base import InstructorLLM, InstructorModelArgs  # noqa: F401  # pyright: ignore[reportMissingImports]
                    from ragas.metrics.collections import Faithfulness  # noqa: F401  # pyright: ignore[reportMissingImports]

                    harnesses["ragas"] = {
                        "api_key": resolved_api_key,
                        "api_base": resolved_api_base,
                        "judge_model": judge_model,
                    }
                except Exception as e:
                    print(f"[WARN] Ragas could not be initialized: {e}")
                    init_errors["ragas"] = str(e)

        if "trulens" in target_fws:
            if importlib.util.find_spec("trulens") is None and importlib.util.find_spec("trulens_providers_openai") is None:
                print("[INFO] Optional package 'trulens' is not installed; skipping TruLens.")
                skipped_fws.add("trulens")
            else:
                try:
                    from trulens.providers.openai import OpenAI  # pyright: ignore[reportMissingImports]

                    if resolved_api_base is not None:
                        prev_openai_base_url = os.environ.get("OPENAI_BASE_URL")
                        os.environ["OPENAI_BASE_URL"] = resolved_api_base
                    tru_cls: Any = OpenAI
                    tru_kwargs: Dict[str, Any] = {"model_engine": judge_model}
                    if resolved_api_key is not None:
                        tru_kwargs["api_key"] = resolved_api_key
                    if resolved_api_base is not None:
                        tru_kwargs["base_url"] = resolved_api_base
                    harnesses["trulens"] = tru_cls(**tru_kwargs)
                except Exception as e:
                    print(f"[WARN] TruLens could not be initialized: {e}")
                    init_errors["trulens"] = str(e)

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

            if "deepeval" in harnesses:
                t0 = time.time()
                try:
                    from deepeval.test_case import LLMTestCase  # pyright: ignore[reportMissingImports]

                    tc = LLMTestCase(
                        input=q,
                        actual_output=out,
                        retrieval_context=list(shared_ctx) if shared_ctx else ["None"],
                    )
                    harnesses["deepeval"].measure(tc)
                    raw_de = harnesses["deepeval"].score
                    de_val = float(raw_de if raw_de is not None else 0.0)
                    if not math.isfinite(de_val):
                        raise ValueError(f"DeepEval returned non-finite score: {raw_de!r}")
                    rec["deepeval"] = {
                        "faithfulness": de_val,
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

            records.append(rec)

        stats: Dict[str, Dict[str, Any]] = {}
        for fw in target_fws:
            if fw in skipped_fws:
                continue
            stats[fw] = _compute_framework_stats(records, fw)

        return ComparisonResult(stats, records)
    finally:
        if prev_openai_base_url is not _SENTINEL:
            if prev_openai_base_url is None:
                os.environ.pop("OPENAI_BASE_URL", None)
            else:
                os.environ["OPENAI_BASE_URL"] = prev_openai_base_url
