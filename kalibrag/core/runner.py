"""Synchronous and asynchronous evaluation execution engine for KalibRAG.

Purpose:
    Coordinates dataset loading, adapter invocation, multi-track evaluation, caching, telemetry, and reporting.
Inputs / Outputs:
    Consumes an ``EvalConfig`` (and optional overrides); returns ``EvalResult`` and writes reports/runs.
Architecture Fit:
    Core orchestrator driving ``kalibrag.api`` and ``kalibrag.cli``.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, Union

from kalibrag.contracts.adapter import AdapterResponse
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.cache import CachingJudgeBackend, FileCache
from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import EvalExample, load_dataset
from kalibrag.core.judge_usage import (
    capture_judge_usage,
    combine_judge_latency,
    combine_judge_usage,
    estimate_fallback_token_cost as _estimate_fallback_token_cost,
)
from kalibrag.core.registry import registry


def _aggregate_repeat_rows(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge repeated trials for one example into mean scores + per-metric variance stats."""
    valid = [t for t in trials if not t.get("error")]
    if not valid:
        merged = dict(trials[-1])
        meta = dict(merged.get("metadata") or {})
        meta["repeat_errors"] = len(trials)
        merged["metadata"] = meta
        return merged

    base = dict(valid[0])
    base_meta = dict(base.get("metadata") or {})
    metric_names = sorted({m for t in valid for m in (t.get("scores") or {})})
    agg_scores: dict[str, float] = {}
    repeat_stats: dict[str, dict[str, Any]] = {}
    for metric in metric_names:
        raw_vals = [
            t["scores"][metric]
            for t in valid
            if metric in (t.get("scores") or {}) and not isinstance(t["scores"][metric], bool)
        ]
        if not raw_vals:
            continue
        non_finite = [float(v) for v in raw_vals if not math.isfinite(float(v))]
        if non_finite:
            agg_scores[metric] = non_finite[0]
            continue
        vals = [float(v) for v in raw_vals]
        mean_val = sum(vals) / len(vals)
        std_val = (
            math.sqrt(sum((v - mean_val) ** 2 for v in vals) / (len(vals) - 1))
            if len(vals) > 1
            else 0.0
        )
        agg_scores[metric] = mean_val
        repeat_stats[metric] = {
            "repeats": len(vals),
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "min": min(vals),
            "max": max(vals),
            "values": vals,
        }

    base["scores"] = agg_scores
    if repeat_stats:
        base_meta["repeat_stats"] = repeat_stats
    if len(valid) < len(trials):
        base_meta["repeat_errors"] = len(trials) - len(valid)

    combined_usage = combine_judge_usage(
        [
            t.get("metadata", {}).get("judge_usage", {})
            for t in trials
            if isinstance(t.get("metadata"), dict)
        ]
    )
    if combined_usage is not None:
        base_meta["judge_usage"] = combined_usage
    combined_lat = combine_judge_latency(
        [
            t.get("metadata", {}).get("judge_latency")
            for t in trials
            if isinstance(t.get("metadata"), dict)
        ]
    )
    if combined_lat is not None:
        base_meta["judge_latency"] = combined_lat

    base["metadata"] = base_meta
    return base


def _summarize_repeats(
    repeats: int, per_example: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """Summarize per-metric repeat dispersion across all rows when ``repeats > 1``."""
    if repeats <= 1:
        return None
    by_metric: dict[str, list[float]] = {}
    for row in per_example:
        meta = row.get("metadata")
        if not isinstance(meta, dict):
            continue
        rstats = meta.get("repeat_stats")
        if not isinstance(rstats, dict):
            continue
        for metric, info in rstats.items():
            if not isinstance(info, dict):
                continue
            raw_std = info.get("std")
            if isinstance(raw_std, bool) or not isinstance(raw_std, (int, float)):
                continue
            std_val = float(raw_std)
            if math.isfinite(std_val) and std_val >= 0.0:
                by_metric.setdefault(str(metric), []).append(std_val)
    if not by_metric:
        return None
    return {
        "repeats": repeats,
        "metrics": {
            metric: {
                "mean_std": round(sum(stds) / len(stds), 6),
                "max_std": round(max(stds), 6),
                "examples": len(stds),
            }
            for metric, stds in sorted(by_metric.items())
        },
    }


class EvalResult:
    def __init__(
        self,
        config: EvalConfig,
        per_example: list[dict[str, Any]],
        cache_stats: Optional[dict[str, int]] = None,
        ensemble_agreement: Optional[dict[str, Any]] = None,
        judge_usage: Optional[dict[str, Any]] = None,
        judge_latency: Optional[dict[str, Any]] = None,
        repeat_summary: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config
        self.per_example = per_example
        self.cache_stats = cache_stats
        self.ensemble_agreement = ensemble_agreement
        self.judge_usage = judge_usage if judge_usage is not None else combine_judge_usage(
            [
                row.get("metadata", {}).get("judge_usage", {})
                for row in per_example
                if isinstance(row.get("metadata"), dict)
            ]
        )
        self.judge_latency = judge_latency if judge_latency is not None else combine_judge_latency(
            [
                row.get("metadata", {}).get("judge_latency")
                for row in per_example
                if isinstance(row.get("metadata"), dict)
            ]
        )
        self.repeat_summary = (
            repeat_summary
            if repeat_summary is not None
            else _summarize_repeats(config.repeats, per_example)
        )

    @property
    def errors(self) -> list[dict[str, Any]]:
        """Return all per-example rows that recorded an adapter or evaluator error."""
        return [row for row in self.per_example if row.get("error")]

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def error_rate(self) -> float:
        return (self.error_count / len(self.per_example)) if self.per_example else 0.0

    def aggregate(self) -> dict[str, float]:
        """Mean of each metric across all examples that reported it."""
        totals: dict[str, list[float]] = {}
        for row in self.per_example:
            for metric, score in row["scores"].items():
                totals.setdefault(metric, []).append(score)
        return {m: sum(v) / len(v) for m, v in totals.items()}

    def error_gate_failure(self) -> Optional[str]:
        """Return the example-error gate failure, using a zero default budget.

        ``max_error_rate`` is an explicit opt-in tolerance. Without it, one
        recorded example error is enough to fail CI instead of disappearing
        from aggregates that only average successfully scored rows.
        """
        allowed_rate = self.config.max_error_rate if self.config.max_error_rate is not None else 0.0
        if self.error_rate <= allowed_rate:
            return None
        origin = "configured max_error_rate" if self.config.max_error_rate is not None else "default max_error_rate"
        return (
            f"error_rate: {self.error_rate:.1%} > {allowed_rate:.1%} "
            f"({self.error_count}/{len(self.per_example)} failed; {origin})"
        )

    def failed_thresholds(self) -> list[str]:
        from kalibrag.core.thresholds import threshold_failures

        error = self.error_gate_failure()
        failures = [error] if error else []
        for rule in self.config.thresholds:
            values = [r["scores"][rule.metric] for r in self.per_example if rule.metric in r["scores"]]
            failures.extend(threshold_failures(rule, values, len(self.per_example)))
        return failures

    def evaluate_row_thresholds(self, row: dict[str, Any]) -> tuple[Optional[bool], list[str]]:
        """Evaluate a single per-example row against configured thresholds."""
        if row.get("error"):
            return False, [f"error: {row['error']}"]
        if not self.config.thresholds:
            return None, []
        from kalibrag.core.telemetry import evaluate_thresholds_for_row

        return evaluate_thresholds_for_row(
            dict(row.get("scores") or {}), self.config.thresholds
        )


def _resolve_track_prefixes(
    evaluator_classes: list[tuple[str, type[Any]]],
) -> list[str]:
    """Resolve concise multi-track score prefixes, falling back on raw track names on collision."""
    candidates: list[str] = []
    for track_name, cls in evaluator_classes:
        alias = getattr(cls, "TRACK_NAME", None)
        if isinstance(alias, str) and alias.strip():
            candidates.append(alias.strip())
        else:
            candidates.append(track_name)
    counts = Counter(candidates)
    return [
        track_name if counts[candidate] > 1 else candidate
        for (track_name, _), candidate in zip(evaluator_classes, candidates)
    ]


def validate_metrics_for_tracks(
    metrics: Union[list[str], dict[str, list[str]]],
    evaluator_classes: list[tuple[str, type[Any]]],
) -> None:
    """Validate requested metric names against built-in evaluator schemas."""
    if not metrics:
        return
    if isinstance(metrics, dict):
        prefixes = _resolve_track_prefixes(evaluator_classes)
        by_key: dict[str, tuple[str, type[Any]]] = {}
        for (track_name, cls), prefix in zip(evaluator_classes, prefixes):
            by_key[track_name] = (track_name, cls)
            by_key.setdefault(prefix, (track_name, cls))
        for key, track_metrics in metrics.items():
            if key not in by_key:
                raise ValueError(
                    f"Unknown track {key!r} in metrics mapping; "
                    f"configured tracks: {[t for t, _ in evaluator_classes]}"
                )
            if not track_metrics:
                continue
            track_name, cls = by_key[key]
            if not hasattr(cls, "ALL_METRICS"):
                continue
            supported: set[str] = set(getattr(cls, "ALL_METRICS", ()))
            supported.update(getattr(cls, "METRIC_ALIASES", ()))
            unknown = [m for m in track_metrics if m not in supported]
            if unknown:
                raise ValueError(
                    f"Unknown metric(s) {unknown} for track '{track_name}'. "
                    f"Supported metrics: {sorted(supported)}"
                )
        return

    if any(not hasattr(cls, "ALL_METRICS") for _, cls in evaluator_classes):
        return
    supported = set()
    for _, cls in evaluator_classes:
        supported.update(getattr(cls, "ALL_METRICS", ()))
        supported.update(getattr(cls, "METRIC_ALIASES", ()))
    unknown = [m for m in metrics if m not in supported]
    if unknown:
        raise ValueError(
            f"Unknown metric(s) {unknown} for track(s) {[t for t, _ in evaluator_classes]}. "
            f"Supported metrics: {sorted(supported)}"
        )


class Runner:
    """Track-agnostic core engine. Knows nothing about RAG, codegen, or any
    specific track — it just wires together whatever adapter, evaluator(s),
    and judge backend the config points at, built-in or user-supplied.

    `track` can be a single evaluator or a list — a list runs every
    evaluator in it against the same dataset and merges their scores into
    one report, so you get every metric every configured evaluator can
    produce, not just one evaluator's view.

    `max_concurrency` > 1 processes examples in parallel via a thread pool
    in `run()` or via an `asyncio.Semaphore` in `arun()`.
    Result order always matches dataset order regardless of concurrency.
    """

    def __init__(self, config: EvalConfig) -> None:
        self.config = config

    def _prepare_components(self) -> tuple[ list[EvalExample], Any, Any, bool, list[tuple[str, Any]] ]:
        examples = load_dataset(self.config.dataset)

        adapter_cls = registry.resolve_adapter(self.config.adapter)
        adapter = adapter_cls(**self.config.adapter_config)

        judge_backend_name = self.config.effective_backend
        judge_backend_cls = registry.resolve_judge_backend(judge_backend_name)
        judge_kwargs = dict(self.config.judge_config)
        if judge_backend_name in ("litellm", "ensemble"):
            if self.config.faithfulness_mode != "strict":
                judge_kwargs.setdefault("faithfulness_mode", self.config.faithfulness_mode)
            if self.config.hallucination_penalty != 0.5:
                judge_kwargs.setdefault("hallucination_penalty", self.config.hallucination_penalty)
            if self.config.requests_per_minute is not None:
                judge_kwargs.setdefault("requests_per_minute", self.config.requests_per_minute)
            if self.config.tokens_per_minute is not None:
                judge_kwargs.setdefault("tokens_per_minute", self.config.tokens_per_minute)
        if judge_backend_name == "ensemble":
            if self.config.ensemble_models:
                judge_kwargs.setdefault("models", list(self.config.ensemble_models))
            judge_kwargs.setdefault("aggregation", self.config.ensemble_aggregation)

        judge = judge_backend_cls(model=self.config.judge_model, **judge_kwargs)
        if self.config.cache and self.config.repeats == 1:
            cache_store = FileCache(
                self.config.cache_dir,
                store_prompts=self.config.cache_store_prompts,
            )
            judge = CachingJudgeBackend(
                judge,
                cache_store,
                model=self.config.judge_model,
                store_prompts=self.config.cache_store_prompts,
            )

        multi = isinstance(self.config.track, list)
        track_names: list[str] = (
            list(self.config.track) if isinstance(self.config.track, list) else [str(self.config.track)]
        )

        RESERVED_EVALUATOR_KWARGS = {"judge", "metrics"}

        resolved_classes: list[tuple[str, type[Any]]] = [
            (track_name, registry.resolve_evaluator(track_name))
            for track_name in track_names
        ]
        validate_metrics_for_tracks(self.config.metrics, resolved_classes)
        track_prefixes = _resolve_track_prefixes(resolved_classes)

        evaluators: list[tuple[str, Any]] = []
        for (track_name, evaluator_cls), prefix in zip(resolved_classes, track_prefixes):
            if multi:
                if track_name in self.config.evaluator_config:
                    extra_kwargs = dict(self.config.evaluator_config.get(track_name, {}))
                else:
                    extra_kwargs = dict(self.config.evaluator_config.get(prefix, {}))
            else:
                extra_kwargs = dict(self.config.evaluator_config)
            collision = RESERVED_EVALUATOR_KWARGS & extra_kwargs.keys()
            if collision:
                raise ValueError(
                    f"evaluator_config for '{track_name}' sets {sorted(collision)}, "
                    "which are already configured via the top-level 'metrics' and "
                    "'judge_backend'/'judge_model' fields — remove them from evaluator_config."
                )
            if track_name == "rag":
                if self.config.faithfulness_mode != "strict":
                    extra_kwargs.setdefault("faithfulness_mode", self.config.faithfulness_mode)
                if self.config.hallucination_penalty != 0.5:
                    extra_kwargs.setdefault("hallucination_penalty", self.config.hallucination_penalty)
            if isinstance(self.config.metrics, dict):
                track_metrics = self.config.metrics.get(track_name)
                if track_metrics is None and prefix != track_name:
                    track_metrics = self.config.metrics.get(prefix)
                resolved_metrics = track_metrics or None
            else:
                resolved_metrics = self.config.metrics or None
            evaluator = evaluator_cls(
                judge=judge, metrics=resolved_metrics, **extra_kwargs
            )
            evaluators.append((prefix, evaluator))

        return examples, adapter, judge, multi, evaluators

    @staticmethod
    def _unpack_adapter_response(
        example: EvalExample, raw_response: Any, adapter_wall_latency_ms: float
    ) -> tuple[str, Optional[list[str]], float, dict[str, Any], Optional[float]]:
        if isinstance(raw_response, AdapterResponse):
            response = raw_response
            output = response.output
            eval_context = response.context if response.context is not None else example.context
            latency_ms = (
                response.latency_ms
                if response.latency_ms is not None
                else adapter_wall_latency_ms
            )
            response_metadata = response.metadata or {}
        elif isinstance(raw_response, str):
            response = AdapterResponse(output=raw_response)
            output = response.output
            eval_context = example.context
            latency_ms = adapter_wall_latency_ms
            response_metadata = {}
        else:
            raise TypeError(
                "BaseAdapter.run() must return a str or AdapterResponse, "
                f"got {type(raw_response).__name__}"
            )

        combined_metadata = dict(example.metadata)
        if response.context is not None:
            # Positional IDs describe the original passages, not the adapter's new ranking.
            combined_metadata.pop("context_metadata", None)
        combined_metadata.update(response_metadata)

        cost: Optional[float] = None
        if "cost" in combined_metadata:
            raw_cost = combined_metadata["cost"]
            if not isinstance(raw_cost, bool) and raw_cost is not None:
                try:
                    c_val = float(raw_cost)
                    if math.isfinite(c_val) and c_val >= 0.0:
                        cost = c_val
                except (ValueError, TypeError):
                    cost = None
        elif (
            ("prompt_tokens" in combined_metadata or "completion_tokens" in combined_metadata)
            and "model" in combined_metadata
        ):
            def _safe_tok(val: Any) -> int:
                if val is None or isinstance(val, bool):
                    return 0
                try:
                    f = float(val)
                except (TypeError, ValueError):
                    return 0
                if not math.isfinite(f) or f < 0.0:
                    return 0
                return int(f)

            p_tok = _safe_tok(combined_metadata.get("prompt_tokens"))
            c_tok = _safe_tok(combined_metadata.get("completion_tokens"))
            model_name = str(combined_metadata["model"])
            if p_tok > 0 or c_tok > 0:
                try:
                    import litellm

                    litellm.suppress_debug_info = True
                    p_cost, c_cost = litellm.cost_per_token(
                        model=model_name,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                    )
                    cost = float(p_cost + c_cost)
                except (ImportError, ModuleNotFoundError):
                    cost = _estimate_fallback_token_cost(model_name, p_tok, c_tok)
                except Exception:
                    cost = _estimate_fallback_token_cost(model_name, p_tok, c_tok)
            else:
                cost = None

        return output, eval_context, latency_ms, combined_metadata, cost

    def _build_eval_result(self, judge: BaseJudgeBackend, rows: list[dict[str, Any]]) -> EvalResult:
        """Assemble EvalResult with cache statistics and optional ensemble agreement summary."""
        cache_stats = None
        raw_judge: Any = judge
        if isinstance(judge, CachingJudgeBackend):
            cache_stats = {"hits": judge.hits, "misses": judge.misses}
            raw_judge = judge.inner

        ensemble_agreement = None
        summary_fn = getattr(raw_judge, "agreement_summary", None)
        if callable(summary_fn):
            agreement_val = summary_fn()
            if isinstance(agreement_val, dict):
                ensemble_agreement = agreement_val

        eval_result = EvalResult(
            self.config,
            rows,
            cache_stats=cache_stats,
            ensemble_agreement=ensemble_agreement,
        )
        if self.config.telemetry_output:
            from kalibrag.core.telemetry import export_openinference_jsonl

            export_openinference_jsonl(eval_result, self.config.telemetry_output)
        return eval_result

    @staticmethod
    def _error_row(example: EvalExample, exc: Exception) -> dict[str, Any]:
        return {
            "id": example.id,
            "input": example.input,
            "output": "",
            "reference": example.reference,
            "context": example.context,
            "scores": {},
            "metadata": dict(example.metadata),
            "error": f"{type(exc).__name__}: {exc}",
        }

    def run(self) -> EvalResult:
        examples, adapter, judge, multi, evaluators = self._prepare_components()

        def run_single_trial(example: EvalExample) -> dict[str, Any]:
            with capture_judge_usage() as usage_collector:
                try:
                    started = time.monotonic()
                    raw_response = adapter.run(example.input, example.metadata)
                    adapter_wall_latency_ms = (time.monotonic() - started) * 1000
                    output, eval_context, latency_ms, combined_metadata, cost = self._unpack_adapter_response(
                        example, raw_response, adapter_wall_latency_ms
                    )

                    combined_scores: dict[str, float] = {
                        "latency_ms": latency_ms,
                    }
                    if cost is not None:
                        combined_scores["cost"] = cost
                    for track_name, evaluator in evaluators:
                        raw_scores = evaluator.evaluate(
                            example_input=example.input,
                            output=output,
                            reference=example.reference,
                            context=eval_context,
                            metadata=combined_metadata,
                        )
                        if multi:
                            combined_scores.update({f"{track_name}.{k}": v for k, v in raw_scores.items()})
                        else:
                            combined_scores.update(raw_scores)

                    row = {
                        "id": example.id,
                        "input": example.input,
                        "output": output,
                        "reference": example.reference,
                        "context": eval_context,
                        "scores": combined_scores,
                        "metadata": combined_metadata,
                    }
                except Exception as exc:
                    if self.config.on_error == "raise":
                        raise
                    row = self._error_row(example, exc)

            judge_usage = usage_collector.summary()
            if judge_usage["calls"]:
                row["metadata"]["judge_usage"] = judge_usage
            judge_latency = usage_collector.latency_summary()
            if judge_latency is not None:
                row["metadata"]["judge_latency"] = judge_latency
            return row

        def process_one(example: EvalExample) -> dict[str, Any]:
            if self.config.repeats == 1:
                return run_single_trial(example)
            trials = [run_single_trial(example) for _ in range(self.config.repeats)]
            return _aggregate_repeat_rows(trials)

        if self.config.max_concurrency > 1:
            with ThreadPoolExecutor(max_workers=self.config.max_concurrency) as executor:
                rows = list(executor.map(process_one, examples))
        else:
            rows = [process_one(example) for example in examples]

        return self._build_eval_result(judge, rows)

    async def arun(self) -> EvalResult:
        """Native asyncio execution engine with bounded concurrency via `asyncio.Semaphore`."""
        import asyncio

        examples, adapter, judge, multi, evaluators = self._prepare_components()
        semaphore = asyncio.Semaphore(max(1, self.config.max_concurrency))

        async def run_single_trial_async(example: EvalExample) -> dict[str, Any]:
            with capture_judge_usage() as usage_collector:
                try:
                    started = time.monotonic()
                    if hasattr(adapter, "arun") and callable(getattr(adapter, "arun")):
                        raw_response = await adapter.arun(example.input, example.metadata)
                    else:
                        raw_response = await asyncio.to_thread(adapter.run, example.input, example.metadata)
                    adapter_wall_latency_ms = (time.monotonic() - started) * 1000
                    output, eval_context, latency_ms, combined_metadata, cost = self._unpack_adapter_response(
                        example, raw_response, adapter_wall_latency_ms
                    )

                    combined_scores: dict[str, float] = {
                        "latency_ms": latency_ms,
                    }
                    if cost is not None:
                        combined_scores["cost"] = cost
                    for track_name, evaluator in evaluators:
                        if hasattr(evaluator, "aevaluate") and callable(getattr(evaluator, "aevaluate")):
                            raw_scores = await evaluator.aevaluate(
                                example_input=example.input,
                                output=output,
                                reference=example.reference,
                                context=eval_context,
                                metadata=combined_metadata,
                            )
                        else:
                            raw_scores = await asyncio.to_thread(
                                evaluator.evaluate,
                                example.input,
                                output,
                                example.reference,
                                eval_context,
                                combined_metadata,
                            )
                        if multi:
                            combined_scores.update({f"{track_name}.{k}": v for k, v in raw_scores.items()})
                        else:
                            combined_scores.update(raw_scores)

                    row = {
                        "id": example.id,
                        "input": example.input,
                        "output": output,
                        "reference": example.reference,
                        "context": eval_context,
                        "scores": combined_scores,
                        "metadata": combined_metadata,
                    }
                except Exception as exc:
                    if self.config.on_error == "raise":
                        raise
                    row = self._error_row(example, exc)

            judge_usage = usage_collector.summary()
            if judge_usage["calls"]:
                row["metadata"]["judge_usage"] = judge_usage
            judge_latency = usage_collector.latency_summary()
            if judge_latency is not None:
                row["metadata"]["judge_latency"] = judge_latency
            return row

        async def process_one_async(example: EvalExample) -> dict[str, Any]:
            async with semaphore:
                if self.config.repeats == 1:
                    return await run_single_trial_async(example)
                trials = [
                    await run_single_trial_async(example)
                    for _ in range(self.config.repeats)
                ]
                return _aggregate_repeat_rows(trials)

        tasks = [asyncio.create_task(process_one_async(ex)) for ex in examples]
        try:
            rows = list(await asyncio.gather(*tasks))
        except BaseException:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        return self._build_eval_result(judge, rows)

