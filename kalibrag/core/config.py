"""Pydantic configuration schemas and YAML loader for KalibRAG evaluations.

Purpose:
    Defines ``ThresholdConfig`` and ``EvalConfig`` with validation and YAML path resolution.
Inputs / Outputs:
    Loads YAML config files; produces validated ``EvalConfig`` instances with resolved dataset paths.
Architecture Fit:
    Foundational config layer consumed by ``Runner``, ``api``, and ``cli``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ThresholdConfig(BaseModel):
    """A CI gate on one metric. `min`/`max` gate the mean, which is what
    every threshold did before this — kept exactly as-is for backward
    compatibility. The rest are additive: use them when a single
    catastrophic outlier hiding inside a passing average is the actual
    risk, which is common enough that mean-only gating is usually not
    sufficient on its own for anything safety- or quality-critical.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    metric: str

    # Gates the mean — unchanged from earlier versions.
    min: Optional[float] = None
    max: Optional[float] = None

    # Gates the single worst example — the strictest gate: "not even one
    # example may score below/above this," regardless of how good the
    # average looks.
    worst_case_min: Optional[float] = None
    worst_case_max: Optional[float] = None

    # Gates the worst tail of the distribution — the standard SLA-style
    # gate for latency ("95% of requests under Xms" = tail_max with
    # tail_percentile=5, i.e. the top 5% must stay under the bound), but
    # works for any metric. tail_min checks the BOTTOM tail_percentile%
    # (the worst-performing examples for a higher-is-better metric);
    # tail_max checks the TOP tail_percentile% (the worst-performing
    # examples for a lower-is-better metric like latency). This asymmetry
    # is intentional: "the tail" always means "the worst-scoring end,"
    # which is a different end of the sorted distribution depending on
    # which direction is bad for that metric.
    tail_percentile: float = Field(default=5.0, ge=0, le=100)
    tail_min: Optional[float] = None
    tail_max: Optional[float] = None

    # Gates what fraction of examples count as "failing" — an example
    # fails this metric if its score is below `failure_below`.
    # max_failure_rate requires failure_below (and vice versa).
    max_failure_rate: Optional[float] = Field(default=None, ge=0, le=1)
    failure_below: Optional[float] = None

    @model_validator(mode="after")
    def _validate(self) -> "ThresholdConfig":
        if (self.max_failure_rate is None) != (self.failure_below is None):
            raise ValueError(
                f"threshold for '{self.metric}': max_failure_rate and failure_below "
                "must be set together — failure_below defines what counts as a failing example"
            )
        gates = (
            self.min,
            self.max,
            self.worst_case_min,
            self.worst_case_max,
            self.tail_min,
            self.tail_max,
            self.max_failure_rate,
        )
        if all(g is None for g in gates):
            raise ValueError(
                f"threshold for '{self.metric}' sets no gate at all — it would never fail"
            )
        return self


class EvalConfig(BaseModel):
    """One evaluation run. `track` and `adapter` each accept either a
    built-in name ("rag", "generic", "static") or a dotted path to your own
    class ("mypackage.myeval:MyEvaluator").

    `track` also accepts a list ("[rag, ragas]") to run every evaluator in
    the list against the same dataset in one pass — scores from each are
    merged into one report, metric keys prefixed with the track name
    ("rag.faithfulness", "ragas.faithfulness") so nothing collides. This is
    how you get every possible metric for a project instead of picking one
    evaluator's view of it.
    """

    track: Union[str, list[str]]
    dataset: Union[str, list[dict[str, Any]], list[Any], Any]
    adapter: str
    adapter_config: dict[str, Any] = Field(default_factory=dict)

    # Extra kwargs passed to the evaluator's constructor beyond judge/metrics.
    # Single-track: flat kwargs, e.g. {"ragas_model": "gpt-4o-mini"}.
    # Multi-track (track is a list): keyed by track name, e.g.
    # {"ragas": {"ragas_model": "gpt-4o-mini"}} — "rag" needs none, so it's
    # simply omitted.
    evaluator_config: dict[str, Any] = Field(default_factory=dict)

    # Subset of metrics each chosen evaluator should compute. Empty = every
    # metric that evaluator supports — this is the "all metrics" default,
    # not something you have to opt into. Accepts either a flat list (applied
    # across tracks) or a per-track mapping ``{track_name: [metric, ...]}``.
    metrics: Union[list[str], dict[str, list[str]]] = Field(default_factory=list)

    judge_backend: str = "litellm"
    judge_model: str = "gpt-4o-mini"
    judge_config: dict[str, Any] = Field(default_factory=dict)

    # First-class multi-LLM ensemble configuration.
    ensemble_models: Optional[list[str]] = None
    ensemble_aggregation: str = "mean"

    # Faithfulness scoring/decision mode ("strict" | "proportional" | "penalized")
    # and penalty multiplier for "penalized" mode. Strict is a decision rule,
    # not posterior probability calibration.
    faithfulness_mode: str = "strict"
    hallucination_penalty: float = 0.5

    # Optional token-bucket rate limits for LLM judge backends.
    requests_per_minute: Optional[float] = None
    tokens_per_minute: Optional[float] = None

    # Judge calls (litellm backend only — ragas manages its own calls and
    # isn't affected) are cached by default: same backend+model+prompt ->
    # no repeat API call. Disable with cache: false or --no-cache.
    cache: bool = True
    cache_dir: str = ".kalibrag/cache"
    cache_store_prompts: bool = False

    # How many examples to process in parallel. 1 = fully sequential (the
    # original, still-default behavior) — no evaluator/adapter contract
    # changes required to raise this, since sync I/O releases the GIL while
    # waiting on a network call.
    max_concurrency: int = 1

    # Opt-in repeated trials per example for variance estimation (BF-007).
    # Values > 1 bypass the judge cache so each pass measures real dispersion.
    repeats: int = 1

    # Per-example failure handling: "record" isolates adapter/evaluator errors
    # per row so one flaky example never aborts a multi-hundred-item run;
    # "raise" fails fast on the first example error.
    on_error: Literal["record", "raise"] = "record"
    max_error_rate: Optional[float] = None

    # Historical run persistence is opt-in so sensitive datasets are not written
    # to `.kalibrag/runs` unless requested (`save_run: true`, `--save-run`, or `--run-id`).
    save_run: bool = False
    runs_dir: str = ".kalibrag/runs"

    # Single-parameter execution isolation: when true, disables both judge caching
    # and historical run persistence.
    isolated: bool = False

    reporter: str = "markdown"
    output: str = "report.md"
    telemetry_output: Optional[str] = None

    thresholds: list[ThresholdConfig] = Field(default_factory=list)

    @field_validator("repeats", "max_concurrency", mode="before")
    @classmethod
    def _reject_bool_int_fields(cls, value: Any, info: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be an integer >= 1, got {value!r}")
        return value

    @model_validator(mode="after")
    def _apply_isolation(self) -> "EvalConfig":
        if not self.track:
            raise ValueError("track must name at least one evaluator")
        if self.track == "rag" or (isinstance(self.track, list) and "rag" in self.track):
            from kalibrag.evaluators.rag import VALID_EXTRACTION_MODES

            options = self.evaluator_config if isinstance(self.track, str) else self.evaluator_config.get("rag", {})
            if not isinstance(options, dict) or options.get("extraction_mode", "single_pass") not in VALID_EXTRACTION_MODES:
                raise ValueError(f"rag extraction_mode must be one of {VALID_EXTRACTION_MODES}")
        if self.isolated:
            self.cache = False
            self.save_run = False
        if self.max_concurrency < 1:
            raise ValueError(
                f"max_concurrency must be >= 1, got {self.max_concurrency!r}"
            )
        if isinstance(self.repeats, bool) or self.repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {self.repeats!r}")
        if not math.isfinite(self.hallucination_penalty) or not (
            0.0 <= self.hallucination_penalty <= 1.0
        ):
            raise ValueError(
                "hallucination_penalty must be finite and within [0.0, 1.0], "
                f"got {self.hallucination_penalty!r}"
            )
        if self.max_error_rate is not None and not 0.0 <= self.max_error_rate <= 1.0:
            raise ValueError(
                f"max_error_rate must lie inside [0.0, 1.0], got {self.max_error_rate!r}"
            )
        if self.faithfulness_mode not in ("strict", "proportional", "penalized"):
            raise ValueError(
                "faithfulness_mode must be one of ('strict', 'proportional', 'penalized'); "
                f"got {self.faithfulness_mode!r}"
            )
        if self.ensemble_aggregation not in ("mean", "median", "majority_vote", "weighted"):
            raise ValueError(
                "ensemble_aggregation must be one of ('mean', 'median', 'majority_vote', 'weighted'); "
                f"got {self.ensemble_aggregation!r}"
            )
        if self.requests_per_minute is not None and (
            not math.isfinite(self.requests_per_minute) or self.requests_per_minute <= 0.0
        ):
            raise ValueError(
                f"requests_per_minute must be finite and > 0.0, got {self.requests_per_minute!r}"
            )
        if self.tokens_per_minute is not None and (
            not math.isfinite(self.tokens_per_minute) or self.tokens_per_minute <= 0.0
        ):
            raise ValueError(
                f"tokens_per_minute must be finite and > 0.0, got {self.tokens_per_minute!r}"
            )
        return self

    @property
    def effective_backend(self) -> str:
        return "ensemble" if self.ensemble_models else self.judge_backend

    @property
    def effective_models(self) -> list[str]:
        if self.effective_backend != "ensemble":
            return []
        models = self.judge_config.get("models") or self.ensemble_models
        if models:
            return list(models)
        return [m.strip() for m in self.judge_model.split(",") if m.strip()]

    @classmethod
    def from_yaml(cls, path: str) -> "EvalConfig":
        import yaml

        config_path = Path(path).resolve()
        # Dotted-path extensions (adapters, judges, evaluators) usually live
        # next to the config file. Console-script entry points do not add the
        # working directory to sys.path, so make the config's own directory
        # importable as well. Append rather than prepend to avoid shadowing
        # installed packages with same-named local files.
        config_dir = str(config_path.parent)
        if config_dir not in sys.path:
            sys.path.append(config_dir)
        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        dataset_val = raw.get("dataset")
        if (
            isinstance(dataset_val, str)
            and dataset_val.strip()
            and "\n" not in dataset_val
            and not dataset_val.strip().startswith("{")
        ):
            ds_path = Path(dataset_val)
            if not ds_path.is_absolute():
                candidate = config_path.parent / ds_path
                if candidate.exists():
                    raw["dataset"] = str(candidate.resolve())
        return cls(**raw)
