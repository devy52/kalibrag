# DESIGN.md — Module Contracts & Design Patterns

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Contracts & Extension Points

- **Custom Evaluators / Adapters / Judges**: Callers pass dotted paths (`"pkg.mod:MyClass"`) in YAML or register classes in `kalibrag.registry`.
- **Lazy Optional Registration (`Registry`)**: `RagasEvaluator` is registered as `"kalibrag.evaluators.ragas_backed:RagasEvaluator"` only when `ragas` and `openai` are importable, avoiding heavy import overhead when unused.

---

## 2. Key Design Decisions (`v0.3.2` – `v0.3.5`)

### 2.1 Safe Provider Routing in `kalibrag.compare()` (`kalibrag/api.py`)
- Default `judge_model` is `"gpt-4o-mini"` and `api_base` defaults to `None` (reading `OPENAI_API_BASE` or `OPENAI_BASE_URL` only if set).
- When `api_base` is `None`, `LiteLLMJudge` receives `model=judge_model` directly without prepending `"openai/"` or injecting an empty `api_key=""`, so native LiteLLM providers (`gpt-4o-mini`, `anthropic/...`, etc.) work out of the box.
- When an explicit OpenAI-compatible `api_base` is supplied, `"openai/"` is prepended if absent and `api_base` is forwarded cleanly.

### 2.2 SDK Parity (`evaluate`, `aevaluate`, `EvaluationResult`)
- `build_run_info(config, result)` lives in `kalibrag/core/report.py` (re-aliased as `_build_run_info` in `cli.py` for compatibility) so both `EvaluationResult.save_report()` and `kalibrag run` produce identical rich Markdown/HTML/JSON metadata without `api.py` importing `cli.py`.
- `evaluate()` and `aevaluate()` accept `thresholds`, `evaluator_config`, `cache_dir`, `save_run`, `run_id`, and `runs_dir`.
- `EvaluationResult` exposes `.passed`, `.threshold_failures`, `.run_id`, and `.save_report(output_path, reporter="markdown")`.

### 2.3 CLI Ergonomics (`kalibrag/cli.py`, `kalibrag/core/run_store.py`)
- `kalibrag --version` prints `kalibrag <__version__>`.
- `kalibrag validate --config <path>` validates YAML syntax, `EvalConfig` Pydantic rules, dataset loading, and registry resolution (`adapter`, `track`, `judge_backend`, `reporter`) offline with zero judge or adapter calls.
- `kalibrag runs show <run_id> [--json]` and `kalibrag runs delete <run_id>` manage `.kalibrag/runs/` snapshots alongside `runs list` and `diff`.

### 2.4 Async `pytest` Helpers (`kalibrag/pytest_plugin.py`)
- Shared private score validators (`_check_faithful_scores`, `_check_rag_quality_scores`, `_check_graph_grounded_scores`) serve both sync `assert_*` and `async def aassert_*` helpers, avoiding duplicated threshold logic.

### 2.5 Shadow-Comparison Statistics, Baseline Harnesses, & Edge-Case Hardening (`v0.3.3`)
- **`kalibrag.core.stats`**: Zero-dependency `roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, `paired_bootstrap_test`, and `classify_baseline_error` power both programmatic comparison and `ComparisonResult`.
- **`kalibrag/evaluators/baseline_harnesses.py`**: `ThinkingSafeDeepEvalLLM` (v1 strict 8,192 / v2 extended 16,384 + truncated array salvage + `reasoning_effort` compatibility retry), built-in `ZeroShotFaithfulnessAdapter` (OpenAI-compatible or native LiteLLM), and optional `OfficialRAGCheckerAdapter`.
- **Matched-Completion & ITT Reporting (`kalibrag/api.py`)**: `_compute_framework_stats()` reports `coverage`, `itt_accuracy` (all labeled rows), complete-case `accuracy`, `accuracy_ci_95`, `roc_auc`, `ece`, `brier_score`, and structured `failure_counts`; `_compute_pairwise_comparisons()` reports head-to-head matched-completion `pearson_r`, `spearman_rho`, binary `agreement`, `cohens_kappa`, `accuracy_delta`, and `mcnemar_p_value`.
- **Edge-Case & Security Hardening**:
  - `HttpAdapter` enforces `http://` or `https://` URL schemes (`__init__` and `run`) to block local `file://` or custom-scheme reads.
  - `GraphEvaluator.REFUSAL_MARKERS` includes `"i don't know"`, `"i do not know"`, `"cannot answer"`, and `"unable to answer"`, and `RagEvaluator` scores explicit abstentions on empty contexts (`"(no context retrieved)"`) as `answer_relevancy = 1.0`.

### 2.6 Pre-Release Hardening & Thinking-Model Token Budgeting (`v0.3.4`)
- **Offline & Fail-Closed Validation (`run_store.py`, `config.py`, `runner.py`, `rag.py`)**: `RunStore` restricts run IDs via `_SAFE_RUN_ID_RE` + path containment; `EvalConfig` validates modes and positive rate limits; `validate_metrics_for_tracks()` fails offline before judge calls; `RagEvaluator` fails closed (`0.0` faithfulness / `1.0` hallucination rate) on empty answers without burning judge tokens.
- **Deterministic Thinking-Safe Judge Budgeting (`kalibrag/judges/litellm_judge.py`, `kalibrag/api.py`)**: `LiteLLMJudge` defaults to `temperature=0.0` and `DEFAULT_MAX_TOKENS=8192`, escalates once to `16384` on `finish_reason="length"` empty reasoning outputs (unless `max_tokens` was explicitly set), and steps down to `4096` on legacy ceiling errors without mutating `cache_fingerprint` or bypassing `_extract_content()` fail-closed parsing. `kalibrag.compare()` validates framework names upfront, forwards `faithfulness_mode` and optional `max_tokens`, guards non-OpenAI baselines when no OpenAI-compatible endpoint is active, and logs via `logger`.

### 2.7 Pre-Beta Developer Preview Hardening (`v0.3.5`)
- **Shared Context Normalization (`kalibrag/core/context.py`)**: `normalize_context()` extracts text from structured dicts (`page_content`, `text`, `content`, `passage`, `chunk`, `paragraph_text`, nested `node`) and duck-typed framework objects (LangChain `Document`, LlamaIndex `NodeWithScore` / `.get_content()`, Haystack `Document`) across `HttpAdapter`, `PythonCallableAdapter`, `EvalExample`, and `format_openinference_span()`, storing per-document metadata separately under `metadata["context_metadata"]` (only when non-empty).
- **Fail-Safe OpenInference Telemetry (`kalibrag/core/telemetry.py`)**: `format_openinference_span()` omits `eval.passed` when pass/fail cannot be established (`generic`, `retrieval`, `graph` rows without `eval_passed`), and emits `status_code="ERROR"`, `eval.error`, and `eval.passed=False` when `row["error"]` is present.
- **Opt-In `RunStore` & Manual PyPI Publishing (`config.py`, `cli.py`, `publish.yml`)**: `EvalConfig.save_run` defaults to `False` (matching `kalibrag.evaluate()`) with CLI `--save-run` / `--run-id` opt-in and conflict checks; `.github/workflows/publish.yml` is restricted to `workflow_dispatch` only.

### 2.8 Threshold-Driven Telemetry & Operational Verification (`v0.3.5` Post-Staging Hardening)
- **Threshold Propagation (`kalibrag/core/runner.py`, `kalibrag/core/telemetry.py`)**: `EvalResult.evaluate_row_thresholds()` and `evaluate_thresholds_for_row()` evaluate all configured `ThresholdConfig` bounds per row; `export_openinference_jsonl()` propagates `thresholds` and `run_passed` into `format_openinference_span()`, emitting `eval.passed`, `eval.run_passed`, and `eval.threshold_failures` (omitting `eval.passed` on unthresholded runs rather than inferring `0.5`).
- **Cross-OS TestPyPI & Reliability Verification (`.github/workflows/testpypi-smoke.yml`, `tests/test_*`)**: Added a 12-cell Windows/Ubuntu/macOS × Python 3.10–3.13 clean-env outside-repo TestPyPI smoke workflow (plus real `langchain-core`, `llama-index-core`, `haystack-ai` integration verification) alongside local live-HTTP, anti-inflation metric-correctness, and operational-resilience suites.
