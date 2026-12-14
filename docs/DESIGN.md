# DESIGN.md — Module Contracts & Design Patterns

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Contracts & Extension Points

- **Custom Evaluators / Adapters / Judges**: Callers pass dotted paths (`"pkg.mod:MyClass"`) in YAML or register classes in `kalibrag.registry`.
- **Lazy Optional Registration (`Registry`)**: `RagasEvaluator` is registered as `"kalibrag.evaluators.ragas_backed:RagasEvaluator"` only when `ragas` and `openai` are importable, avoiding heavy import overhead when unused.

---

## 2. Key Design Decisions (`v0.3.2` – `v0.3.3`)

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
