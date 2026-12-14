# TASKS.md — Library Refinement Plan & Session Handoff

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Current State / Next Step

- **Current State**: `kalibrag v0.3.5` (staged on TestPyPI via run `49261370851`) + post-staging telemetry threshold propagation (`EvalResult.evaluate_row_thresholds()`, `export_openinference_jsonl()` -> `eval.passed`/`eval.run_passed`/`eval.threshold_failures`), cross-OS TestPyPI smoke workflow (`.github/workflows/testpypi-smoke.yml`), and integration/metric-correctness/operational-resilience suites verified locally (`pytest` `407 passed`, `pyright` `0 errors`, `bandit` `0` Medium/High).
- **Next Step**: Push these updates to `origin/main` and run `testpypi-smoke.yml` (`version=0.3.5`) across Windows/Ubuntu/macOS × Python 3.10–3.13 + real framework packages; cut `v0.3.6` when ready to ship the telemetry threshold fix to TestPyPI/PyPI.

---

## Release Workstreams (`v0.3.2` – `v0.3.5`+)

### `v0.3.5` Post-Staging Hardening & Verification Workstream
1. **Threshold-Driven Telemetry (`kalibrag/core/runner.py`, `telemetry.py`)**: Propagated `EvalConfig.thresholds` and `EvalResult.failed_thresholds()` into OpenInference spans (`eval.passed`, `eval.run_passed`, `eval.threshold_failures`), omitting `eval.passed` on unthresholded runs (`tests/test_v036_telemetry_thresholds.py`, `ADR-009`).
2. **Cross-OS & Real-Framework TestPyPI Smoke Workflow (`.github/workflows/testpypi-smoke.yml`)**: Added 12-cell Windows/Ubuntu/macOS × Python 3.10–3.13 clean-env outside-repo install & CLI matrix plus real `langchain-core`, `llama-index-core`, and `haystack-ai` integration checks.
3. **Reliability, Anti-Inflation, & Resilience Suites**: Added `tests/test_integration_reliability.py` (live HTTP auth/timeout/malformed/large-context, async cancellation, LangChain `Document`), `tests/test_metric_correctness.py` (contradictions, partial/multi-hop, abstention anti-inflation, context pollution, semantic aliases, `EnsembleJudge` disagreement), and `tests/test_operational_resilience.py` (8-thread `FileCache`, `TokenBucketRateLimiter` recovery, `LiteLLMJudge` transient outage retries, partial-run cache recovery, cost accounting, `N=500` `tracemalloc` bound).

### `v0.3.5` Completed Workstream — Developer Preview & Pre-Beta Readiness
1. **Shared Context Normalization (`kalibrag/core/context.py`, `http.py`, `python_callable.py`, `dataset.py`)**: Extracted text (`page_content`, `text`, `content`, `passage`, `chunk`, `paragraph_text`, nested `node`, `.get_content()`) from LangChain/LlamaIndex/Haystack dicts and objects while preserving per-document metadata in `metadata["context_metadata"]`.
2. **OpenInference Telemetry Pass/Fail & Error Fix (`kalibrag/core/telemetry.py`)**: Omitted indeterminate `eval.passed` on non-RAG tracks (`generic`, `retrieval`, `graph`) unless `eval_passed` is explicit; emitted `status_code="ERROR"`, `eval.error`, and `eval.passed=False` for errored rows; normalized structured context documents.
3. **Opt-In `RunStore` (`config.py`, `cli.py`)**: Switched `EvalConfig.save_run` default to `False`, added `--save-run` and conflict validation to `kalibrag run`, and updated CLI/config tests.
4. **Release Safety, Privacy Docs, & Issue Triage (`0.3.5`)**: Bumped version to `0.3.5`, removed automatic `release: [published]` trigger from `publish.yml`, made `ci.yml` version checks dynamic, added Data Handling & Privacy + TestPyPI install docs to `README.md`, added `.github/ISSUE_TEMPLATE/*` + `SECURITY.md`, clarified `v0.3.3 -> v0.3.4` audit provenance, and logged `ADR-008`.

### `v0.3.2` Completed Workstream — Python Library Parity & PyPI Packaging
1. **Docs & Config Cleanup**: Removed `API-SPEC.md` / `UI-SPEC.md`; aligned `docs/`, `.env.example`, and `.gitignore` to the `pip`-installable Python library.
2. **Safe `compare()` Provider Routing**: Defaulted `judge_model="gpt-4o-mini"` and `api_base=None` (no NVIDIA NIM fallback).
3. **SDK Parity**: Added `thresholds`, `evaluator_config`, `cache_dir`, `save_run`, `run_id`, `runs_dir`, `EvaluationResult.passed`, `threshold_failures`, `save_report()`, and top-level `EvalConfig` / `ThresholdConfig` exports.
4. **CLI Ergonomics**: Added `RunStore.delete()`, `kalibrag --version`, offline `kalibrag validate --config`, and `kalibrag runs show|delete`.
5. **Async `pytest` Helpers & PyPI Workflow**: Added `aassert_faithful`, `aassert_rag_quality`, `aassert_graph_grounded`, `CHANGELOG.md`, and `.github/workflows/publish.yml`.

### `v0.3.3` Completed Workstream — Comparison Metrics, Thinking-Safe Harnesses, Edge-Case Hardening, & Pre-Publish Audits
1. **Statistical Comparison Primitives (`kalibrag/core/stats.py`)**: Added `roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, `paired_bootstrap_test`, and `classify_baseline_error` (exported from `kalibrag`).
2. **Thinking-Safe Baseline Harnesses (`kalibrag/evaluators/baseline_harnesses.py`)**: Added `ThinkingSafeDeepEvalLLM` (v1/v2 with 16,384-token budget + truncated JSON salvage), built-in `ZeroShotFaithfulnessAdapter`, and optional `OfficialRAGCheckerAdapter` with zero-skip offline unit tests (`tests/test_baseline_harnesses.py`).
3. **Rich Shadow Comparison & CLI Mode (`kalibrag/api.py`, `kalibrag/cli.py`)**: Added `coverage`, `itt_accuracy`, `accuracy_ci_95`, `roc_auc`, `ece`, `brier_score`, `failure_counts`, `ComparisonResult.pairwise`, and `kalibrag compare --dataset <path.jsonl> [--frameworks ...] [--output ...]`.
4. **Edge-Case & Scheme Hardening (`kalibrag/evaluators/graph.py`, `rag.py`, `adapters/http.py`)**: Expanded natural refusal markers (`"i don't know"`), handled empty-context abstentions in `answer_relevancy`, enforced `http`/`https` schemes in `HttpAdapter`, and added `tests/test_edge_cases_robustness.py`.
5. **Automated Security & Packaging Audits (`pyproject.toml`, `.github/workflows/ci.yml`, `publish.yml`)**: Added `kalibrag[audit]` extra (`bandit`, `twine`, `check-wheel-contents`, `pip-audit`, `ruff`), CI `security-and-package-audit` job, TestPyPI `workflow_dispatch` support, and `ADR-006`.

### `v0.3.4` Completed Workstream — Pre-Release Hardening, Thinking-Model Budgeting, & Empirical Audit
1. **Input/Config/Store Hardening**: Added `RunStore` path-traversal blocking (`_SAFE_RUN_ID_RE`), `EvalConfig` validation (`faithfulness_mode`, `ensemble_aggregation`, positive rate limits), offline metric validation (`validate_metrics_for_tracks()`), CLI `--cache`/`--no-cache` conflict enforcement, and `rouge` alias + `_token_f1` cleanup (`ADR-007`).
2. **Dataset, Adapter, & Evaluator Fail-Closed Behavior**: Handled null dataset `metadata`, strict `label` coercion, scalar broadcasting, missing-path `FileNotFoundError`, explicit `""`/`[]` preservation in `HttpAdapter`/`PythonCallableAdapter`, fail-closed empty output/context scoring in `RagEvaluator`, mixed-refusal tightening in `GraphEvaluator`, and deferred OpenAI client creation in `RagasEvaluator`.
3. **Deterministic Judge & Thinking-Model Token Escalation**: Defaulted `LiteLLMJudge` to `temperature=0.0` (with retry fallback) and `max_tokens=8192` with automatic one-shot `16384` escalation on `finish_reason="length"` empty responses + `4096` legacy step-down without mutating `cache_fingerprint`; added framework validation, `faithfulness_mode`, `max_tokens`, and non-OpenAI baseline guards to `kalibrag.compare()`.
4. **Verified Live & Offline Audit + `v0.3.4` Docs Sync**: Verified `0` `thinking_truncation` failures across Fireworks `RAGBench` (`N=60`), `RGB` (`N=60`), and `FRAMES` (`N=50`), added benchmark/shadow tables to `README.md`, bumped version to `0.3.4`, and verified clean `pytest`, `pyright`, `bandit`, `build`, `twine check --strict`, and `check-wheel-contents`.
