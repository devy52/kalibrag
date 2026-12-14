# TASKS.md — Library Refinement Plan & Session Handoff

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Current State / Next Step

- **Current State**: `kalibrag v0.3.3` (comparison statistics, thinking-safe baseline harnesses, critical edge-case hardening, and automated pre-publish security/packaging audits) is complete and verified on top of the `v0.3.2` library parity release.
- **Next Step**: Ready to commit/tag `v0.3.3` or push to `github.com/devy52/kalibrag` on user request.

---

## Release Workstreams (`v0.3.2` & `v0.3.3`)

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
