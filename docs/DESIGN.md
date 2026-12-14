# DESIGN.md — Module Contracts & Design Patterns

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Contracts & Extension Points

- **Custom Evaluators / Adapters / Judges**: Callers pass dotted paths (`"pkg.mod:MyClass"`) in YAML or register classes in `kalibrag.registry`.
- **Lazy Optional Registration (`Registry`)**: `RagasEvaluator` is registered as `"kalibrag.evaluators.ragas_backed:RagasEvaluator"` only when `ragas` and `openai` are importable, avoiding heavy import overhead when unused.

---

## 2. Key Design Decisions (`v0.3.2`)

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
