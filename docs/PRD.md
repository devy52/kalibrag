# PRD.md — KalibRAG Product Requirements

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Vision & Problem Statement

Engineering teams building RAG and GraphRAG pipelines need a lightweight, `pip`-installable Python harness to evaluate answer faithfulness, context retrieval, and graph grounding locally and in CI without rewriting dataset loaders, LLM judge retry loops, rate limiters, or report generators per project.

---

## 2. Target Personas

| Persona | Primary Needs |
|---|---|
| **RAG / LLM Developer** | Fast `kalibrag.evaluate()` / `kalibrag run` feedback, standalone HTML/Markdown/JSON reports, and provider-agnostic LiteLLM routing without hidden third-party gateway defaults. |
| **CI / Release Engineer** | Fail-closed `kalibrag assert`, zero-token `kalibrag validate`, `kalibrag diff` regression checks, and sync/async `pytest` assertion helpers. |
| **Python SDK Integrator** | Programmatic access to thresholds (`EvaluationResult.passed`), run persistence (`save_run`), and report rendering (`save_report`) directly from Python without shelling out to the CLI. |

---

## 3. Functional Requirements

- **FR-1 (Multi-Track Evaluation Engine)**: Support `rag`, `graph`, `retrieval`, `text_similarity`, `generic`, and optional `ragas` evaluators (`track` accepts one track or a list with prefixed metric keys).
- **FR-2 (Claim-Proof Faithfulness & Span Offsets)**: Decompose answers into atomic claims (`SUPPORTED`, `UNGROUNDED`, `CONTRADICTED`), extract verbatim evidence quotes, compute `strict` / `penalized` / `proportional` scores, and resolve character offsets (`hallucination_spans`).
- **FR-3 (Fail-Closed Error Gate & Isolated `judge_usage`)**: Default `max_error_rate` to `0.0` (opt-in tolerance) so failed rows fail `run`/`assert`/SDK gates instead of silently dropping out of aggregates; track live judge token/USD spend in `judge_usage` separately from SUT `cost`.
- **FR-4 (Resilience, Caching, & Ensembles)**: Provide thread- and coroutine-safe RPM/TPM token-bucket pacing, atomic schema-v3 disk caching (`FileCache` with `store_prompts=False`), and multi-model `EnsembleJudge` aggregation.
- **FR-5 (Direction-Aware Regression Detection)**: Treat unit error rates (`hallucination_rate`, `contradiction_rate`, `ungrounded_rate`), `latency_ms`, and `cost` as lower-is-better while treating quality/grounding metrics as higher-is-better.
- **FR-6 (Safe `compare()` Provider Routing)**: Default `kalibrag.compare()` to standard `"gpt-4o-mini"` and native LiteLLM routing (`api_base=None` unless explicitly passed or configured via `OPENAI_API_BASE` / `OPENAI_BASE_URL`), never routing OpenAI credentials to third-party endpoints silently.
- **FR-7 (Python SDK Parity)**: Expose `thresholds`, `evaluator_config`, `cache_dir`, `save_run`, `run_id`, and `runs_dir` in `evaluate()` / `aevaluate()`, plus `EvaluationResult.passed`, `threshold_failures`, and `save_report()`.
- **FR-8 (CLI Ergonomics & Async `pytest` Helpers)**: Provide `kalibrag --version`, `kalibrag validate --config ...` (zero LLM calls), `kalibrag runs show|delete <run_id>`, and `async` `aassert_faithful` / `aassert_rag_quality` / `aassert_graph_grounded` helpers.
- **FR-9 (Cross-Framework Shadow Comparison & Pre-Publish Gates)**: Expose `coverage`, `itt_accuracy`, `roc_auc`, `ece`, `brier_score`, structured `failure_counts`, matched-completion pairwise metrics (`pearson_r`, `spearman_rho`, `cohens_kappa`, `mcnemar_test`, `paired_bootstrap_test`), built-in `zero_shot` + thinking-safe `deepeval` v2 / optional `ragchecker` harnesses in `compare()` and `kalibrag compare --dataset`, out-of-scope abstention robustness, and automated `bandit`/`twine`/`check-wheel-contents` pre-publish audits.

---

## 4. Non-Functional Requirements & Out of Scope

- **NFR-1**: `pip install kalibrag` MUST stay lightweight (`pydantic`, `pyyaml`, `litellm`, `python-dotenv` only).
- **NFR-2**: Importing `kalibrag` MUST NOT load `.env` automatically (only `kalibrag` CLI `main()` loads `.env`).
- **Out of Scope**: Hosted web servers, REST APIs, database backends, and browser/frontend UIs.
