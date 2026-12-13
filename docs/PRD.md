# PRD.md — KalibRAG Product Requirements

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Vision & Problem Statement

Teams building Retrieval-Augmented Generation (RAG) and GraphRAG applications need deterministic, repeatable quality gates before and after deployment. Writing custom eval scripts per project duplicates dataset loading, SUT invocation, LLM judge prompting, rate limiting, caching, and regression comparison.

`kalibrag` solves this in two cohesive layers:
1. **Local Tool & CI Library (`kalibrag` v0.3.1 — Implemented)**: Zero-server Python SDK, CLI (`kalibrag run|assert|compare|diff|runs|cache`), and `pytest` assertion helpers.
2. **Evaluation-as-a-Service (`kalibrag[service]` + `web/` — Planned)**: A FastAPI REST service backed by Postgres/Supabase (with SQLite local fallback) and a React/Vite/Tailwind dashboard so teams can run evaluations over HTTP, inspect claim-proof hallucinations visually, compare runs, and enforce CI gates centrally.

---

## 2. Target Personas

| Persona | Needs |
|---|---|
| **RAG / Application Engineer** | Fast local runs (`kalibrag run`), visual inspection of unsupported claims and highlighted hallucination spans in the dashboard, and zero-leakage BYOK judge keys. |
| **CI/CD Pipeline** | Fail-closed quality and regression gates (`kalibrag assert`, `POST /api/v1/runs`, `POST /api/v1/runs/diff`) with tail/worst-case bounds and bounded error tolerance. |
| **Platform / Team Lead** | Multi-project isolation, hashed service API keys (`krg_...`), isolated judge token/USD spend visibility (`judge_usage`), and Postgres/Supabase persistence. |

---

## 3. Core Tool Functional Requirements (Implemented in `v0.3.1`)

- **FR-1 (Multi-Track Evaluation Engine)**: MUST support `rag`, `graph`, `retrieval`, `text_similarity`, `generic`, and optional `ragas` evaluators (`track` accepts a single name or a list with track-prefixed metrics).
- **FR-2 (Claim-Proof Faithfulness & Span Localization)**: `RagEvaluator` + `LiteLLMJudge` MUST decompose answers into atomic claims (`SUPPORTED`, `UNGROUNDED`, `CONTRADICTED`), extract verbatim evidence quotes, compute `strict` / `penalized` / `proportional` scores, and resolve character offsets (`hallucination_spans`).
- **FR-3 (Fail-Closed Error Gate & Isolated Judge Usage)**: `max_error_rate` MUST default to `0.0` (explicit opt-in tolerance) so errored rows fail `kalibrag run`/`assert` rather than silently inflating pass rates. Provider token/USD usage MUST be tracked in `judge_usage` separately from SUT `cost`.
- **FR-4 (Resilience & Caching)**: MUST provide thread- and coroutine-safe token-bucket RPM/TPM rate limiting (`TokenBucketRateLimiter`), schema-versioned atomic disk caching (`FileCache` v2 with `store_prompts=False` default), and `EnsembleJudge` multi-model aggregation.
- **FR-5 (Direction-Aware Regression Detection)**: `detect_regressions()` MUST treat unit error rates (`hallucination_rate`, `contradiction_rate`, `ungrounded_rate`), `latency_ms`, and `cost` as lower-is-better while treating accuracy/grounding metrics as higher-is-better.

---

## 4. Evaluation-as-a-Service & Dashboard Requirements (Planned)

- **FR-6 (Projects & Service API-Key Auth)**: Service MUST scope datasets, credentials, runs, and cache entries by `project_id`, authenticating callers via `Authorization: Bearer krg_...` (stored as `SHA-256` hash + display prefix) with bootstrap support (`KALIBRAG_BOOTSTRAP_API_KEY`) for single-tenant self-hosting.
- **FR-7 (Bring-Your-Own-Key Judge Credentials)**: Service MUST resolve judge API credentials in priority order: (1) per-request `X-Judge-Api-Key` / `X-Judge-Api-Base` headers (memory-only, never persisted), (2) encrypted project-stored credentials (`judge_credentials`), (3) server environment fallback.
- **FR-8 (Datasets API)**: Teams MUST be able to upload JSON or JSONL datasets, list dataset versions, preview rows, and reference `dataset_id` when launching runs.
- **FR-9 (Sync & Async Evaluation Runs)**: `POST /api/v1/runs` MUST support `mode: "async"` (returns `202 Accepted` immediately with `run_id` and executes via `Runner.arun()`) and `mode: "sync"` (executes bounded datasets inline and returns the completed run). Callers MUST be able to poll status, page through per-example results, and cancel queued/running jobs.
- **FR-10 (Threshold Gate & Regression Diff API)**: Service runs MUST compute `ThresholdConfig` pass/fail status (`completed` vs. `gate_failed`) and expose `POST /api/v1/runs/diff` to compare a candidate run against a baseline run with direction-aware regression detection.
- **FR-11 (Persistent DB Judge Cache)**: Service MUST support an optional SQLAlchemy-backed `BaseJudgeBackend` cache (`judge_cache_entries`) keyed by project/model/prompt SHA-256 alongside local `FileCache`, so multi-instance or container deployments share cached judge results safely.
- **FR-12 (React + Vite + Tailwind Dashboard)**: `web/` MUST provide Overview KPIs & judge spend, Runs Explorer with live polling, Run Detail with claim-proof breakdown & highlighted `hallucination_spans`, Regression Diff comparator, Datasets Manager / Playground, and Project Settings (API keys & BYOK credentials).

---

## 5. Non-Functional Requirements

- **NFR-1 (Zero Core Bloat)**: `pip install kalibrag` MUST NOT pull FastAPI, Uvicorn, SQLAlchemy, or `cryptography`; server dependencies MUST stay under `kalibrag[service]`.
- **NFR-2 (Database Portability)**: Default `sqlite+aiosqlite` for zero-config local dev (`kalibrag serve`); production-compatible with Postgres / Supabase (`postgresql+asyncpg`).
- **NFR-3 (Fail-Safe Security)**: Dynamic Python imports (`adapter: "callable"`, arbitrary `module:Class` paths) MUST be disabled on the HTTP API by default, and `HttpAdapter` target URLs MUST pass SSRF private-IP checks unless explicitly enabled.

---

## 6. Out of Scope (v1 Service)

- Billing/Stripe subscriptions, multi-provider OAuth SSO login flows, and arbitrary untrusted Python UDF sandboxing over HTTP.
