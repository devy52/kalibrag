# DESIGN.md — Core & Service Module Design

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Package Design (`kalibrag/` — Implemented `v0.3.1`)

- **Contracts (`kalibrag/contracts/`)**: `BaseAdapter`, `AdapterResponse`, `BaseEvaluator`, `BaseJudgeBackend` (sync + async), `BaseReporter`.
- **Registry (`kalibrag/core/registry.py`)**: Maps track/adapter/judge/reporter names to classes or lazy `"module:Attr"` strings (`ragas` is registered lazily when `ragas` + `openai` are importable).
- **Runner (`kalibrag/core/runner.py`)**: Executes `run()` (thread-pool) and `arun()` (native `asyncio.Semaphore`), isolates per-row exceptions when `on_error="record"`, computes `error_rate`, aggregates `judge_usage`, and runs `EnsembleJudge` agreement metrics when enabled.
- **Evaluators (`kalibrag/evaluators/`)**: `RagEvaluator` (claim-proof faithfulness, failure classification, `hallucination_span_f1`), `GraphEvaluator` (entity/relation/path/Cypher coverage), `RetrievalEvaluator`, `TextSimilarityEvaluator`, `GenericEvaluator`, and `RagasEvaluator`.
- **Judges (`kalibrag/judges/`)**: `LiteLLMJudge` (retries, RPM/TPM bucket limiter, JSON salvage, strict/penalized/proportional decision modes, `judge_usage` metering), `EnsembleJudge` (multi-model aggregation + Cohen's $\kappa$ / Krippendorff's $\alpha$), and `DummyJudgeBackend` (deterministic hash pseudo-scores for offline testing).

---

## 2. Planned Service Package Design (`kalibrag/service/`)

### 2.1 Module Breakdown

| Module | Responsibility |
|---|---|
| `settings.py` | Pydantic `ServiceSettings` reading `KALIBRAG_*` env vars (`DATABASE_URL`, `SECRET_KEY`, `BOOTSTRAP_API_KEY`, `MAX_CONCURRENT_RUNS`, `ALLOW_PRIVATE_ADAPTER_URLS`, `ALLOW_DYNAMIC_IMPORTS`, `CORS_ORIGINS`, `STATIC_UI_DIR`). |
| `db.py` | Async SQLAlchemy `create_async_engine`, `async_sessionmaker`, `Base`, and `init_db()` table creation (plus startup stale-run recovery). |
| `models.py` | SQLAlchemy ORM models matching the 8 tables in `ARCHITECTURE.md`. |
| `schemas.py` | Pydantic request/response models and standardized `ErrorResponse`. |
| `crypto.py` | `Fernet` encryption/decryption wrapper for `judge_credentials` + `SHA-256` API-key hashing & `krg_` token generation. |
| `auth.py` | FastAPI dependencies (`get_auth_context`, `require_project_access`) supporting project API keys and `KALIBRAG_BOOTSTRAP_API_KEY`. |
| `ssrf.py` | Hostname DNS resolution + IPv4/IPv6 CIDR validation blocking loopback, link-local, multicast, and RFC1918 targets for `HttpAdapter` unless `ALLOW_PRIVATE_ADAPTER_URLS=true`. |
| `credentials.py` | `JudgeCredentialResolver`: builds in-memory `judge_config` (`api_key`, `api_base`) without mutating `os.environ`, and returns a redacted `config_json` for DB persistence. |
| `db_cache.py` | `DatabaseJudgeCache(BaseJudgeBackend)`: wraps any `BaseJudgeBackend` and caches `(score, proof)` in `judge_cache_entries` scoped by `project_id`. |
| `job_runner.py` | `ServiceJobRunner`: manages background `asyncio.Task` execution bounded by `asyncio.Semaphore`, updates `eval_runs` progress/results/gates, supports cancellation, and fires optional completion webhooks. |
| `app.py` | `create_app(settings)` FastAPI factory: CORS, exception handlers, lifespan startup/shutdown, `/api/v1` router mounting, and optional `StaticFiles` SPA serving from `web/dist`. |
| `routers/*.py` | `health.py`, `meta.py`, `projects.py`, `datasets.py`, `runs.py`. |

---

### 2.2 Key Design Invariants

1. **`os.environ`-Free BYOK Injection**:
   - `LiteLLMJudge` forwards `**litellm_kwargs` directly to `litellm.completion` / `acompletion` and strips `_SENSITIVE_FINGERPRINT_KEYS` (`api_key`, `headers`, `authorization`, `token`, etc.) from its `cache_fingerprint`.
   - Therefore, `JudgeCredentialResolver` injects `api_key` / `api_base` into an ephemeral `EvalConfig.judge_config` copy per run without ever writing `os.environ` (safe under concurrent multi-tenant requests).
   - Before persisting `eval_runs.config_json`, a deep redaction helper strips `api_key`, `headers`, `extra_headers`, `authorization`, and `token` from both `adapter_config` and `judge_config`.

2. **Graceful In-Process Background Execution**:
   - No external Celery/Redis broker required for v1 (`kalibrag serve` runs out of the box).
   - `ServiceJobRunner` keeps a registry of active `asyncio.Task` handles keyed by `run_id` so `POST /api/v1/runs/{run_id}/cancel` can cancel in-flight tasks cleanly and `app.py` lifespan shutdown cancels/awaits pending tasks before closing the DB engine.
   - Because `EvalConfig` with `save_run=False, cache=False` is passed to `Runner(cfg).arun()`, the service owns persistence in SQL instead of writing `.kalibrag/runs/*.json` files on the server filesystem.

3. **CLI Integration (`kalibrag/cli.py`)**:
   - Add a lazy `serve` subcommand (`--host`, `--port`, `--reload`) that imports `uvicorn` and `kalibrag.service.app:create_app` only when invoked, raising a clear installation hint (`pip install "kalibrag[service]"`) if `[service]` extras are absent.
