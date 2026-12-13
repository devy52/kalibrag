# TRD.md — KalibRAG Technical Requirements

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Runtime & Dependency Constraints

- **Python**: `>= 3.10` (CI matrix across `3.10`–`3.13`; verified locally on `.venv` Python `3.14.7`).
- **Core Package (`kalibrag`)**: `pydantic>=2.0,<3.0`, `pyyaml>=6.0,<7.0`, `litellm>=1.0,<2.0`, `python-dotenv>=1.0,<2.0`.
- **Optional Core Extras**:
  - `kalibrag[text-metrics]`: `sacrebleu>=2.0`, `rouge-score>=0.1` (`TextSimilarityEvaluator` defaults to offline `exact_match` + `f1`).
  - `kalibrag[bertscore]`: `bert-score>=0.3`.
  - `kalibrag[ragas]`: `ragas>=0.4,<0.5`, `langchain-community>=0.3,<0.4`.
- **Planned Service Extra (`kalibrag[service]`)**:
  - `fastapi>=0.115,<1.0`
  - `uvicorn[standard]>=0.30,<1.0`
  - `sqlalchemy[asyncio]>=2.0,<3.0`
  - `aiosqlite>=0.20,<1.0`
  - `asyncpg>=0.30,<1.0`
  - `cryptography>=43.0,<45.0`
  - `httpx>=0.27,<1.0` (test & async webhook client)
- **Planned Frontend (`web/`)**: Node.js `>= 20`, `React 19`, `TypeScript`, `Vite`, `Tailwind CSS`.

---

## 2. Database & Persistence Portability

- **Connection URI (`KALIBRAG_DATABASE_URL`)**:
  - Local dev default: `sqlite+aiosqlite:///./.kalibrag/service.db` (parent directory auto-created).
  - Production / Supabase Postgres: `postgresql+asyncpg://postgres:<password>@<host>:5432/postgres` (with `pool_pre_ping=True`, `pool_size` configurable).
- **Schema Portability**:
  - Primary keys: `String(36)` UUID strings (`uuid.uuid4()`) so schemas behave identically on SQLite and Postgres without dialect-only `UUID` extensions.
  - Structured payloads: SQLAlchemy `JSON` type (maps cleanly to `TEXT`/`JSON` on SQLite and `JSON`/`JSONB` on Postgres).
  - Timestamps: timezone-aware UTC `DateTime(timezone=True)`.

---

## 3. Scoring, Calibration, & Rate-Limiting Specifications

### 3.1 Faithfulness Decision Rules (`LiteLLMJudge.compute_calibrated_score`)
Given supported claims $S$, ungrounded claims $U$, and contradicted claims $K$, with $N = S + U + K$:
- **Proportional (`proportional`)**: $f_{\text{prop}} = S / N$.
- **Penalized (`penalized`, $\alpha \in [0, 1]$)**: $f_{\text{pen}} = \max(0.0, \min(1.0, (S - \alpha(U + K)) / N))$.
- **Strict (`strict`, default)**: Binary decision-boundary rule at $\tau = 0.50$ (not posterior probability calibration; use `kalibrag.core.calibration` for Brier/ECE/PAVA/Conformal/PPI):
  - $1.0$ if $S = N$ (or $N = 0$),
  - $0.0$ if $S = 0$ and $N > 0$,
  - $(S / N) \times 0.25$ if $K > 0$, else $(S / N) \times 0.45$.

### 3.2 Concurrency, Rate Limiting, & Usage Metering
- `TokenBucketRateLimiter` enforces thread-safe and `asyncio`-safe virtual-schedule RPM/TPM pacing; rejects non-finite, boolean, or non-positive limits (`ValueError`).
- `judge_usage` aggregates `calls`, `responses_with_usage`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `unpriced_calls`, and `models` across live judge invocations without charging cache hits twice or conflating judge spend with SUT `cost`.

---

## 4. Service Security & Credential Specifications

- **Service API Keys (`krg_<prefix>_<random>`)**:
  - Generated via `secrets.token_urlsafe(32)`; raw secret returned **once** at creation time.
  - Database stores `key_prefix` (first 8 chars after `krg_`) and `key_hash = sha256(raw_key).hexdigest()`.
  - Verified using `hmac.compare_digest` over normalized SHA-256 digests.
- **Project BYOK Judge Keys (`judge_credentials`)**:
  - Encrypted using `cryptography.fernet.Fernet` (AES-128-CBC + HMAC-SHA256) keyed by `KALIBRAG_SECRET_KEY` (URL-safe base64 32-byte key).
  - If `KALIBRAG_SECRET_KEY` is unset, storing persistent project BYOK credentials MUST fail closed with `503` (per-request `X-Judge-Api-Key` headers still work in memory without `KALIBRAG_SECRET_KEY`).
- **Bootstrap Mode**:
  - When `KALIBRAG_BOOTSTRAP_API_KEY` is configured and zero keys exist in DB, `/api/v1/projects` allows initial project/key creation via `Authorization: Bearer <KALIBRAG_BOOTSTRAP_API_KEY>`.

---

## 5. Performance & Reliability Targets

- **API Latency**: Non-execution metadata/read endpoints (`GET /runs`, `GET /datasets`, `GET /health`) `< 100 ms` p95.
- **Startup Recovery**: Any `eval_runs` row still marked `running` or `queued` after process restart MUST be transitioned to `failed` with an explicit recovery reason on service startup so clients never poll forever.
- **Core Package Type Safety**: `pyright` MUST pass with `0 errors, 0 warnings, 0 informations` across `kalibrag/` and `tests/`.
