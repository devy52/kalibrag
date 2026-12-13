# DECISIONS.md — Architecture Decision Records

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

## ADR-001: Single-Pass Claim-Proof Faithfulness & Structured JSON Salvage

- **Date**: 2026-10-17
- **Status**: `accepted`
- **Context**: Multi-sentence LLM responses containing 1–2 fabricated claims alongside 6+ supported claims score `> 0.50` under naive proportional averaging (`supported / total`), while reasoning models can truncate JSON outputs under tight token limits.
- **Options Considered**:
  1. Proportional averaging only (`supported / total`), pushing threshold tuning onto callers.
  2. Single-pass atomic claim-proof decomposition (`SUPPORTED`, `UNGROUNDED`, `CONTRADICTED`) with `strict` boundary alignment (`0.45x` ungrounded / `0.25x` contradicted) alongside `proportional` and `penalized` modes, plus structured `"claims": [...]` JSON salvage without prose guessing.
- **Trade-off Matrix**:

| Criterion | Option 1 (Proportional Only) | Option 2 (Claim-Proof + Decision Modes + JSON Salvage) |
|---|---|---|
| Standard `>= 0.5` CI Compatibility | Low (partial hallucinations pass) | High (any ungrounded/contradicted claim scores `< 0.5`) |
| Auditability | Score only | Per-claim verdicts, quotes, and character spans |
| Failure Resilience | Fails on mid-JSON truncation | Salvages complete claim objects; fails closed otherwise |

- **Decision & Rationale**: Adopt **Option 2** across `RagEvaluator` and `LiteLLMJudge`, keeping `strict` explicitly documented as a binary decision rule while standalone probability calibration lives in `kalibrag.core.calibration`.
- **Consequences**: Callers get both binary CI gating at `0.5` and raw `claim_support_ratio` / `hallucination_rate` diagnostics; future scoring changes must preserve fail-closed parsing.
- **Supersedes / Superseded-by**: None.

---

## ADR-002: Lazy Optional Evaluator Registration & Offline Text-Similarity Defaults

- **Date**: 2026-10-17
- **Status**: `accepted`
- **Context**: Eagerly importing `ragas` and downloading NLP models slowed CLI startup by ~4s and broke offline environments.
- **Options Considered**:
  1. Eager imports at package load time.
  2. Lazy `"module:Attr"` registration in `Registry` when optional dependencies exist (`ragas`, `openai`), and strictly offline defaults (`exact_match`, `f1`) in `TextSimilarityEvaluator`.
- **Trade-off Matrix**:

| Criterion | Option 1 (Eager) | Option 2 (Lazy + Offline Defaults) |
|---|---|---|
| CLI Startup Latency | ~4.0s | <0.15s |
| Minimal Install Footprint | Breaks without extras | Runs cleanly offline |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: `kalibrag` CLI and core SDK run offline with minimal dependencies while supporting `kalibrag[ragas]` and `kalibrag[text-metrics]` seamlessly when installed.
- **Supersedes / Superseded-by**: None.

---

## ADR-003: Fail-Closed Default Error Gate & Isolated `judge_usage` Accounting

- **Date**: 2026-12-11
- **Status**: `accepted`
- **Context**: Silently dropping errored examples from aggregate scores can make failing CI runs appear green, and mixing judge LLM token spend with SUT `cost` misattributes evaluation overhead.
- **Options Considered**:
  1. Continue omitting errored rows by default unless `max_error_rate` is explicitly set.
  2. Default `max_error_rate` to `0.0` (explicit opt-in tolerance) on `kalibrag run`/`assert` and track provider token/USD spend in `judge_usage` separately from SUT `cost` (flagging unknown pricing as `unpriced_calls`).
- **Trade-off Matrix**:

| Criterion | Option 1 (Permissive Default) | Option 2 (Fail-Closed + Isolated Usage) |
|---|---|---|
| CI Gate Safety | Masks failing rows | Fails loudly on any unhandled example error |
| Cost Attribution | Conflated or hidden | SUT `cost` and `judge_usage` cleanly separated |

- **Decision & Rationale**: Adopt **Option 2** in `kalibrag 0.3.1`.
- **Consequences**: Documented breaking behavior change in `CHANGELOG.md`; users needing tolerant batches configure `max_error_rate` explicitly.
- **Supersedes / Superseded-by**: None.

---

## ADR-004: Optional `kalibrag[service]` FastAPI Boundary & Dual SQLite / Supabase-Postgres Persistence

- **Date**: 2026-12-13
- **Status**: `proposed`
- **Context**: Users need to operate `kalibrag` as a persistent HTTP evaluation service + dashboard UI while keeping `pip install kalibrag` lightweight for CLI and library consumers.
- **Options Considered**:
  1. Add FastAPI/SQLAlchemy directly to core dependencies and require Postgres everywhere.
  2. Keep service dependencies strictly inside optional `kalibrag[service]` (`kalibrag/service/`), using async SQLAlchemy (`sqlite+aiosqlite` local dev fallback, `postgresql+asyncpg` for Supabase/Postgres production) and an in-process `asyncio` job runner with startup orphan recovery.
- **Trade-off Matrix**:

| Criterion | Option 1 (Mandatory Server + Postgres) | Option 2 (`kalibrag[service]` + Dual SQLite/Postgres) |
|---|---|---|
| Core Install Footprint | Heavy | Zero bloat for CLI/SDK users |
| Local Developer DX | Requires Docker/Postgres | `kalibrag serve` works zero-config with SQLite |
| Production Readiness | High | High (`DATABASE_URL` swaps seamlessly to Supabase/Postgres) |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: `kalibrag/` core stays free of web/DB imports; service schemas use portable `String(36)` UUIDs and standard SQLAlchemy `JSON` types.
- **Supersedes / Superseded-by**: None.

---

## ADR-005: `os.environ`-Free BYOK Judge Credential Injection & Encrypted Project Secret Storage

- **Date**: 2026-12-13
- **Status**: `proposed`
- **Context**: Multi-tenant / BYOK HTTP requests cannot safely mutate global `os.environ` (`OPENAI_API_KEY`) across concurrent async runs, and plaintext LLM keys must never be stored in `eval_runs.config_json`.
- **Options Considered**:
  1. Set `os.environ` temporarily under a global lock.
  2. Resolve credentials (`X-Judge-Api-Key` header -> Fernet-encrypted `judge_credentials` -> env fallback), inject into an ephemeral per-run `EvalConfig.judge_config` copy (already forwarded by `LiteLLMJudge` and excluded from `cache_fingerprint`), and redact sensitive keys before DB persistence.
- **Trade-off Matrix**:

| Criterion | Option 1 (`os.environ` Mutation) | Option 2 (Per-Run Ephemeral `judge_config` + Fernet DB) |
|---|---|---|
| Concurrent Request Safety | Race-prone / serialized | 100% isolated per run |
| Secret Leakage Risk | High if logged/persisted | Redacted before DB write; `Fernet` at rest |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: Requires `KALIBRAG_SECRET_KEY` when persisting project BYOK credentials; per-request headers remain memory-only and work even without `KALIBRAG_SECRET_KEY`.
- **Supersedes / Superseded-by**: None.

---

## ADR-006: HTTP Service Security Fences (Dynamic-Import Block & `HttpAdapter` SSRF Guard)

- **Date**: 2026-12-13
- **Status**: `proposed`
- **Context**: `EvalConfig` supports loading arbitrary `module:Class` dotted paths and `HttpAdapter` calls arbitrary URLs — safe for local trusted CLI configs, unsafe if exposed unchecked on an HTTP service.
- **Options Considered**:
  1. Allow arbitrary `EvalConfig` strings on `POST /api/v1/runs`.
  2. Enforce an explicit allowlist of built-in tracks/adapters/judges on the HTTP API (`KALIBRAG_ALLOW_DYNAMIC_IMPORTS=false` default) and validate resolved DNS IPs on `HttpAdapter` / webhook URLs against loopback/private/link-local CIDRs (`KALIBRAG_ALLOW_PRIVATE_ADAPTER_URLS=false` default, opt-in for local dev).
- **Trade-off Matrix**:

| Criterion | Option 1 (Unchecked) | Option 2 (Allowlist + SSRF IP Guard) |
|---|---|---|
| RCE / SSRF Risk | Critical | Mitigated by default, configurable for local dev |
| Local CLI Flexibility | Unchanged | Unchanged (`kalibrag run` unaffected) |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: All service run requests pass through input validation before creating `EvalConfig` or launching `Runner.arun()`.
- **Supersedes / Superseded-by**: None.
