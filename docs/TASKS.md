# TASKS.md — Implementation Plan & Session Handoff

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Current State / Next Step

- **Current State**: Clean `kalibrag v0.3.1` core tool verified (`358 passed, 0 skipped`, `pyright` `0` errors), synced to `github.com/devy52/kalibrag`, and complete Evaluation-as-a-Service + Dashboard specification baseline (`PRD`, `TRD`, `ARCHITECTURE`, `DESIGN`, `FLOWS`, `API-SPEC`, `UI-SPEC`, `ONTOLOGY`, `GUARDRAILS`, `CODEBASE_MAP`, `DECISIONS`, `TASKS`) established under `docs/`.
- **Next Step**: Awaiting user go-ahead to implement **Feature 1 (Service Persistence & Settings Foundation)**.

---

## Service & Dashboard Build Plan (7 Incremental Features)

### Feature 1 — Service Persistence & Settings Foundation (`kalibrag[service]`)
- **Scope**: Add `service` optional extra in `pyproject.toml`; implement `kalibrag/service/settings.py`, `db.py` (SQLite default + Postgres/Supabase async driver support), and `models.py` (8 tables from `ARCHITECTURE.md`).
- **Verification**: Unit tests creating tables in ephemeral SQLite, verifying CRUD & cascade constraints, and confirming `import kalibrag` does not import FastAPI/SQLAlchemy.

### Feature 2 — Service API-Key Auth, BYOK Crypto, & Security Fences
- **Scope**: Implement `crypto.py` (`krg_` token minting/SHA-256 hashing + `Fernet` encryption), `auth.py` (Bearer + bootstrap key), `credentials.py` (`os.environ`-free injection + config redaction), and `ssrf.py` (dynamic-import block + DNS/CIDR SSRF guard).
- **Verification**: Security unit tests covering wrong/revoked keys, missing `KALIBRAG_SECRET_KEY` fail-closed behavior, config redaction, `adapter="callable"` rejection, and `127.0.0.1` / `169.254.169.254` SSRF blocks.

### Feature 3 — Projects, Credentials, & Datasets REST Endpoints
- **Scope**: Implement `app.py`, `schemas.py`, and routers for `/api/v1/health`, `/api/v1/meta/tracks`, `/api/v1/projects`, `/api/v1/projects/{id}/api-keys`, `/api/v1/projects/{id}/credentials`, and `/api/v1/datasets` (JSON & `.jsonl` upload/pagination/delete).
- **Verification**: `httpx.AsyncClient` ASGI integration tests across happy paths, `401`/`403` isolation, and oversized upload rejection.

### Feature 4 — Evaluation Runs Engine, DB Judge Cache, & Regression Diff API
- **Scope**: Implement `db_cache.py`, `job_runner.py` (sync + background async `Runner.arun()`, startup orphan recovery, cancellation), `/api/v1/runs` + `/items` + `/cancel` + `/diff`, and `kalibrag serve` CLI subcommand.
- **Verification**: End-to-end API tests using `DummyJudgeBackend` / `RecordedJudge` proving `completed` vs. `gate_failed`, `judge_usage` persistence, DB cache hit savings, and direction-aware `/runs/diff`.

### Feature 5 — React + Vite + Tailwind Frontend Shell, Overview, & Playground (`web/`)
- **Scope**: Scaffold `web/` (`Vite + React + TypeScript + Tailwind`), typed `/api/v1` client, `sessionStorage` API-key modal, Project switcher, Overview dashboard, Datasets uploader, and Run Launcher Playground.
- **Verification**: TypeScript type-check (`tsc --noEmit`), `npm run build`, and frontend component/unit tests.

### Feature 6 — Run Detail Claim-Proof Inspector, Live Polling, & Diff UI
- **Scope**: Build Runs Explorer (2s polling while active), Run Detail threshold pills + expandable Claim-Proof & `hallucination_spans` highlighter drawer, Compare / Regression Diff view, and Project Settings (API keys & BYOK credentials).
- **Verification**: `tsc --noEmit`, `npm run build`, and UI interaction tests against mocked `/api/v1` payloads.

### Feature 7 — Production Packaging, Static UI Serving, Docker/Supabase Guide, & E2E Check
- **Scope**: Optional static `web/dist` mount in `kalibrag serve`, `.env.example` service/Supabase Postgres variables, `Dockerfile`, and CI workflow updates for service tests + `web/` build.
- **Verification**: Clean `kalibrag serve` smoke test serving API + built UI, full `pytest` + `pyright` + `npm run build` gate.
