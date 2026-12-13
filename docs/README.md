# KalibRAG Documentation Hub

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

Documentation for `kalibrag` (`v0.3.1`), covering the core Python evaluation toolkit (CLI, SDK, `pytest` plugin) and the planned **Evaluation-as-a-Service** platform (FastAPI REST API, SQLite/Postgres-Supabase storage, and React/Vite/Tailwind dashboard).

---

## Canonical Document Index

| Document | Scope |
|---|---|
| [**Root README**](../README.md) | Installation, quickstart, built-in tracks, CLI, and Python SDK |
| [**PRD**](PRD.md) | Product vision, personas, and functional/non-functional requirements for tool + service |
| [**TRD**](TRD.md) | Technical stack, dependency constraints, DB portability, scoring rules, and security specs |
| [**ARCHITECTURE**](ARCHITECTURE.md) | Layered boundaries, deployment topology, and relational ER diagram |
| [**DESIGN**](DESIGN.md) | Module design for `kalibrag/service/`, BYOK credential resolution, and job runner |
| [**FLOWS**](FLOWS.md) | Mermaid sequence, flowchart, and state diagrams for CLI, salvage, async runs, and diff gates |
| [**API-SPEC**](API-SPEC.md) | `/api/v1` REST endpoints, auth headers, request/response schemas, and error contract |
| [**UI-SPEC**](UI-SPEC.md) | React + Vite + Tailwind CSS dashboard (`web/`) views, components, and state rules |
| [**ONTOLOGY**](ONTOLOGY.md) | Domain entities, run lifecycle invariants, and metric directionality rules |
| [**GUARDRAILS**](GUARDRAILS.md) | RCE prevention, SSRF protection, secret redaction, and resource limits |
| [**CODEBASE_MAP**](CODEBASE_MAP.md) | Current (`v0.3.1`) and planned (`kalibrag/service/`, `web/`) file inventory |
| [**DECISIONS**](DECISIONS.md) | Architecture Decision Records (`ADR-001`–`ADR-006`) |
| [**TASKS**](TASKS.md) | Active handoff state and 7-feature incremental implementation plan |
| [**TESTS-INSTRUCTIONS**](TESTS-INSTRUCTIONS.md) | Commands for unit/integration tests, type checks, build checks, and planned service/UI gates |
| [**VALIDATION_PLAN**](VALIDATION_PLAN.md) | Meta-evaluation and regression verification methodology |

---

## System Context

```mermaid
flowchart LR
    CLI["kalibrag CLI / Python SDK / pytest"] --> Core["kalibrag Core Engine (Runner, Evaluators, Judges)"]
    UI["React + Vite + Tailwind UI (web/)"] -->|"HTTPS + Bearer krg_... + Optional X-Judge-Api-Key"| API["FastAPI Service (/api/v1)"]
    CI["CI/CD & External Clients"] -->|"REST API"| API
    API --> Guard["Auth, SSRF & Dynamic-Import Guardrails"]
    Guard --> JobRunner["Async Job Runner (Runner.arun)"]
    JobRunner --> Core
    Core -->|"LiteLLM / HTTP SUT"| LLM["LLM Judges & Target RAG Systems"]
    API --> Store["SQLAlchemy Async Store (SQLite Dev / Postgres-Supabase Prod)"]
    JobRunner --> Store
```
