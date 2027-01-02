# KalibRAG Documentation Hub

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

Documentation for `kalibrag`, a `pip`-installable Python evaluation library, CLI, and `pytest` plugin for RAG, GraphRAG, and LLM pipelines.

---

## `0.7.0` beta

See the [validation record](VALIDATION_PLAN.md), [scoring decision](DECISIONS.md#adr-024), [isolated RAGChecker decision](DECISIONS.md#adr-025), [Pillow CVE exception](DECISIONS.md#adr-026), [calibration instructions](TESTS-INSTRUCTIONS.md#benchmark-070), and [offline RAGChecker verification](TESTS-INSTRUCTIONS.md#shadow-070). The [calibration results](v070-calibration-results.json) and [shadow comparison](v070-benchmark-results.json) carry `0.7.0` runtime provenance.

## Canonical Document Index

| Document | Scope |
|---|---|
| [**Root README**](../README.md) | Installation, quickstart, built-in tracks, CLI, and Python SDK |
| [**PRD**](PRD.md) | Product vision, personas, functional/non-functional requirements, and scope boundaries |
| [**TRD**](TRD.md) | Python runtime, dependency constraints, scoring formulas, caching, and rate-limiting specs |
| [**ARCHITECTURE**](ARCHITECTURE.md) | Package layering, module dependencies, and `.kalibrag/` disk layout |
| [**DESIGN**](DESIGN.md) | Class contracts, SDK/CLI parity, safe gateway routing, and async `pytest` assertions |
| [**FLOWS**](FLOWS.md) | Mermaid diagrams for `Runner`, claim-proof salvage, `validate`, and regression diffing |
| [**ONTOLOGY**](ONTOLOGY.md) | Core data models and metric directionality rules |
| [**GUARDRAILS**](GUARDRAILS.md) | Secret hygiene, fail-closed error gating, input validation, provider routing safety, and [scope & contribution filter](GUARDRAILS.md#3-scope--contribution-filter-issues-fixes--upgrades) |
| [**CODEBASE_MAP**](CODEBASE_MAP.md) | Repository directory and module inventory |
| [**DECISIONS**](DECISIONS.md) | Architecture decisions, [proof integrity](DECISIONS.md#adr-012) and [single-pass omissions](DECISIONS.md#adr-013) |
| [**TASKS**](TASKS.md) | Current handoff and [audit repair plan](BETA_FEEDBACK_IMPLEMENTATION.md#audit-repair-plan) |
| [**TESTS-INSTRUCTIONS**](TESTS-INSTRUCTIONS.md) | Local test, coverage, `pyright`, and build verification commands |
| [**VALIDATION_PLAN**](VALIDATION_PLAN.md) | Meta-evaluation, regression checks and [candidate results](VALIDATION_PLAN.md#bf-006-modal-checks) and [development results](VALIDATION_PLAN.md#fireworks-live-verification) |
| [**BETA_FEEDBACK**](BETA_FEEDBACK.md) | Living beta tester issue triage log (`BF-001`–`BF-013`) |
| [**BETA_FEEDBACK_IMPLEMENTATION**](BETA_FEEDBACK_IMPLEMENTATION.md) | Living phased implementation plan (`v0.3.6` → `v0.4.0` → [Next Phases `v0.4.4`–`v0.5.0+`](BETA_FEEDBACK_IMPLEMENTATION.md#next-phases-v044--v050)) |
| [**ROADMAP_1_0**](ROADMAP_1_0.md) | Detailed milestone roadmap, API freeze contract, and production PyPI launch plan (`v0.4.5` → `v1.0.0`) |
| [**MIGRATION_AND_EXTENSIONS**](MIGRATION_AND_EXTENSIONS.md) | `0.4.x → 1.0.0` migration guide, SemVer policy, extension cookbook, and troubleshooting table |

---

## Library Architecture Overview

```mermaid
flowchart LR
    Callers["CLI / Python SDK / pytest Plugin"] --> Config["EvalConfig & ThresholdConfig"]
    Config --> Runner["Runner (run / arun)"]
    Runner --> Adapters["Adapters (static, http, callable)"]
    Runner --> Evaluators["Evaluators (rag, graph, retrieval, text_similarity, generic, ragas)"]
    Evaluators --> Cache["CachingJudgeBackend (FileCache v3)"]
    Cache --> Limiter["TokenBucketRateLimiter (RPM / TPM)"]
    Limiter --> Judges["Judges (LiteLLMJudge, EnsembleJudge, DummyJudge)"]
    Runner --> Outputs["Reporters (MD / HTML / JSON), RunStore (.kalibrag/runs), OpenInference Telemetry"]
```
