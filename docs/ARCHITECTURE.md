# ARCHITECTURE.md — Python Package Architecture

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Layered Package Boundaries

1. **Contracts (`kalibrag/contracts/`)**: Pure abstract interfaces (`BaseAdapter`, `AdapterResponse`, `BaseEvaluator`, `BaseJudgeBackend`, `BaseReporter`) with zero concrete backend dependencies.
2. **Core Engine (`kalibrag/core/`)**: Config validation, dataset loading, registry, sync/async runner, token-bucket rate limiter, atomic disk cache, run store, threshold/regression engine, statistical calibration, telemetry, and reporters.
3. **Plugins (`kalibrag/adapters/`, `evaluators/`, `judges/`)**: Concrete implementations registered into `kalibrag.core.registry` on import (with lazy `"module:Class"` resolution for optional `ragas`).
4. **Public Entrypoints (`kalibrag/__init__.py`, `api.py`, `cli.py`, `pytest_plugin.py`)**: Ergonomic Python SDK, CLI, and `pytest` CI helpers.

```mermaid
flowchart TB
    subgraph Entrypoints["Public Entrypoints"]
        API["kalibrag.api (evaluate, aevaluate, compare)"]
        CLI["kalibrag.cli (run, assert, validate, compare, diff, runs, cache, demo)"]
        Pytest["kalibrag.pytest_plugin (assert_* / aassert_*)"]
    end

    subgraph Core["kalibrag.core"]
        Config["EvalConfig / ThresholdConfig"]
        Runner["Runner (run / arun)"]
        Reg["Registry"]
        Limiter["TokenBucketRateLimiter"]
        Cache["FileCache / CachingJudgeBackend"]
        Store["RunStore (.kalibrag/runs)"]
        Report["Reporters & build_run_info"]
        Regr["detect_regressions & Thresholds"]
        Stats["stats & calibration (ROC-AUC, Wilson, McNemar, κ, r/ρ, ECE, Brier)"]
    end

    subgraph Implementations["Adapters, Evaluators, & Judges"]
        Adapters["StaticAdapter, HttpAdapter, PythonCallableAdapter"]
        Evaluators["Rag, Graph, Retrieval, TextSimilarity, Generic, Ragas, BaselineHarnesses"]
        Judges["LiteLLMJudge, EnsembleJudge, DummyJudgeBackend"]
    end

    API --> Config --> Runner
    CLI --> Config --> Runner
    CLI --> Store
    Pytest --> Evaluators
    Runner --> Reg --> Adapters & Evaluators & Judges
    Cache --> Limiter --> Judges
    Runner --> Cache & Report & Regr
    API --> Stats & Evaluators
```

---

## 2. Local Disk Layout (`.kalibrag/`)

- `.kalibrag/cache/<sha256>.json`: Schema-v3 atomic judge response cache entries (`schema_version: "v3"`, `cached_at_utc`, `prompt_sha256`, `score`, `proof`, optional `prompt`).
- `.kalibrag/runs/<run_id>.json`: Versioned serialized `EvalResult` snapshots (`schema_version: "1.0"`; legacy `v0.3.x`–`v0.5.0` snapshots load as `"0.x-legacy"`) enabling offline `kalibrag diff` and `kalibrag runs show|delete` without re-running the target system.
