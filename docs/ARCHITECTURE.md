# ARCHITECTURE.md — KalibRAG System Architecture

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Architectural Boundaries & Dependency Rule

`kalibrag` separates its **core evaluation engine** from the **service & web presentation layers**:

- **Core (`kalibrag/contracts`, `core`, `adapters`, `evaluators`, `judges`, `api.py`, `cli.py`)**: Pure Python evaluation library. MUST NEVER import `fastapi`, `sqlalchemy`, or `kalibrag.service`.
- **Service (`kalibrag/service/` — Planned)**: Optional FastAPI application composing `EvalConfig`, `Runner.arun()`, `check_thresholds()`, and `detect_regressions()`. Uses lazy CLI hook (`kalibrag serve`) so core CLI startup stays fast when `[service]` is not installed.
- **Dashboard (`web/` — Planned)**: Standalone React/Vite/Tailwind SPA communicating exclusively with `/api/v1/*` over JSON/HTTP (optionally served statically from `web/dist/` by `kalibrag serve`).

```mermaid
flowchart TB
    subgraph Clients["Clients & Integrations"]
        SPA["React + Vite + Tailwind UI (web/)"]
        CLI["kalibrag CLI / Python SDK"]
        CICD["GitHub Actions / Webhook Caller"]
    end

    subgraph Service["kalibrag.service (Optional FastAPI Layer)"]
        Routers["REST Routers (/api/v1/projects, datasets, runs, meta, health)"]
        Auth["API Key Auth & Bootstrap Middleware"]
        Guard["SSRF & Dynamic-Import Guardrails"]
        Creds["JudgeCredentialResolver (Memory -> Encrypted DB -> Env)"]
        Jobs["ServiceJobRunner (asyncio Semaphore + Recovery)"]
        DBCache["DatabaseJudgeCache (BaseJudgeBackend)"]
    end

    subgraph Core["kalibrag Core Engine (v0.3.1)"]
        Runner["Runner (run / arun)"]
        Eval["Evaluators (rag, graph, retrieval, text_similarity, generic, ragas)"]
        Judge["Judges (LiteLLMJudge, EnsembleJudge, DummyJudge)"]
        DiskCache["FileCache (v2 Atomic JSON)"]
        Gating["Threshold & Regression Engine"]
    end

    subgraph Persistence["Storage"]
        DB["SQLAlchemy Async (SQLite Dev / Supabase Postgres Prod)"]
        LocalFS["Local .kalibrag/ (runs & cache)"]
    end

    SPA --> Routers
    CICD --> Routers
    Routers --> Auth --> Guard --> Jobs
    Routers --> DB
    Jobs --> Creds --> Runner
    Jobs --> DBCache --> Judge
    CLI --> Runner
    Runner --> Eval --> Judge
    Runner --> DiskCache --> LocalFS
    Runner --> Gating
    Jobs --> DB
```

---

## 2. Deployment Topologies

1. **CLI / CI Library Mode**: `pip install kalibrag` — runs locally against `.kalibrag/cache/` and `.kalibrag/runs/` with zero database or server.
2. **Self-Hosted Single-Node Mode**: `pip install "kalibrag[service]"` + `kalibrag serve` — serves FastAPI `/api/v1/*` and prebuilt `web/dist/` static assets over one port (`8000`) backed by SQLite (`.kalibrag/service.db`).
3. **Production / Cloud Mode (Supabase Postgres)**: Containerized FastAPI (`uvicorn`) connected to managed Postgres / Supabase via `KALIBRAG_DATABASE_URL=postgresql+asyncpg://...`, paired with Vite SPA served via CDN or reverse proxy.

---

## 3. Relational Data Model (`kalibrag.service.models`)

```mermaid
erDiagram
    PROJECTS ||--o{ API_KEYS : "authenticates"
    PROJECTS ||--o{ JUDGE_CREDENTIALS : "stores_encrypted"
    PROJECTS ||--o{ DATASETS : "owns"
    PROJECTS ||--o{ EVAL_RUNS : "executes"
    PROJECTS ||--o{ JUDGE_CACHE_ENTRIES : "caches_judgments"
    DATASETS ||--o{ DATASET_EXAMPLES : "contains"
    DATASETS ||--o{ EVAL_RUNS : "evaluated_by"
    EVAL_RUNS ||--o{ EVAL_RUN_ITEMS : "records"

    PROJECTS {
        string id PK
        string name
        string slug UK
        datetime created_at
    }
    API_KEYS {
        string id PK
        string project_id FK
        string name
        string key_prefix
        string key_hash UK
        datetime created_at
        datetime revoked_at
    }
    JUDGE_CREDENTIALS {
        string id PK
        string project_id FK
        string label
        string provider
        string api_base
        string encrypted_api_key
        datetime created_at
    }
    DATASETS {
        string id PK
        string project_id FK
        string name
        int version
        int example_count
        datetime created_at
    }
    DATASET_EXAMPLES {
        string id PK
        string dataset_id FK
        int row_index
        string external_id
        string input_text
        json context_json
        string reference_output
        json metadata_json
    }
    EVAL_RUNS {
        string id PK
        string project_id FK
        string dataset_id FK
        string status
        json config_json
        json aggregate_scores
        json threshold_results
        json judge_usage
        int total_examples
        int completed_examples
        int error_count
        float error_rate
        string error_message
        datetime created_at
        datetime started_at
        datetime finished_at
    }
    EVAL_RUN_ITEMS {
        string id PK
        string run_id FK
        int row_index
        string example_id
        string input_text
        string output_text
        json context_json
        json scores_json
        json metadata_json
        float latency_ms
        string error_message
    }
    JUDGE_CACHE_ENTRIES {
        string cache_key PK
        string project_id FK
        string judge_model
        float score
        json proof_json
        datetime created_at
    }
```
