# CODEBASE_MAP.md — Repository Inventory

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Current & Planned Layout

```text
kalibrag/
├── .github/
│   └── workflows/
│       └── ci.yml                      # GitHub Actions CI matrix (Python 3.10–3.13, optional extras, sdist/wheel smoke tests)
├── pyproject.toml                      # Package metadata (`kalibrag` v0.3.1), dependencies, optional extras, pytest config
├── constraints.txt                     # Jointly verified optional/dev dependency pins (`pip check` clean)
├── MANIFEST.in                         # Sdist packaging manifest (tests, fixtures, example assets)
├── pyrefly.toml                        # Pyrefly configuration (`.venv/Scripts/python.exe`)
├── pyrightconfig.json                  # Pyright configuration (`kalibrag`, `tests`)
├── config.yaml                         # Default evaluation configuration (`rag`, `retrieval`, `text_similarity`, `dummy` judge)
├── .env.example                        # Sample environment variables for LLM providers and service settings
├── README.md                           # Package overview, quickstart, CLI, Python SDK, and metrics reference
├── CHANGELOG.md                        # Release history (`0.3.1`)
├── LICENSE                             # MIT license
├── examples/
│   └── rag_example/                    # Zero-key quickstart (`config.yaml`, `dataset.jsonl`, `my_adapter.py`, `recorded_judge.py`)
├── kalibrag/                           # Primary library implementation (`v0.3.1`)
│   ├── __init__.py                     # Built-in registration & public exports
│   ├── api.py                          # Python SDK: evaluate(), aevaluate(), compare(), EvaluationResult, ComparisonResult
│   ├── cli.py                          # CLI (`kalibrag`): run, assert, compare, diff, runs, cache (planned: `serve`)
│   ├── py.typed                        # PEP 561 type marker
│   ├── pytest_plugin.py                # Pytest CI helpers: assert_faithful(), assert_rag_quality(), assert_graph_grounded()
│   ├── adapters/
│   │   ├── graphrag_adapters.py        # Universal GraphRAG subgraph & triple adapters (MS GraphRAG, Neo4j, RDF)
│   │   ├── http.py                     # HttpAdapter (sync + async HTTP/REST SUT endpoint adapter)
│   │   ├── python_callable.py          # PythonCallableAdapter (sync + async callable / `module:fn`)
│   │   └── static.py                   # StaticAdapter (precomputed output adapter)
│   ├── contracts/
│   │   ├── adapter.py                  # BaseAdapter & AdapterResponse contracts
│   │   ├── evaluator.py                # BaseEvaluator contract
│   │   ├── judge_backend.py            # BaseJudgeBackend contract
│   │   └── reporter.py                 # BaseReporter contract
│   ├── core/
│   │   ├── cache.py                    # FileCache & CachingJudgeBackend (v2 schema, atomic writes, `store_prompts=False`)
│   │   ├── calibration.py              # Brier score, ECE, PAVA IsotonicCalibrator, split ConformalCalibrator, PPI
│   │   ├── config.py                   # EvalConfig & ThresholdConfig Pydantic models
│   │   ├── dataset.py                  # EvalExample & JSONL/CSV/DataFrame loader
│   │   ├── judge_usage.py              # Provider token/USD judge usage accounting isolated from SUT cost
│   │   ├── rate_limiter.py             # TokenBucketRateLimiter (thread- & coroutine-safe RPM/TPM pacing)
│   │   ├── registry.py                 # Plugin & lazy component registry
│   │   ├── regression.py               # Direction-aware regression detector
│   │   ├── report.py                   # JSON, Markdown, and HTML reporters
│   │   ├── run_store.py                # Local JSON run history persistence
│   │   ├── runner.py                   # Runner (`run()` thread-pool + `arun()` asyncio + per-example error isolation)
│   │   ├── stats.py                    # Percentile & failure-rate statistics
│   │   └── telemetry.py                # OpenInference-compatible JSONL span exporter
│   ├── evaluators/
│   │   ├── generic.py                  # GenericEvaluator (quality, fluency)
│   │   ├── graph.py                    # GraphEvaluator (entity/relation/path/Cypher grounding)
│   │   ├── rag.py                      # RagEvaluator (claim-proof faithfulness, failure diagnostics, Span-F1)
│   │   ├── ragas_backed.py             # Optional RagasEvaluator wrapper
│   │   ├── retrieval.py                # RetrievalEvaluator (precision@k, recall@k, MRR, nDCG@k)
│   │   └── text_similarity.py          # TextSimilarityEvaluator (exact_match, f1, opt-in bleu/rouge_l/bert_score)
│   ├── judges/
│   │   ├── dummy_judge.py              # Deterministic hash pseudo-scorer for offline testing
│   │   ├── ensemble_judge.py           # EnsembleJudge + Cohen's kappa & Krippendorff's alpha
│   │   └── litellm_judge.py            # LiteLLMJudge (retries, JSON salvage, strict/penalized/proportional modes)
│   └── service/                        # (PLANNED) Optional `kalibrag[service]` FastAPI REST & async DB layer
│       ├── app.py                      # (PLANNED) FastAPI factory, CORS, lifespan, static SPA mount
│       ├── settings.py                 # (PLANNED) ServiceSettings (`KALIBRAG_*` env vars)
│       ├── db.py                       # (PLANNED) Async SQLAlchemy engine (SQLite fallback / Supabase Postgres)
│       ├── models.py                   # (PLANNED) ORM tables (projects, api_keys, judge_credentials, datasets, runs, cache)
│       ├── schemas.py                  # (PLANNED) Pydantic request/response contracts
│       ├── crypto.py                   # (PLANNED) Fernet credential encryption & SHA-256 `krg_` API-key hashing
│       ├── auth.py                     # (PLANNED) Bearer token & bootstrap auth dependencies
│       ├── ssrf.py                     # (PLANNED) URL/DNS/IP CIDR validation for HttpAdapter & webhooks
│       ├── credentials.py              # (PLANNED) `os.environ`-free BYOK resolution & config redaction
│       ├── db_cache.py                 # (PLANNED) SQL-backed BaseJudgeBackend cache wrapper
│       ├── job_runner.py               # (PLANNED) In-process asyncio evaluation runner & startup recovery
│       └── routers/                    # (PLANNED) health, meta, projects, datasets, runs
├── web/                                # (PLANNED) React + TypeScript + Vite + Tailwind CSS dashboard UI
├── docs/                               # Canonical tool & service documentation suite
└── tests/                              # Unit, integration, E2E, golden-judge, prompt-integrity, and release tests
```
