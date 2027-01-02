# CODEBASE_MAP.md — Repository Inventory

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Repository Layout

```text
kalibrag/
├── .github/
│   ├── dependabot.yml                  # Weekly pip and github-actions dependency monitoring (tracks ADR-026 Pillow advisory)
│   ├── ISSUE_TEMPLATE/
│   │   ├── beta_feedback.yml           # General-purpose beta test feedback form (`triage`, `beta-feedback`)
│   │   ├── bug_report.yml              # Structured bug report form (version, OS, severity, framework, repro, redacted logs)
│   │   ├── config.yml                  # Disables blank issues; routes security privately & Q&A to Discussions
│   │   ├── docs_or_other.yml           # Documentation, packaging, example, and general non-bug issue form
│   │   ├── feature_request.yml         # Feature request form
│   │   ├── integration_failure.yml     # Framework integration failure form (LangChain/LlamaIndex/Haystack/API)
│   │   ├── metric_disagreement.yml     # Metric scoring/proof disagreement form
│   │   └── performance_issue.yml       # Concurrency, rate-limit, and latency issue form
│   └── workflows/
│       ├── ci.yml                      # GitHub Actions CI matrix (Python 3.10–3.14, optional extras, security/packaging audits)
│       ├── publish.yml                 # PyPI & TestPyPI Trusted Publishing workflow (`workflow_dispatch` manual trigger only)
│       ├── stale-needs-repro.yml       # Auto-warns (7d) and closes (14d) issues labeled `needs-repro`
│       └── testpypi-smoke.yml          # Cross-OS (Ubuntu/Windows/macOS x Python 3.10–3.14) & real-framework TestPyPI smoke matrix
├── SECURITY.md                         # Private vulnerability disclosure policy & public issue redaction rules
├── pyproject.toml                      # Package metadata (`kalibrag 0.7.0`), dependencies, `[audit]`/`[dev]`/`[ragas]`/`[text-metrics]` extras, pytest config
├── constraints.txt                     # Python 3.12 dev, Ragas and text metric constraints
├── requirements-benchmarks.txt         # Separate comparison dependencies
├── MANIFEST.in                         # Sdist packaging manifest (tests, fixtures, example assets)
├── pyrefly.toml                        # Pyrefly configuration (`.venv/Scripts/python.exe`)
├── pyrightconfig.json                  # Pyright configuration (`kalibrag`, `tests`)
├── config.yaml                         # Default KalibRAG evaluation configuration (`rag`, `retrieval`, `text_similarity`, `dummy` judge)
├── .env.example                        # Sample LLM provider credential configuration
├── README.md                           # Package overview, quickstart, CLI, Python SDK, and metrics reference
├── CHANGELOG.md                        # Semantic version release notes
├── LICENSE                             # MIT license
├── examples/
│   ├── fireworks_eval.py               # Live Fireworks evaluation runner
│   ├── prompt250_holdout.py            # Disjoint 8-pair prompt 2.5.0 holdout runner (sdist-included, exits 1 on failure)
│   ├── v070_benchmark_suite.py         # Shadow and calibration runner with input/configuration hashes and ITT failure accounting and offline RAGChecker verification (ADR-024, ADR-025)
│   ├── v070_unseen_holdout.jsonl       # Disjoint 24-row unseen holdout (multi_hop, abstention, temporal)
│   └── rag_example/                    # Zero-key quickstart (`config.yaml`, `dataset.jsonl`, `my_adapter.py`, `recorded_judge.py`)
├── kalibrag/                           # Primary Python library implementation
│   ├── __init__.py                     # Built-in registration & public exports
│   ├── api.py                          # Python SDK: evaluate(), aevaluate(), compare(), EvaluationResult, ComparisonResult
│   ├── cli.py                          # CLI (`kalibrag`): --version, validate, run, assert, compare, diff, runs (list/show/delete), cache, demo
│   ├── demo.py                         # Packaged zero-clone offline demo runner (`RecordedDemoJudge`, `materialize_demo_files`, `run_demo`)
│   ├── data/demo/                      # Wheel-bundled offline demo assets (`config.yaml`, `dataset.jsonl`, `recorded_responses.json`)
│   ├── py.typed                        # PEP 561 type marker
│   ├── pytest_plugin.py                # Pytest CI helpers: assert_* and async aassert_* (faithful, rag_quality, graph_grounded)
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
│   │   ├── cache.py                    # FileCache & CachingJudgeBackend (v3 schema, atomic writes, `store_prompts=False`)
│   │   ├── calibration.py              # Brier score, ECE, PAVA IsotonicCalibrator, split ConformalCalibrator, PPI
│   │   ├── thresholds.py               # Shared run-level threshold decisions
│   │   ├── config.py                   # EvalConfig & ThresholdConfig Pydantic models
│   │   ├── context.py                  # Shared normalize_context() for structured dicts, NodeWithScore, & Document objects
│   │   ├── dataset.py                  # EvalExample & JSONL/CSV/DataFrame loader
│   │   ├── judge_usage.py              # Provider token/USD judge usage accounting isolated from SUT cost
│   │   ├── rate_limiter.py             # TokenBucketRateLimiter (thread- & coroutine-safe RPM/TPM pacing)
│   │   ├── registry.py                 # Plugin & lazy component registry
│   │   ├── regression.py               # Direction-aware regression detector
│   │   ├── report.py                   # JSON, Markdown, and HTML reporters + run info metadata builder
│   │   ├── run_store.py                # Local JSON run history persistence
│   │   ├── runner.py                   # Runner (`run()` thread-pool + `arun()` asyncio + per-example error isolation)
│   │   ├── stats.py                    # Percentile, failure-rate, ROC-AUC, Wilson CI, McNemar, Cohen's kappa, Pearson/Spearman, bootstrap, error taxonomy
│   │   └── telemetry.py                # OpenInference-compatible JSONL span exporter
│   ├── evaluators/
│   │   ├── baseline_harnesses.py       # Thinking-safe DeepEval v1/v2, ZeroShotFaithfulnessAdapter, & OfficialRAGCheckerAdapter
│   │   ├── generic.py                  # GenericEvaluator (quality, fluency)
│   │   ├── graph.py                    # GraphEvaluator (entity/relation/path/Cypher grounding)
│   │   ├── rag.py                      # RagEvaluator (claim-proof faithfulness, failure diagnostics, Span-F1)
│   │   ├── ragas_backed.py             # Optional RagasEvaluator wrapper
│   │   ├── retrieval.py                # RetrievalEvaluator (precision@k, recall@k, MRR, nDCG@k)
│   │   └── text_similarity.py          # TextSimilarityEvaluator (exact_match, f1, opt-in bleu/rouge_l/bert_score)
│   └── judges/
│       ├── dummy_judge.py              # Deterministic hash pseudo-scorer for offline testing
│       ├── ensemble_judge.py           # EnsembleJudge + Cohen's kappa & Krippendorff's alpha
│       └── litellm_judge.py            # LiteLLMJudge (`temperature=0.0`, `8192 -> 16384` thinking escalation, JSON salvage, scoring modes)
├── docs/                               # Canonical Python library documentation suite (including living `BETA_FEEDBACK.md` triage log, `BETA_FEEDBACK_IMPLEMENTATION.md` phased plan, & `ROADMAP_1_0.md` GA roadmap)
└── tests/                              # Unit, integration, metric-correctness, operational-resilience, telemetry-threshold, & release suites (`test_audit_repairs.py`, `test_docs_links.py`, `test_v034_hardening.py`, `test_v035_beta_readiness.py`, `test_v036_telemetry_thresholds.py`, `test_v036_reposage_feedback.py`, `test_v037_beta_feedback.py`, `test_v038_expected_points.py`, `test_v045_audit_repairs.py`, `test_v046_phase9.py`, `test_v050_phase10.py`, `test_v060_pre10.py`, `test_v070_benchmark_bundle.py`, `test_v080_phase_a.py`, `test_v080_fuzz.py`, `test_v080_soak.py`, `test_v080_coverage.py`, `test_integration_reliability.py`, `test_metric_correctness.py`, `test_operational_resilience.py`)
```

## Live verification

[v0.7.0 shadow benchmark results](v070-benchmark-results.json) record the current prompt `2.5.0` Fireworks 6-framework comparison (`RAGBench N=60`, `RGB N=60`, `FRAMES N=50` across `kalibrag`, `zero_shot`, `ragas 0.4.4`, `trulens 2.17.2`, `deepeval 4.3.7`, plus isolated `ragchecker 0.1.9` on `RAGBench N=60`). [v0.7.0 calibration matrix](v070-calibration-results.json) records cloud `deepseek-v4p1-flash` vs. local `Qwen3.5-9B-UD-Q4_K_XL` over [`examples/v070_unseen_holdout.jsonl`](../examples/v070_unseen_holdout.jsonl) and cloud `RAGBench N=60`. [render_benchmark.py](../tools/render_benchmark.py) renders `docs/assets/kalibrag-benchmark.svg` from `v070-benchmark-results.json`. [render_validation.py](../tools/render_validation.py) generates `docs/assets/kalibrag-validation.svg` from the committed live check JSONs including `v070-calibration-results.json`. [render-demo.ps1](../tools/render-demo.ps1) generates the terminal animation using the installed CLI and the bundled recorded example.

[BF-006 cases](bf006-results.json) record the `2.3.0`/`2.3.1` prompt trials. [BF-006 independent 16-pair results](bf006-independent-16pair-results.json) record the prompt `2.4.0` Fireworks evaluation (`32/32` per mode plus 4 user-supplied cases). [v0.4.1 prompt 2.5.0 unseen holdout](v041-prompt250-unseen-results.json) records the disjoint 8-pair Fireworks evaluation (`16/16` per mode; runnable via [`examples/prompt250_holdout.py`](../examples/prompt250_holdout.py)). [Qwen3 4B prompt 2.5.0 results](qwen-250-results.json) record the local Qwen3 4B run on `v0.4.2` (`7/8` single-pass, `8/8` decoupled). [Qwen3 4B prompt 2.4.0 results](qwen-240-results.json) record the TestPyPI `0.4.0rc2` local Qwen3 4B run (`6/8` single-pass, `8/8` decoupled). [RC2 shadow benchmark results](rc2-benchmark-results.json) preserve the archived `0.4.0rc2` (`prompt 2.4.0`) Fireworks comparison.

[examples/fireworks_eval.py](../examples/fireworks_eval.py) runs the opt-in synthetic Fireworks and Ragas checks. [fireworks-results.json](fireworks-results.json) records the development run, including the pre-revision results. [fireworks-rc1-results.json](fireworks-rc1-results.json) contains the separate eight-case candidate evaluation and diagnostic replay.

[BF-005 verification](VALIDATION_PLAN.md#bf-005-follow-up) uses the same script with `--suite evidence`, `--suite halueval` and a loopback-only `--local` option. [Evidence regressions](../tests/test_abstention_evidence.py) cover both evaluator modes, sync and async proofs, false refusals and mixed answers.
