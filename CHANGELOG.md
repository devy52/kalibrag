# Changelog

All notable changes to `kalibrag` are documented here. The project follows
semantic versioning, with pre-1.0 behavior changes called out explicitly.

## 0.8.0 (2027-01-02, branch `dev/v0.8.0` — unpublished)

> Note: Latest public TestPyPI release remains `0.7.0`. `PROOF_PROMPT_VERSION` remains frozen at `"2.5.0"` (`ADR-017`). `ANSWER_CORRECTNESS_PROMPT_VERSION` promoted to `"2.0.0"` (`ADR-027`).

- **Pillow `13.1.0` & Dependabot (`a48429b`, `c33738c`):** Added `.github/dependabot.yml` (weekly `pip` and `github-actions`). Upgraded `constraints.txt` `pillow==13.0.0` → `pillow==13.1.0`, clearing `CVE-2026-137940` (`ADR-026` superseded; strict `pip-audit` restored in `.github/workflows/ci.yml`).
- **Beta field-audit fixes (`BF-024`–`BF-029`):** Added illustrative 3-band `answer_correctness` cutoff example (`5a261fe`, `BF-024`) and question-grouped ERB calibration (`docs/VALIDATION_PLAN.md`); promoted `ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"` (`3b09c8c`, `BF-025`, `ADR-027`); persisted `metadata["answer_correctness_reasoning"]` (`a48429b`, `BF-026`); added opt-in `verification_retries: int = 0` on incomplete decoupled verification (`a48429b`, `BF-027`); documented Ollama `qwen3.5:9b` `presence_penalty: 0` tip (`a48429b`, `BF-028`); recorded `BF-029` row-by-row `RGB information_integration` audit (`3b09c8c`).
- **Fuzzing, soak & hardening (`03c54f3`):** Added `hypothesis>=6.100` to `[dev]` (`tests/test_v080_fuzz.py`), fixed `UnicodeDecodeError` handling in `FileCache.get_entry()` and strict list-element validation in `to_eval_examples()`/`load_dataset()`, and added `N=2,000` sync/async + cancellation soak tests (`tests/test_v080_soak.py`).
- **Docs, coverage & media sync:** Added `docs/MIGRATION_AND_EXTENSIONS.md`, `tests/test_docs_links.py`, and `tests/test_v080_coverage.py`; bumped to `0.8.0`; regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`.

## 0.7.0 (2026-12-28, TestPyPI beta)

> Note: Published to TestPyPI only (production PyPI deferred until `v1.0.0`). Carries `0.4.4` (yanked on TestPyPI)–`0.6.0`. `PROOF_PROMPT_VERSION` remains frozen at `"2.5.0"` (`ADR-017`). Optional CI tracks `pillow 13.0.0` `CVE-2026-137940` under a time-boxed 30-day exception expiring `2027-01-27` ([ADR-026](docs/DECISIONS.md#adr-026)).

- Isolated RAGChecker merges retain both LiteLLM versions and recompute paired RAGBench metrics by ID. Added [offline verification](docs/TESTS-INSTRUCTIONS.md#shadow-070) and separate instructions for the full Python 3.12 test profile.
- **Reproducible benchmark runner & disjoint 24-row unseen holdout (`3705bb0`):** Added `examples/v070_benchmark_suite.py` (SHA-256 manifest verification, resumable checkpoints, `IsotonicCalibrator` / `ConformalCalibrator` / `ppi_confidence_interval`, `BF-021` stage-latency aggregation, isolated framework merging, `--mode dry-run`), `examples/v070_unseen_holdout.jsonl` (`multi_hop`/`abstention`/`temporal`, 8 each, 4/4 label balance), `MANIFEST.in` entries, and `tests/test_v070_benchmark_bundle.py`.
- **Fresh 6-framework shadow benchmark refresh ([`docs/v070-benchmark-results.json`](docs/v070-benchmark-results.json)):** Reran on `kalibrag 0.7.0` (`max_tokens=8192`, `temperature=0.0`, prompt `2.5.0`, isolated Python `3.12.14` venvs: `litellm 1.80.0` for 5-framework venv, `litellm 1.115.1` for isolated `ragchecker 0.1.9`) across `RAGBench N=60`, `RGB N=60`, and `FRAMES N=50`. Key ITT results: `RAGBench` `kalibrag`/`zero_shot` `68.3%` (`kalibrag` best AUC `0.747`, ECE `0.192`, Brier `0.230`, `8.3%` err) vs `ragas` `60.0%`, `trulens`/`ragchecker` `58.3%`, `deepeval` `36.7%`; `RGB` `kalibrag` `80.0%` (best AUC `0.874`, ECE `0.153`, Brier `0.159`, `negative_rejection` `86.7%`) vs `ragas` `78.3%` (`info_integration` `86.7%` vs `53.3%`), `zero_shot` `75.0%`, `trulens` `65.0%`, `deepeval` `45.0%`; `FRAMES Arm B` `kalibrag`/`zero_shot` `100.0%` vs `trulens` `84.0%`, `ragas` `52.0%`, `deepeval` `40.0%`.
- Fixed ITT error handling, isolated checkpoints by input and judge settings, guarded framework merges and separated CLI output defaults. The 0.7.0 Fireworks rerun used a 16,384-token limit. Holdout `single_pass` 24/24 (100.00% ITT, 0 errors, $0.040812) and `decoupled` 23/24 (95.83% ITT, 1 error, $0.038984). RAGBench `single_pass` 44/60 (73.33% ITT, 2 errors, $0.277311) and `decoupled` 42/60 (70.00% ITT, 1 error, $0.373177). Both local `Qwen3.5-9B-UD-Q4_K_XL` suites (`docs/qwen35-9b-250-results.json` `8/8` both modes; `holdout_24` `23/24` both modes, `max_tokens=2048`, `110.1s` / `100.6s` per doc) were rerun on `0.7.0` with exact token/score parity. See [results](docs/v070-calibration-results.json). All headline `v0.7.0` shadow, calibration, and local Qwen suites now carry `0.7.0` runtime provenance.
- **SVGs, docs & media sync:** Updated `tools/render_benchmark.py` (5-framework `v0.7.0` chart) and `tools/render_validation.py` (`v0.7.0` 24-row holdout rows); regenerated `docs/assets/kalibrag-benchmark.svg`, `docs/assets/kalibrag-validation.svg` (both byte-identical verified in tests), and `docs/assets/kalibrag-demo.gif`; synced `README.md`, `docs/ROADMAP_1_0.md`, `docs/CODEBASE_MAP.md`, `docs/VALIDATION_PLAN.md`, and `docs/TASKS.md`.

## 0.6.0 (2026-12-27, unreleased local on `dev/v0.6.0`)

> Note: Public TestPyPI remains on `0.4.3` (`0.4.4` yanked; `0.4.5`, `0.4.6`, `0.5.0`, and `0.6.0` local-only on `dev/v0.6.0` pending release approval). `PROOF_PROMPT_VERSION` remains `"2.5.0"`.

- **Zero-clone `kalibrag demo` (`BF-014`, `8613c82`, [`ADR-022`](docs/DECISIONS.md)):** Bundled the 5-row zero-key offline demo (`config.yaml`, `dataset.jsonl`, `recorded_responses.json`) under `kalibrag/data/demo/` via `[tool.setuptools.package-data]` and `MANIFEST.in`; added `kalibrag/demo.py` (`RecordedDemoJudge`, `materialize_demo_files()`, `run_demo()` using `importlib.resources`), `kalibrag demo [--dir <path>] [--keep] [--overwrite]` in `kalibrag/cli.py`, and outside-checkout `kalibrag demo` verification in `.github/workflows/testpypi-smoke.yml`.
- **Standalone `build_normalized_context` metadata guard (`6ae59e5`):** Added `prepare_shared_eval_inputs()` (exported in `kalibrag.__all__`) returning `(shared_ctx, safe_meta)` with a shallow metadata copy and `include_graph_facts_in_prompt = False` to prevent graph-fact re-injection in standalone `RagEvaluator` calls without mutating caller metadata; updated `build_normalized_context()` docstring and reused `prepare_shared_eval_inputs()` in `kalibrag.compare()`.
- **Pre-`1.0` config, schema & deprecation audit (`6d369a6`, [`ADR-023`](docs/DECISIONS.md)):** Added `RUN_STORE_SCHEMA_VERSION = "1.0"` (`"schema_version": "1.0"`) to `RunStore.save()` with legacy `v0.3.x`–`v0.5.0` read compatibility (`"0.x-legacy"`) and corrupt-payload validation (`ValueError`); added self-describing `"schema_version": "v3"` to `FileCache.set()` (`cache_key()` unchanged); generalized `EvalConfig` bool-rejection validator to cover both `repeats` and `max_concurrency`; displayed `Schema` in `kalibrag runs show`; recorded final pre-`1.0` persistence and CLI exit-code contracts in `docs/ONTOLOGY.md` and `docs/ARCHITECTURE.md`.
- **Docs & media sync:** Updated `README.md`, `docs/ROADMAP_1_0.md`, `docs/CODEBASE_MAP.md`, `docs/VALIDATION_PLAN.md`, `docs/TASKS.md`, `tools/render_validation.py`, and `tools/render-demo.ps1` (`960×540`); regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`.

## 0.5.0 (2026-12-26, unreleased local on `dev/v0.5.0`)

> Note: Public TestPyPI remains on `0.4.3` (`0.4.4` yanked; `0.4.5`, `0.4.6`, and `0.5.0` local-only on `dev/v0.5.0` pending release approval). `PROOF_PROMPT_VERSION` remains `"2.5.0"`.

- **Variance-aware regression diffing (`BF-007`, `e62ee50`, [`ADR-019`](docs/DECISIONS.md)):** Added opt-in `repeats: int = 1` (`EvalConfig`, `evaluate()`, `aevaluate()`, CLI `--repeats`; rejects `bool`/`< 1`; bypasses judge cache when `> 1`), `_aggregate_repeat_rows()` / `repeat_stats` (excluded from auto-ID), `EvalResult.repeat_summary` (persisted in `RunStore` and `EvaluationResult.to_dict()`), `classify_regressions()` (`regressions` vs. `within_noise`), `noise_tolerance`/`use_repeat_variance`/`variance_multiplier` on `detect_regressions()` (never suppresses `example_error` or finite→`NaN`), `summarize_metric_significance()` (reusing `paired_bootstrap_test()` as `B - A`), and CLI `--noise-tolerance` / `--bootstrap` (`95%% CI`) on `diff` and `compare`.
- **Advisory temporal contradiction breakdown (`BF-009`, `64ab097`, [`ADR-020`](docs/DECISIONS.md)):** Added `classify_contradiction_claims()` in `kalibrag/evaluators/rag.py` splitting `CONTRADICTED` claims into `stale_context_conflict` vs. `direct_fabrication_or_conflict` (`stale_contradiction_rate`, `direct_contradiction_rate`) from optional temporal `context_metadata` and `reference_date`, surfaced in `rag_diagnostics` and `MarkdownReporter` (only when stale conflicts occur). Primary `CONTRADICTED` verdicts and `contradiction_rate` are unchanged. Live `Qwen3.5-9B` 3-case temporal holdout verified `3/3` diagnostic causes and noted that when mixed superseded + active chunks appear unlabelled in context, the judge can cite the superseded chunk against the current answer (`current-policy`).
- **GraphRAG entity-bridging hop coverage (`BF-010`, `32a13c5`, [`ADR-021`](docs/DECISIONS.md)):** Added deterministic `compute_bridge_hop_coverage(retrieved_edges, gold_paths)` (exported in `kalibrag.__all__`) and `"bridge_hop_coverage"` in `GraphEvaluator.ALL_METRICS`, checking both undirected edges around every intermediate node `e_1..e_{k-1}` on paths with `len >= 3` (returning `None` / omitted otherwise).
- **Docs & media sync:** Struck off `BF-007`, `BF-009`, `BF-010` in `docs/BETA_FEEDBACK.md` and `docs/BETA_FEEDBACK_IMPLEMENTATION.md`; updated `README.md`, `docs/ONTOLOGY.md`, `docs/TRD.md`, `docs/ROADMAP_1_0.md`, `docs/CODEBASE_MAP.md`, `docs/VALIDATION_PLAN.md`, `docs/TASKS.md`, and regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`.

## 0.4.6 (2026-12-26, unreleased local on `dev/v0.4.6`)

> Note: Public TestPyPI remains on `0.4.3` (`0.4.4` yanked; `0.4.5` & `0.4.6` local-only on `dev/v0.4.6` pending release approval).

- **Per-stage judge wall-clock latency (`BF-021`, `7602b51`):** Added `judge_stage_scope()` and additive `judge_latency` telemetry (kept separate from `judge_usage` keys and SUT `latency_ms`) across `judge_usage.py`, `litellm_judge.py`, `rag.py` (`extraction`/`verification`/`faithfulness_fallback`/`faithfulness`/`context_precision`/`context_recall`/`answer_relevancy`/`answer_correctness`), `runner.py`, `dataset.py` (excluded from auto-ID), `api.py`, `run_store.py`, `report.py` (`MarkdownReporter` summary + per-example, `HTMLReporter`), and `cli.py` (`cmd_run`). Live `Qwen3.5-9B-UD-Q4_K_XL` check (CPU, 2 docs): `single_pass` total `192,298.3ms` (`mean 96,149.2ms/doc`) vs. `decoupled` total `179,095.9ms` (`mean 89,548.0ms/doc`, `extraction` mean `20,053.0ms`, `verification` mean `69,495.0ms`).
- **GitHub Actions Node 24 & Python `3.14` CI (`6ca2741`):** Upgraded `actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, and `actions/stale@v11` (all confirmed `using: node24`), added Python `3.14` to `ci.yml` and `testpypi-smoke.yml`, and added `"Programming Language :: Python :: 3.14"` to `pyproject.toml`.
- **Phase 9 dependency, optional-profile & upgrade checks (`15c7b4a`):** Constrained Python `3.12.14` `.[dev,ragas,text-metrics]` passed `uv pip check` (`133` pkgs) and **`538 passed, 0 skipped`**; core `pip-audit -r requirements.txt` clean (`0` advisories); optional `pip-audit` surfaced 1 unfixed upstream transitive advisory (`ragas 0.4.4 -> pillow 13.0.0`, `CVE-2026-137940`, not invoked by `kalibrag`). Verified `ragchecker==0.1.9`/`refchecker==0.2.17` (`transformers<5`) conflicts with `bert-score==0.3.13` (`transformers==5.27.1`) while `trulens==2.17.2` resolves cleanly (dry-run only). Outside-checkout `0.4.3 → dev/v0.4.6` upgrade kept `RunStore` snapshots compatible and produced a clean one-time `FileCache` miss from Wave 2's canonical-JSON `cache_key` (`3b23e4e`).
- **Guardrails & docs/media sync:** Added Organic SemVer Versioning Rule (`e8bd164`) and Versioned Development Branch Rule (`7602b51`) to `docs/GUARDRAILS.md` and `docs/ROADMAP_1_0.md`; updated `README.md`, living docs, `docs/assets/kalibrag-validation.svg`, and `docs/assets/kalibrag-demo.gif`.

## 0.4.5 (2026-12-25, unreleased local on `dev/v0.4.5`)

> Note: `0.4.4` was yanked on TestPyPI so public installs remain on `0.4.3` until `0.4.5` is approved for publish. `0.4.5` carries both the `0.4.4` fixes below and the `0.4.5` DX/fixture additions.

- **Zero-key demo with flagged contradiction & abstention (`BF-015`, `examples/rag_example/`, `tests/fixtures/golden_judge_responses.json`, `tests/test_rag_example_recorded.py`):** Expanded from 3 all-faithful rows to 5 rows (3 faithful + 1 contradicted clearance-return row `0.0` + 1 honest abstention `1.0`, `evidence_quote: null`), yielding `faithfulness: 0.800`, `context_precision: 0.800`, `answer_relevancy: 1.000`.
- **Per-bucket `salvaged_from_truncated_json` breakdown (`BF-022`, `kalibrag/core/report.py`, `tests/test_v037_beta_feedback.py`):** Appended pass/fail outcome counts and optional metadata slice counts (`bucket`/`slice`/`arm`/`dataset`/`subset`/`category`) to the `Recovered proofs (truncated JSON)` summary line in `report.md`.
- **Multi-hop & cross-language regression fixtures (`BF-019`, `BF-023`, `tests/test_metric_correctness.py`):** Added offline tests for 2-hop cross-chunk claim grounding (`BF-019`) and bidirectional EN↔HI paraphrase grounding + labels-only heuristic warning (`BF-023`).
- **Adapter recipes (`BF-016`, `README.md`):** Added concise LangChain LCEL and LlamaIndex `callable` adapter recipes returning `(answer, contexts)`.
- **Local `Qwen3.5-9B` default model check (`docs/qwen35-9b-250-results.json`):** Prompt `2.5.0` (8 cases, `llama.cpp b13559` CPU, `--reasoning off`, `temperature=0.0`): **`8/8`** checks & **`8/8`** exact intended verdicts in both `single_pass` (`8` calls, `12,541` total tokens) and `decoupled` (`16` calls, `7,905` total tokens).
- **SonarCloud fixes (`54e83d3`):** Addressed 7 real findings across `litellm_judge.py`, `baseline_harnesses.py`, `test_config.py`, `test_judges.py`, and SHA-pinned `pypa/gh-action-pypi-publish` in `publish.yml`.
- **Full-package audit repairs (Waves 1–4, `tests/test_v045_audit_repairs.py`):**
  - *Wave 1 (`78ba510`)*: `python_callable.py` (2/3-tuple unpacking, smart `pass_metadata`), `context.py` (`str` / sequence coercion), `dataset.py` (NaN/blank handling, preserve DF validation errors), `http.py` (`GET`/`HEAD` query params, strict `timeout`), `static.py` (`str` coercion).
  - *Wave 2 (`3b23e4e`)*: `litellm_judge.py` (inline unclosed `<think>` stripping/escalation, malformed complete `"claims"` JSON fail-closed, compound meta-abstention check, empty `{"claims": []}`, shared secret redaction, pricing/format helpers), `cache.py` (JSON `cache_key`, `isfinite`/valid proof checks), `rate_limiter.py` (coupled `peek_wait`/`commit` without double-counting wait), `ensemble_judge.py` (empty `models=[]`, salvage propagation, duplicate pair labels, skip Stage-1 extraction history).
  - *Wave 3 (`7005de3`)*: `rag.py` (recursive salvage check, int `claim_id`, custom-judge calibration, empty guards, case-insensitive `_modal_review`), `retrieval.py` (`k` validation, graded `relevance_scores`, `[:k]` before dedup, `meta_ids` precedence), `graph.py` (tightened `REFUSAL_MARKERS`, `0`-indexed IDs, dict `gold_relations`, comment-stripping Cypher check, no `community_coherence` self-comparison while keeping `context=None` prompt support), `graphrag_adapters.py`, `text_similarity.py`, `generic.py`, `ragas_backed.py`, `baseline_harnesses.py` & `api.py` (`openai/` prefix stripping).
  - *Wave 4*: `calibration.py`, `stats.py`, `runner.py` (safe cost/token parsing, `arun` task cancellation on `on_error="raise"`), `telemetry.py` (`thresholds` priority, `_sanitize_json`, `allow_nan=False`), `run_store.py` (shared secret redaction), `report.py` (`"abstained"` neutral, `ThresholdConfig` summaries, fractional `max_failure_rate`, empty `matched_text`, `error_gate_failure`), `regression.py` (`id=0`, finite→`NaN`), `cli.py` (isolated `config_a`/`config_b` module eviction, `compare --cache --isolated`, exit `3` on error gate), `api.py` (`run_id` implies `save_run=True`), `registry.py`, and `pytest_plugin.py` (`normalize_context`, `metadata`, fail-closed when neither `faithfulness` nor `answer_relevancy` is requested).
- **Docs & media sync:** Updated `README.md`, `docs/VALIDATION_PLAN.md`, `docs/BETA_FEEDBACK.md`, `docs/BETA_FEEDBACK_IMPLEMENTATION.md`, `docs/CODEBASE_MAP.md`, `docs/TASKS.md`, and regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`.

## 0.4.4 (2026-12-25, yanked on TestPyPI — included in `0.4.5`)

- **Expected-point coverage validation (`A23`, `A24`, `BF-017`, `kalibrag/core/report.py`, `tests/test_v038_expected_points.py`):**
  - Always resolve proof references when `claim` or `claim_id` is supplied, even when `excerpt` is `None` (`A23`: empty-proof ghost refs now report `missing_proof_claim` while real proof-only claims remain `hallucinated_in_proof`).
  - Cross-check explicit `verdict` against uniquely matched proof verdict (`verdict_conflict` instead of masking `CONTRADICTED` with stale `SUPPORTED`, `A24`/`BF-017`).
  - Detect reused `claim_id` with mismatched `claim` text (`claim_text_mismatch`), stale `excerpt` absent from answer (`stale_excerpt`), and optional `proof_id` / `proof_sha256` snapshot mismatches (`stale_proof_ref`).
- **Heuristic matching warning (`BF-018`, `kalibrag/core/report.py`, `README.md`):** Emit a callout below the `Expected-point coverage` table whenever labels-only `expected_points` token matching is used; document the `6/15` short-ID / `5/15` sentence mismatch observation vs `15/15` with `expected_point_checks`.
- **Holdout runner exit code & sdist (`A25`, `examples/prompt250_holdout.py`, `MANIFEST.in`):** Return exit code `1` when any live holdout row fails (still writing JSON) and include `examples/prompt250_holdout.py` in source distributions.
- **Docs & media sync (`BF-014`, `BF-020`):** Added explicit `git clone` step before `examples/rag_example/config.yaml` in `README.md`, clarified shadow-benchmark judge model/temperature/framework defaults and reasoning-token truncation rates (`28.3%` `deepeval`, `10.0%` `ragas`, `1.7%` `kalibrag` on RAGBench), bumped README install/upgrade sections to `0.4.4`, and regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`.

## 0.4.3 (2026-12-21, TestPyPI beta)

- **Fix false `covered` status in `MarkdownReporter` `expected_point_checks` (`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`):**
  - Prefer exact `claim_id` lookup when supplied, otherwise require a unique case-insensitive claim text match against `faithfulness_proof["claims"]`.
  - Report explicit diagnostic statuses instead of silently rendering `covered` (all counted as gaps by `_row_has_perfect_faithfulness_with_gap()`): `missing_proof_claim` (no matching proof claim), `ambiguous_proof_claim` (duplicate identical-text proof claims regardless of list order), and `invalid_verdict` (unrecognized verdict string).
- **Reproducible `2.5.0` holdout fixture (`examples/prompt250_holdout.py`):** Committed the runnable 8-pair disjoint holdout script matching `docs/v041-prompt250-unseen-results.json`.
- **Docs, CI & media sync:** Updated `README.md` (TestPyPI-first install, current `Prompt 2.5.0` table leading `Live checks`, accurate Qwen `7/8` checks / `6/8` exact verdicts vs `8/8` decoupled, updated `Status`), regenerated `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif` for `0.4.3`, updated `docs/VALIDATION_PLAN.md` with release-evidence matrix and `modal_usage` clarification, renamed `publish.yml` test step to `"Run core/text-metrics/audit test suite"`, and added asset/README refresh to the Per-Version Bump Checklist.

## 0.4.2 (2026-12-21, TestPyPI beta)

- **Beta feedback & `expected_point_checks` bugfix (`BF-012`, `kalibrag/core/report.py`, `tests/test_v038_expected_points.py`):** Recorded `@nootxlm`'s external `0.4.0` replay (`HF Discuss #193807/10`) in `docs/BETA_FEEDBACK.md`, added `test_nootxlm_omission_four_shape_markdown_table` (4 distinct statuses on `MarkdownReporter`), and fixed `report.py` so `expected_point_checks` entries that supply `claim` without repeating `verdict` inherit the matching claim's verdict from `faithfulness_proof["claims"]` instead of silently showing `covered` on `CONTRADICTED`/`UNGROUNDED` claims.
- **Security & packaging audit (Phase 8):** Verified `pip-audit -r requirements.txt` (`No known vulnerabilities found`) and `bandit -r kalibrag -ll -ii` (`0` Medium/High, `6` Low).
- **Beta distribution policy:** Updated `README.md`, `docs/TASKS.md`, and `docs/BETA_FEEDBACK_IMPLEMENTATION.md` to reflect **TestPyPI-only while in beta** (production PyPI deferred until exiting beta).

## 0.4.1 (2026-12-21, TestPyPI beta)

- **Prompt `2.5.0` (`single_pass` verdict-boundary clarity, [`ADR-018`](docs/DECISIONS.md#adr-018)):** Clarified `_PROOF_FAITHFULNESS_PROMPT` Instruction 2 (`CONTRADICTED`) with two general rules (no benchmark or probe leakage): explicit possibility/permission (`may`/`might`/`could`) vs certainty (`will`) and recommendation (`should`) vs obligation (`must`) on the same action, and unconditional/automatic bypass of a stated prerequisite/condition/approval rule ⇒ `CONTRADICTED` (not `UNGROUNDED`).
- **Unseen holdout validation (`docs/v041-prompt250-unseen-results.json`, Fireworks `deepseek-v4p1-flash`, `temperature=0.0`, uncached):** Disjoint 8-pair (16-example) suite passed **`16/16`** in `single_pass` (`48` calls, `$0.0185`) and **`16/16`** in `decoupled` (`64` calls, `$0.0327`), with `_modal_review()` firing on `3/8` swaps.
- **Remaining:** Local Qwen3 4B re-run on prompt `2.5.0` remains pending (no loopback LLM server running during release); keep recommending `decoupled` for local 4B judges until verified. Expect fresh cache entries due to `PROOF_PROMPT_VERSION = "2.5.0"`.
  - *Follow-up (2026-12-21, `089f33f`):* Local Qwen3 4B rerun completed ([`docs/qwen-250-results.json`](docs/qwen-250-results.json)): `single_pass` **`7/8`** recorded checks / **`6/8`** exact intended verdicts, `decoupled` **`8/8`** / **`8/8`**.

## 0.4.0 (2026-12-21)

Stable release prepared from the verified `0.4.0rc2` codebase (`PROOF_PROMPT_VERSION = "2.4.0"`, zero evaluator or prompt changes from RC2). See `0.4.0rc2` and `0.4.0rc1` below for full pre-release notes.

### Mode Guidance & Known Limitations ([ADR-017](docs/DECISIONS.md#adr-017))

- `extraction_mode="single_pass"` (prompt `2.4.0`) remains the default for cost and latency (one judge call per example).
- Recommend `evaluator_config: {extraction_mode: decoupled}` for local 4B judges and accuracy-sensitive evaluations (`8/8` vs `6/8` on local `Qwen3-4B-Instruct-2507-Q4_K_M`, `docs/qwen-240-results.json`).
- **Known `single_pass` limitations on local Qwen3 4B:**
  1. Accepted `"will"` for `"might"` (`1.0` / `SUPPORTED`) on `new_strengthening`.
  2. Returned `UNGROUNDED` instead of `CONTRADICTED` on the manager-approval bypass probe (faithfulness score was still `0.0`).
- Targeted prompt improvements and broader independent testing are scheduled for `v0.4.1` (avoiding overfitting `2.4.0` to the same observed probes).

### Upgrade Summary from `0.3.9`

- Cache schema bumped to `v3` (older cache entries ignored; expect cold caches on first run).
- Decoupled claim verification enforces one matching verdict per locked claim; incomplete verification follows `on_error`.
- Empty retrieval with known relevant documents scores zero precision and NDCG; missing ground truth stays unscored.
- Generated comparison IDs exclude cost, latency, token counts, judge usage, and positional context metadata; assign explicit stable `id` values for diffs.
- Empty datasets, empty track lists, unequal column lengths, invalid RAG extraction modes, and invalid threshold parameters now fail validation.
- Standalone abstentions clear `evidence_quote` while keeping incidental retrieved text in `context_quote` (`BF-005`).
- Prompt `2.4.0` aligns single-pass and decoupled prompts on altered modals/obligations, shifted deadlines/boundaries, and dropped/bypassed conditions/approvals, and extends `_modal_review()` to single-token deadline swaps (`BF-006`).
- RAGChecker/RefChecker remains excluded from development and benchmark installs pending compatible upstream dependencies.

### Provenance & Verification

- **TestPyPI `0.4.0rc2` publish:** [`50759065194`](https://github.com/devy52/kalibrag/actions/runs/50759065194) (`success`).
- **12-cell cross-OS × Python 3.10–3.13 + real-framework smoke matrix:** [`50759553362`](https://github.com/devy52/kalibrag/actions/runs/50759553362) (`13/13` passed).
- **Published `0.4.0rc2` wheel tests (Windows Python 3.12.14):** `504 passed, 0 skipped`.
- **RC2 shadow benchmarks (`docs/rc2-benchmark-results.json`, `deepseek-v4p1-flash`, `temperature=0.0`):** `RAGBench N=60` (`75.0%` ITT acc vs `ragas 0.4.4` `58.3%`, `deepeval 4.3.7` `33.3%`), `RGB N=60` (`80.0%` vs `76.7%`, `48.3%`), `FRAMES Arm B N=25` (`100.0%` vs `52.0%`, `44.0%`).
- **Independent 16-pair unseen BF-006 (`docs/bf006-independent-16pair-results.json`, Fireworks):** `32/32` per mode (`+ 4/4` user-supplied cases).
- **External beta items:** `@nickzoomer`'s verbatim 16-pair set, `@nootxlm`'s `test_omission.py`, and external contributor confirmation remain deferred; `BF-007`, `BF-009`, and `BF-010` remain deferred post-`v0.4.0`.

## 0.4.0rc2 (2026-12-21, local candidate)

- Reran frozen cross-framework shadow benchmarks (`RAGBench N=60`, `RGB N=60`, `FRAMES N=50`) on `0.4.0rc2` (`prompt 2.4.0`) against Fireworks `deepseek-v4p1-flash` (`temperature=0.0`) with isolated Python 3.12 `ragas 0.4.4` and `deepeval 4.3.7` (`docs/rc2-benchmark-results.json`), added `tools/render_benchmark.py` to regenerate `docs/assets/kalibrag-benchmark.svg`, and replaced the archived `v0.3.4` benchmark table in `README.md` (`Pooled-1800` and `Core-700` remain clearly marked as archived).
- BF-006 prompt `2.4.0` aligns single-pass and decoupled prompts on altered modals/obligations, shifted deadlines/boundaries, and dropped/bypassed conditions/approvals, and extends `_modal_review()` to single-token deadline preposition swaps (`"Deadline check:"`, case-insensitive). Independent 16-pair unseen Fireworks validation (`deepseek-v4p1-flash`, `temperature=0.0`) passed `32/32` per mode (`16/16` swaps `CONTRADICTED`, `16/16` faithful controls `1.0`, `_modal_review()` fired on `3/16` swaps) plus `4/4` user-supplied cases (`docs/bf006-independent-16pair-results.json`).
- Audited `README.md` examples, dataset metadata keys (`expected_points`, `expected_point_checks`), config table (`cache_dir`, `runs_dir`, `evaluator_config.extraction_mode`, dict `metrics`), and `track: rag` decoupled-mode note; removed stale `dist/kalibrag-0.4.0rc1*` artifacts.
- BF-006 adds a targeted modal comparison in prompt 2.3.1. Both modes call attention to a single changed modal in otherwise matching wording. The judge still chooses the verdict. Rerun affected baselines.
- The README now shows the recorded example, separate live controls and archived cross-framework measurements. The chart and CLI animation have reproducible renderers in `tools/`.

- BF-005 clears `evidence_quote` on recognized standalone abstentions. A retrieved snippet remains available in `context_quote` for inspection. False refusals marked `CONTRADICTED` retain their conflicting evidence. Scores, verdicts and judge prompts are unchanged.
- The [live validation script](examples/fireworks_eval.py) now supports a local Qwen server, focused evidence checks and a pinned HaluEval sample.

## 0.4.0rc1 (2026-12-20, local candidate)

### Upgrade considerations

Cache v3 ignores prior entries. Expect fresh calls. Incomplete decoupled verdicts now trigger the configured error policy. Empty datasets and track lists are rejected. Empty retrieval with known positives earns zero credit. Rerun comparisons with explicit IDs if volatile metadata affected automatic IDs. RAGChecker is excluded from both development and benchmark installs pending compatible upstream dependencies.

### Changes

- Update single-pass proof prompt to 2.2.0. Separate unanswered parts from unsupported assertions and request one explicit abstention record. Add opt-in Fireworks checks with Ragas controls.
- Validate threshold pairs before formatting report labels. Missing or null failure-rate bounds now raise the same validation error as configuration loading. Labels use normalized numeric values.
- Enforce complete decoupled verdicts, retain claims with extra score fields, and move to cache schema v3. Expect cold caches on upgrade.
- Share threshold logic across runner and reports. Validate inputs and finite bounds, align pytest assertions, preserve zero percentiles and show missing scores.
- Correct stale retrieval metadata, empty retrieval, numeric grades, blank graph paths, nested binary labels and zero F1.
- Detect new example errors and duplicate comparison IDs. Report lost coverage and skipped frameworks. Store effective ensemble settings. Rerun baselines if measurement metadata affected generated IDs.
- Refresh the constrained Python 3.12 profile. Move DeepEval to requirements-benchmarks.txt and omit RAGChecker pending upstream dependency changes. Run Ruff and audit the optional profile in CI.

### Verification scope

The ten examples used to revise the prompt are development controls. Eight additional Fireworks cases produced eight correct score decisions in each KalibRAG mode. The decoupled proof check failed on one unrelated-context abstention. A local 4B model and external beta validation remain outstanding.

## 0.3.9 (2026-12-20)

### Added

- **Redacted `judge_config` in `RunStore` Header — `BF-008` (`kalibrag/core/run_store.py`, `tests/test_run_store.py`)**: Persisted sanitized `judge_config` (including effective `temperature`, `max_tokens`, `faithfulness_mode`, and `extraction_mode`) in `RunStore.save()` top-level JSON snapshots while recursively redacting sensitive keys (`_SENSITIVE_FINGERPRINT_KEYS` plus `key`, `secret`, `token`, `password`, `auth`, `header` substrings, preserving `max_tokens`, `max_completion_tokens`, and `tokens_per_minute`).

### Verification

- `pytest -q`: `427 passed, 6 skipped in 22.55s`; `pyright`: `0 errors, 0 warnings, 0 informations`.
- All 10/10 in-scope beta feedback items (`BF-001`–`BF-006`, `BF-008`, `BF-011`–`BF-013`) are implemented and verified offline locally; `BF-007`, `BF-009`, and `BF-010` are deferred post-`v0.4.0`.
- `ruff` and `bandit` were not installed in local `.venv`; TestPyPI package not yet published (git tag only).

## 0.3.8 (2026-12-20)

### Added

- **External Expected-Points Coverage Table — `BF-011`, `BF-013` (`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`)**: Added optional `metadata["expected_points"]` and `metadata["expected_point_checks"]` rendering in `MarkdownReporter` (`**Expected-point coverage** *(external to judge prompt & score)*`) classifying each point into `covered`, `omitted_from_answer`, `dropped_by_judge`, `failed_in_proof`, or `hallucinated_in_proof` (`G4`), plus an aggregate header count for `1.0` faithfulness rows with gaps. Zero changes to `kalibrag/evaluators/rag.py` — guaranteed outside judge prompts and scores.

### Fixed

- **Dynamic Version Test Assertion (`tests/test_evaluators_and_adapters.py`)**: Replaced hardcoded `kalibrag.__version__ == "0.3.6"` with a dynamic check against `pyproject.toml`.

### Verification

- `pytest -q`: `426 passed, 6 skipped in 13.76s`; `pyright`: `0 errors, 0 warnings, 0 informations`.
- `ruff` and `bandit` were not installed in the local `.venv` at tag time; TestPyPI package not yet published (git tag only).

## 0.3.7 (2026-12-20)

### Fixed

- **Threshold & Telemetry Consistency (`kalibrag/core/runner.py`, `telemetry.py`, `report.py`)**: Explicitly rejected `NaN`, `±inf`, and `bool` scores in `EvalResult.failed_thresholds()`, `evaluate_thresholds_for_row()`, `evaluate_row_diagnostics()`, and `_evaluate_threshold_summary()`. Aligned missing-score handling so `worst_case_min` / `worst_case_max` fail at both row (`eval.passed`) and run (`eval.run_passed` / `failed_thresholds()`) scope when any example lacks the metric.
- **Truncated-JSON Recovery Visibility — `BF-001` (`kalibrag/core/report.py`)**: Surfaced `salvaged_from_truncated_json` warnings (`"Recovered from incomplete JSON"` and `"{N} claim(s) available for inspection"`, without an implied denominator) next to affected rows and reported aggregate recovered-proof counts in both `MarkdownReporter` and `HTMLReporter`.
- **Abstention `evidence_quote` Sanitization — `BF-005` (`kalibrag/evaluators/rag.py`)**: Prompt bumped to `PROOF_PROMPT_VERSION = "2.1.0"` forbidding quoting the candidate `Answer` in `evidence_quote`; added `_sanitize_abstention_evidence_quotes()` to clear non-context quotes to `None` while preserving the original text in `answer_span`.
- **`CONTRADICTED` vs. `UNGROUNDED` Verdict Rules — `BF-002` (`kalibrag/evaluators/rag.py`)**: Tightened `_PROOF_FAITHFULNESS_PROMPT` using generic, non-benchmark phrasing covering polarity negation, wrong numbers/dates/versions/entities, and mutually exclusive rules while keeping absent/missing evidence strictly `UNGROUNDED` (`evidence_quote: null`).

### Added

- **Opt-In Decoupled Claim Extraction & Advisory Qualifier Diagnostics — `BF-003`, `BF-004`, `BF-006` (`kalibrag/evaluators/rag.py`, `ADR-011`)**: Added `extraction_mode: "single_pass" | "decoupled"` (default `"single_pass"`, passed via `evaluator_config`) where Stage 1 extracts claims from `answer` + `question` only (zero `context` in prompt) and Stage 2 verifies locked claims against `context` (with `single_pass` fallback if Stage 1 returns 0 claims). Added zero-cost advisory `detect_qualifier_warnings()` (`dropped_condition`, `modality_shift`, `boundary_shift`) and `detect_answer_grounding_warnings()` (`possible_context_leakage`).
- **Beta Feedback Regression Suite — `BF-001`–`BF-006`, `BF-012` (`tests/test_v037_beta_feedback.py`, `tests/test_prompt_integrity.py`)**: Added two-cut-point truncated-JSON tests, abstention quote-sanitization tests (sync + async), `CONTRADICTED` vs `G3` tests, decoupled Stage 1 context-isolation & parity tests, qualifier-swap & faithful-control tests, the 4-shape (+ truncated Row 2a) failure-separation matrix, and beta-fixture anti-leakage checks.

### Verification

- `pytest -q`: `423 passed, 6 skipped in 12.71s`; `pyright`: `0 errors, 0 warnings, 0 informations`.
- `ruff` and `bandit` were not installed in the local `.venv` at tag time; TestPyPI package not yet published (git tag only).

## 0.3.6 (2026-12-14)

### Fixed

- **Threshold-Driven OpenInference Telemetry (`kalibrag/core/runner.py`, `telemetry.py`)**: Separated per-example hard bounds (`worst_case_min`, `worst_case_max` -> `eval.passed`, `eval.threshold_failures`) from aggregate run gates (`min`, `max`, `tail_min`, `tail_max`, `max_failure_rate` -> `eval.run_passed`, `eval.run_threshold_failures`), surfaced `failure_below` only as advisory `eval.row_diagnostics`, and omitted `eval.passed` when no per-example bound is configured (`ADR-009`).
- **Context & HTTP Adapter Compatibility (`kalibrag/core/context.py`, `kalibrag/adapters/http.py`)**: Added `"excerpt"` and `"snippet"` to `_TEXT_FIELDS` plus `extra_text_fields` in `normalize_context()`; added `output_key` sequence support (e.g. `["text", "reason", "question"]`), multi-key `context_key` sequence support (e.g. `["citations", "similar"]`), `context_text_key`, and `trust_env=False` (`ProxyHandler({})` bypass) in `HttpAdapter`.
- **Retrieval & Graph Refusal Detection (`kalibrag/evaluators/retrieval.py`, `kalibrag/evaluators/graph.py`)**: Updated `_extract_chunk_ids()` to fall through from `[chunk: <id>]` to token matching when the explicit chunk ID is not in `relevant_chunks`, and added aligned `metadata["context_metadata"]` ID/slug matching (`chunkId`, `chunk_id`, `doc_id`, `id`, `source`, `url`, `path`, `heading_path`); expanded `REFUSAL_MARKERS` with `"sufficient information"`, `"insufficient information"`, `"request refused"`, `"blocked by"`, and `"below threshold"`.
- **Regression Severity Ranking & Split CLI Counts (`kalibrag/core/regression.py`, `kalibrag/cli.py`)**: Ranked unit-scale quality/error regressions ahead of raw `latency_ms`/`cost` regressions in `detect_regressions()` and split quality vs. latency/cost regression counts in `kalibrag diff` / `compare` output so latency jitter cannot inflate quality regression counts or crowd quality drops past `REGRESSION_DISPLAY_LIMIT`.
- **LiteLLM Error Banner Noise (`kalibrag/judges/litellm_judge.py`)**: Set `litellm.suppress_debug_info = True` on lazy `litellm` imports.

### Added

- **Cross-OS & Real-Framework TestPyPI Smoke Workflow (`.github/workflows/testpypi-smoke.yml`)**: Added 12-cell Windows/Ubuntu/macOS × Python 3.10–3.13 outside-repo install & CLI matrix plus real `langchain-core`, `llama-index-core`, and `haystack-ai` integration checks (`ADR-009`).
- **Integration, Metric-Correctness, & Resilience Suites (`tests/test_integration_reliability.py`, `test_metric_correctness.py`, `test_operational_resilience.py`)**: Added live HTTP, async cancellation, anti-inflation, concurrent `FileCache`, rate-limiter recovery, cost accounting, and `tracemalloc` tests.
- **Multi-Track `TRACK_NAME` & Per-Track `metrics` (`kalibrag/core/config.py`, `kalibrag/api.py`, `kalibrag/core/runner.py`)**: Supported optional `TRACK_NAME` evaluator prefixes (falling back on collisions) and `metrics: dict[str, list[str]]` per-track metric scoping and validation (`ADR-010`).
- **Docs (`kalibrag/core/stats.py`, `README.md`)**: Clarified `paired_bootstrap_test(a, b)` `observed_a - observed_b` delta sign vs `kalibrag diff` and added a `uv pip install` TestPyPI snippet.

### Verification

- `pytest -q` (`420 passed`, `0` failed, `0` skipped), `pyright` (`0 errors, 0 warnings, 0 informations`), `bandit -r kalibrag -ll` (`0` Medium/High), `python -m build`, `twine check --strict dist/*`, and `check-wheel-contents dist/kalibrag-0.3.6-py3-none-any.whl`.

## 0.3.5 (2026-12-14)

### Changed / Breaking (Pre-1.0)

- `EvalConfig.save_run` now defaults to `False` (matching `kalibrag.evaluate()` / `aevaluate()`) so CLI and YAML runs do not write per-example JSON snapshots to `.kalibrag/runs/` unless explicitly opted in via `--save-run`, `--run-id`, or `save_run: true`. `kalibrag run` adds `--save-run` and rejects conflicting `--save-run` / `--no-save-run` / `--isolated` / `--run-id` flag combinations.

### Fixed

- **Structured Context Normalization (`kalibrag/core/context.py`, `http.py`, `python_callable.py`, `dataset.py`)**: Extracted a shared `normalize_context()` helper that extracts passage text (`page_content`, `text`, `content`, `passage`, `chunk`, `paragraph_text`, nested `node`, and `.get_content()`) from LangChain, LlamaIndex (`NodeWithScore`), Haystack, and custom dict/object documents while storing per-document metadata separately under `metadata["context_metadata"]`.
- **OpenInference Telemetry Pass/Fail & Error Handling (`kalibrag/core/telemetry.py`)**: Stopped defaulting `eval.passed` to `True` when `metadata["eval_passed"]` and `faithfulness`/`rag.faithfulness` are absent (`generic`, `retrieval`, `graph` tracks now omit `eval.passed` when indeterminate); errored rows emit `status_code="ERROR"`, `eval.error`, and `eval.passed=False`, and structured context documents normalize cleanly into `retrieval.documents`.
- **Release & CI Workflow Protection (`.github/workflows/publish.yml`, `ci.yml`)**: Removed the automatic `release: [published]` PyPI publish trigger from `publish.yml` so both `testpypi` and `pypi` require manual `workflow_dispatch`; replaced hardcoded version assertions in `ci.yml` with dynamic `pyproject.toml` version checks across Python 3.10–3.13.

### Added

- **Data Handling & Privacy + TestPyPI Docs (`README.md`, `docs/GUARDRAILS.md`, `SECURITY.md`)**: Documented what data is sent to LLM judge providers, what is written locally (including `score_with_proof` cache payloads, opt-in `RunStore`, reports, and telemetry), exact disable/isolation flags, deletion commands, and PyPA-safe two-step TestPyPI installation.
- **External Tester Issue Templates & Security Policy (`.github/ISSUE_TEMPLATE/`, `SECURITY.md`)**: Added structured issue forms (`bug_report`, `integration_failure`, `metric_disagreement`, `performance_issue`, `feature_request`), disabled blank issues, and added a private security-reporting route.
- **Audit Report Provenance (`_local_archive/benchmarks_v034/v034_audit_report.md`, `build_v034_audit_bundle.py`)**: Clarified that the `v0.3.3`-stamped benchmark artifacts were recorded on pre-bump `0.3.3` code containing `v0.3.4` hardening immediately prior to bumping `__version__` to `0.3.4`.

### Verification

- `pytest tests/ -rs -q` (`393 passed`, `0` failed, `0` skipped), `pyright` (`0 errors, 0 warnings, 0 informations`), `bandit -r kalibrag -ll -ii` (`0` Medium/High), `python -m build`, `twine check --strict dist/*`, and `check-wheel-contents dist/*.whl`.

## 0.3.4 (2026-12-14)

### Fixed

- `RunStore` (`save`, `load`, `delete`): enforced `_SAFE_RUN_ID_RE` and path-containment checks to block run-ID path traversal.
- `EvalConfig`, `Runner`, and `kalibrag validate`: validated `faithfulness_mode`, `ensemble_aggregation`, and strictly positive `requests_per_minute` / `tokens_per_minute`; added offline `validate_metrics_for_tracks()` typo checking in `Runner._prepare_components()` and `kalibrag validate`; rejected conflicting `--cache` + `--no-cache` CLI flags and forwarded `--faithfulness-mode`.
- `TextSimilarityEvaluator`: added `METRIC_ALIASES = ("rouge",)` for `rouge_l` matching and removed a dead `common` loop in `_token_f1()`.
- Dataset & adapters: handled `"metadata": null` cleanly, tightened `label` coercion, fixed column-oriented scalar broadcasting, raised `FileNotFoundError` for missing dataset paths in `to_eval_examples()`, and preserved explicit empty `""` outputs and `[]` contexts in `HttpAdapter` and `PythonCallableAdapter`.
- Evaluators: failed closed on empty/whitespace answers in `RagEvaluator` (`faithfulness=0.0`, `hallucination_rate=1.0`, `claim_support_ratio=0.0`, `answer_relevancy=0.0`, 0 judge calls) and empty contexts (`context_precision=0.0`, `context_recall=0.0`); tightened `GraphEvaluator.is_refusal_response()` against mixed refusal + substantive claim outputs; avoided instantiating unclosed `AsyncOpenAI()` clients in `RagasEvaluator.__init__` when `ragas_client is None`.
- `LiteLLMJudge`: defaulted `temperature=0.0` deterministically without mutating `cache_fingerprint` (with unsupported-temperature retry fallback); raised `DEFAULT_MAX_TOKENS` to `8192` with automatic one-shot escalation to `16384` on `finish_reason="length"` empty reasoning outputs (only when callers did not pass `max_tokens`) and legacy `4096` step-down while keeping `_extract_content()` strictly fail-closed.
- `baseline_harnesses`: typed optional `DeepEvalBaseLLM` inheritance under `TYPE_CHECKING` so Pyright succeeds cleanly with or without `deepeval` installed across Python 3.10–3.13 CI matrices.

### Added / Changed

- `kalibrag.compare()`: validated framework names upfront against `_SUPPORTED_COMPARE_FRAMEWORKS`, added `faithfulness_mode` (`"strict"` / `"proportional"` / `"penalized"`) and optional `max_tokens` forwarding, guarded non-OpenAI baselines when no OpenAI-compatible `api_base` is active, and replaced `print()` calls with structured `logger` output.
- `README.md` & `docs/`: added empirical `v0.3.4` benchmark & shadow-comparison tables (`RAGBench`, `RGB`, `FRAMES`, plus archived `Pooled-1800` and `Core-700`) and recorded hardening/token-budgeting decisions in `ADR-007`.

### Verification

- Verified zero `thinking_truncation` failures (`100.0%` coverage across `RAGBench` `N=60`, `RGB` `N=60`, and `FRAMES` `N=50`) on Fireworks `deepseek-v4p1-flash`.
- `pytest tests/ -rs -q` (`386 passed`, `0` skipped/failed), `pyright` (`0` errors/warnings), `bandit -r kalibrag -ll -ii` (`0` Medium/High), `twine check --strict`, and `check-wheel-contents`.

## 0.3.3 (2026-12-14)

### Added

- Dependency-free statistical comparison primitives (`roc_auc_score`, `wilson_ci`,
  `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`,
  `paired_bootstrap_test`) exported from `kalibrag` (`kalibrag.core.stats`).
- Thinking-safe baseline harnesses (`kalibrag.evaluators.baseline_harnesses`):
  built-in `zero_shot` judge, hardened DeepEval v2 adapter (`16,384` max tokens,
  truncated JSON array salvage, `reasoning_effort` fallback), and optional
  `ragchecker` adapter wired into `kalibrag.compare()`.
- Rich shadow-comparison telemetry in `ComparisonResult` (`coverage`,
  `itt_accuracy`, `accuracy_ci_95`, `roc_auc`, `ece`, `brier_score`,
  `failure_counts`, and matched-completion `ComparisonResult.pairwise` with
  `pearson_r`, `spearman_rho`, `cohens_kappa`, and `mcnemar_p_value`) plus
  `kalibrag compare --dataset <path.jsonl>` CLI mode.
- `kalibrag[audit]` optional extra (`bandit`, `twine`, `check-wheel-contents`,
  `pip-audit`, `ruff`), automated CI `security-and-package-audit` job, and
  TestPyPI `workflow_dispatch` staging in `.github/workflows/publish.yml`.

### Fixed

- Edge-case and security hardening: natural `"I don't know"` refusal markers in
  `GraphEvaluator`, unpenalized empty-context abstention handling in
  `RagEvaluator.answer_relevancy`, and `http://`/`https://` scheme enforcement
  in `HttpAdapter`.

## 0.3.2 (2026-12-13)

### Fixed

- `kalibrag.compare()` now defaults `judge_model` to `"gpt-4o-mini"` and
  `api_base` to `None` (reading `OPENAI_API_BASE` / `OPENAI_BASE_URL` only when
  explicitly set) instead of routing default calls to a third-party gateway.

### Added

- SDK parity in `kalibrag.evaluate()`, `kalibrag.aevaluate()`, and
  `EvaluationResult`: added `thresholds`, `evaluator_config`, `cache_dir`,
  `save_run`, `run_id`, and `runs_dir` arguments, `EvaluationResult.passed`,
  `EvaluationResult.threshold_failures`, `EvaluationResult.save_report()`, and
  top-level exports for `EvalConfig` and `ThresholdConfig`.
- CLI ergonomics: `kalibrag --version` / `-V`, zero-token
  `kalibrag validate --config <path>`, and `kalibrag runs show|delete <run_id>`
  backed by `RunStore.delete()`.
- Async pytest helpers: `aassert_faithful()`, `aassert_rag_quality()`, and
  `aassert_graph_grounded()` re-exported from `kalibrag`.
- GitHub Actions PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`).

## 0.3.1 (2026-12-11)

### Behavior change: example errors fail by default

`kalibrag run` and `kalibrag assert` now fail (non-zero exit) when any example
raises an error, even if the successfully scored examples pass their
thresholds. Previously, errored examples were omitted from aggregates without
failing the run.

`max_error_rate` is now an explicit opt-in tolerance. When unset, the allowed
error rate is `0.0`. To retain the old permissive behavior, set it explicitly:

```yaml
max_error_rate: 0.05   # allow up to 5% of examples to error
```

This is a user-visible behavior change in a patch release. It is intentional:
silent example loss can make a run look healthier than it is, especially in CI.
No scoring code changed, so v0.3.0 benchmark numbers remain comparable.

### Added

- Per-example and aggregate **judge usage accounting**: live judge calls record
  provider-reported prompt/completion/total tokens and best-effort USD cost in
  `judge_usage`. Reports and the CLI expose the aggregate without conflating
  judge spend with the system-under-test `cost` metric. Unknown pricing is
  reported as unpriced rather than as zero cost.
- `constraints.txt` with the exact dependency set jointly verified by
  `pip check` for development and optional-framework installs.
- A zero-key `examples/rag_example/` quickstart that replays recorded judge
  payloads through the real RAG prompt/parse path (`recorded_judge`), so the
  example exercises claim-proof parsing without a network call.
- `tests/test_release_031.py`, covering judge-usage isolation/aggregation, cache
  hits, unpriced calls, and the error gate.

### Changed

- Config-relative dotted-path imports now also add the config file's directory
  to `sys.path`, so adapters/judges next to a config resolve from console
  scripts (not just from `python -m`).
- Documentation clarified that the `dummy` judge returns deterministic
  pseudo-scores (a prompt hash), not a quality signal.

### Packaging

- The source distribution now ships a self-contained package test suite:
  `tests/conftest.py`, `tests/fixtures/`, and the `examples/rag_example/`
  assets.
- The bundled README no longer links to repository-only docs that are absent
  from the PyPI sdist; those paths are shown explicitly as source-checkout
  artifacts.
- Verification artifacts for the release are recorded under `release/v0.3.1/`.
