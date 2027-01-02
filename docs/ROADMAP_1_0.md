# ROADMAP_1_0.md — Detailed Roadmap (`v0.4.5` → `v1.0.0` Production PyPI)

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md) | [BETA_FEEDBACK](BETA_FEEDBACK.md) | [BETA_FEEDBACK_IMPLEMENTATION](BETA_FEEDBACK_IMPLEMENTATION.md) | [ROADMAP_1_0](ROADMAP_1_0.md)

---

## 1. Purpose & Non-Negotiable Guardrails to `1.0.0`

This document defines the milestone-by-milestone execution plan, verification gates, API freeze contract, and production PyPI launch criteria taking `kalibrag` from its local **`v0.4.5`** beta baseline to **`v1.0.0`** (first General Availability release on `pypi.org/project/kalibrag/`).

Every milestone through `v1.0.0` preserves the core product invariants locked in [PRD.md](PRD.md), [GUARDRAILS.md](GUARDRAILS.md), and `ADR-002`–`ADR-018` ([DECISIONS.md](DECISIONS.md)):

- **Four-package core install only:** Required dependencies stay `pydantic`, `pyyaml`, `litellm`, and `python-dotenv` only. Optional heavy integrations remain lazy-loaded behind extras (`[text-metrics]`, `[bertscore]`, `[ragas]`, isolated benchmark profiles).
- **Pure library / CLI / `pytest` plugin:** Zero web servers, REST APIs, database backends, or browser/frontend UIs.
- **Fail-closed & privacy-safe defaults:** `max_error_rate=0.0`, `save_run=False`, `cache_store_prompts=False`, `api_base=None`, zero import-time `.env` loading, isolated `judge_usage` vs. system-under-test `cost`, and `extraction_mode="single_pass"` default (`"decoupled"` opt-in).
- **No prompt overfitting:** Prompt or scoring-rule changes require disjoint unseen holdout validation (`ADR-017`, `ADR-018`). Do not bump `PROOF_PROMPT_VERSION` when prompt text does not change.
- **Default local calibration model:** Use `Qwen3.5-9B-UD-Q4_K_XL.gguf` (`llama.cpp`, `--reasoning off`, `temperature=0.0`) for all future local LLM verification runs (`Qwen3 4B` records remain historical only).
- **Release & media discipline:** Distribute on **TestPyPI only** through `v1.0.0rc*`. Never push, tag, or dispatch `.github/workflows/publish.yml` or smoke workflows without explicit user approval. Every version bump updates `README.md`, `CHANGELOG.md`, affected living docs, `docs/assets/kalibrag-demo.gif`, and `docs/assets/kalibrag-validation.svg` (`docs/assets/kalibrag-benchmark.svg` is regenerated only when the underlying shadow benchmarks are rerun).
- **Organic SemVer Versioning Rule:** Use planned minor bumps (`0.5.0`, `0.6.0`, `0.7.0`, …) for scheduled feature/hardening milestones, and mint sequential patch versions (`0.4.6`, `0.4.7`, `0.5.1`, `0.5.2`, …) organically only when a milestone splits into smaller reviewable drops or requires post-release beta/bug fixes. Never skip patch numbers within a line, and never create filler `.8`/`.9` releases solely to count up to the next minor.
- **Versioned Development Branch Rule:** When working on a versioned development branch (e.g., `dev/v0.4.5`) and advancing to a new target version (e.g., `0.4.6`), rename that local branch (`git branch -m dev/v0.4.5 dev/v0.4.6`) so the branch name always matches the active version.

---

## 2. Release Progression Overview

```mermaid
flowchart LR
    V045["v0.4.5: Audit Closure and DX"] --> V046["v0.4.6: Deps, CI Node 24, BF-021"]
    V046 --> V050["v0.5.0: BF-007, BF-009, BF-010"]
    V050 --> V060["v0.6.0: Demo CLI and Pre-1.0 Cleanup"]
    V060 --> V070["v0.7.0: 1.0 Benchmark Refresh"]
    V070 --> V080["v0.8.0: Fuzz, Soak, Security, Docs"]
    V080 --> V090["v0.9.0: API and Schema Freeze"]
    V090 --> RC1["v1.0.0rc1: TestPyPI Soak"]
    RC1 --> V100["v1.0.0: Production PyPI GA"]
```

| Version | Stage | Primary Theme | Scope / Linked IDs | Index Target | Release Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v0.4.5`** | Beta *(local done)* | Audit closure & first-run DX/fixtures | Yanked `0.4.4` fixes (`A23`–`A25`, `BF-014`, `BF-017`, `BF-018`, `BF-020`), `BF-015`, `BF-016`, `BF-019`, `BF-022`, `BF-023`, `Qwen3.5-9B`, 7 SonarCloud fixes, 4-wave audit (`28` bugs) | TestPyPI | Approved merge/tag, CI + SonarCloud green, `13/13` TestPyPI smoke |
| **`v0.4.6`** | Beta *(local done)* | Optional integrations, CI Node 24 & stage latency | `BF-021`, Audit Step 7 (`RAGChecker`/`RefChecker`/`BERTScore`/`TruLens` dry-runs), Node 24 GH Actions + Python `3.14`, upgrade smoke check | TestPyPI | Approved merge/tag, CI + SonarCloud green (`ragas -> pillow` CVE noted), `13/13+` smoke |
| **`v0.5.0`** | Pre-1.0 Minor *(local done)* | Variance diffing, temporal & bridge-hop metrics | `BF-007`, `BF-009`, `BF-010` | TestPyPI | ADRs `019`–`021` logged, `Qwen3.5-9B` temporal holdout & offline suites green (publish pending approval) |
| **`v0.6.0`** | Pre-1.0 Minor *(local done)* | Zero-clone demo & final breaking-cleanup window | `kalibrag demo` (`BF-014`), standalone `build_normalized_context` guard, config/schema audit | TestPyPI | `ADRs 022`–`023` logged, outside-repo wheel smoke & `v0.4.x` `RunStore` migration tests pass (publish pending approval) |
| **`v0.7.0`** | Pre-1.0 Minor *(local done)* | Full `1.0`-grade empirical benchmark refresh | Rerun `RAGBench`/`RGB`/`FRAMES` + calibration matrix (`Qwen3.5-9B` vs cloud), SVG refresh | TestPyPI | Every README table/SVG traces 1:1 to committed `0.7.0` JSON and regenerates byte-identically offline |
| **`v0.8.0`** | Pre-1.0 Hardening | Adversarial testing, scale soak, security & docs | `hypothesis` fuzzing, `N >= 2,000` soak, `bandit`/`pip-audit`/SonarCloud, `1.0` docs & migration guide | TestPyPI | Coverage `>= 92%`, `0` fuzz counterexamples, CI doc/link/snippet checks green |
| **`v0.9.0`** | Feature Freeze | Public API & schema contract freeze | `tests/test_public_api_contract.py` pinning exports, CLI, exit codes, schemas | TestPyPI | Feature freeze active; bug/doc/security fixes only |
| **`v1.0.0rc1`** *(optional `rc2`)* | Release Candidate | TestPyPI dress rehearsal & external soak | Parameterized smoke workflow, 7–14 day external soak (`72h` reset on `rc2`) | TestPyPI | `0` open P0/P1/P2 bugs, wheel SHA-256 & payload match verified |
| **`v1.0.0`** | General Availability | Production PyPI launch | `5 - Production/Stable`, PyPI-first docs/media, OIDC Trusted Publisher, post-publish smoke | **`pypi.org`** | All Section 5 Go/No-Go items checked; explicit user approval required |

---

## 3. Detailed Milestone-by-Milestone Execution Plan

### `v0.4.5` — Baseline Audit Closure & DX/Fixtures Release *(completed locally on `dev/v0.4.5`)*

- **Completed locally (`71bced7`..`ff8b4d9`):**
  - Carries yanked `v0.4.4` fixes: `A23`–`A25`, `BF-014` (`git clone` install step), `BF-017` (`expected_point_checks` cross-validation), `BF-018` (labels-only heuristic warning), and `BF-020` (benchmark defaults note).
  - DX & fixtures: `BF-015` (5-row zero-key demo with 1 contradiction and 1 abstention), `BF-016` (LangChain LCEL & LlamaIndex `callable` recipes), `BF-019` (multi-hop cross-chunk test), `BF-022` (per-bucket `salvaged_from_truncated_json` breakdown), `BF-023` (bidirectional EN↔HI paraphrase fixture).
  - Local `Qwen3.5-9B-UD-Q4_K_XL` prompt `2.5.0` verification ([`docs/qwen35-9b-250-results.json`](qwen35-9b-250-results.json)): `8/8` checks and `8/8` exact intended verdicts in both `single_pass` and `decoupled`.
  - 7 SonarCloud fixes (`54e83d3`) and 4-wave full-package audit repairs (`78ba510`, `3b23e4e`, `7005de3`, `ff8b4d9` — 28 reproduced Tier 1–3 bugs fixed; `526 passed, 6 skipped`, `ruff`/`pyright`/`bandit`/`twine`/`check-wheel-contents` clean).
- **Non-goals:** No new metrics, no prompt version bump, no production PyPI publish.
- **Remaining release step *(requires explicit user approval)*:**
  1. Merge `dev/v0.4.5` → `main` and tag `v0.4.5`.
  2. Confirm GitHub Actions CI + SonarCloud green on `main`.
  3. Manual-dispatch `publish.yml` (`target=testpypi`) and `testpypi-smoke.yml` (`version=0.4.5`).
  4. Record publish run URL, smoke matrix URL (`13/13`), and artifact SHA-256 hashes in [VALIDATION_PLAN.md](VALIDATION_PLAN.md).

---

### `v0.4.6` — Phase 9: Optional Integrations, Dependencies, CI Modernization & Per-Stage Latency (`BF-021`) *(completed locally on `dev/v0.4.6`)*

- **Target modules:** `pyproject.toml`, `constraints.txt`, `requirements-benchmarks.txt`, `.github/workflows/{ci,publish,testpypi-smoke,stale-needs-repro}.yml`, `kalibrag/core/judge_usage.py`, `kalibrag/evaluators/rag.py`, `kalibrag/core/report.py`, `kalibrag/evaluators/baseline_harnesses.py`, `kalibrag/evaluators/text_similarity.py`.
- **Deliverables:**
  1. **`BF-021` Per-Stage Judge Latency:** Capture monotonic wall-clock duration in `judge_usage` (`total_ms`; in `decoupled` mode also `extraction_ms` and `verification_ms`) and display mean/p50/p95 stage latency in `MarkdownReporter`, `HTMLReporter`, and `JSONReporter` without modifying SUT `latency_ms`.
  2. **Dependency & Extra Isolation (Audit Step 7):** Isolate `RAGChecker 0.1.9` / `RefChecker` (`transformers<5` / `accelerate 0.31.0`) in a dedicated, documented benchmark virtualenv profile so `.[dev,ragas,text-metrics,bertscore,audit]` resolves cleanly with `0` `pip-audit` advisories. Run live `BERTScore` and `TruLens` smoke checks where downloads/keys exist and record exact versions or explicit skip reasons.
  3. **GitHub Actions Node 24 & Python Matrix Refresh:** Upgrade actions targeting deprecated Node 20 (`actions/setup-python`, `actions/checkout`, `actions/upload-artifact`, `actions/download-artifact`) to Node-24-compatible major/SHA pins. Add a Python `3.14` core test leg to `ci.yml` once green.
  4. **Outside-Checkout Upgrade Smoke Check:** Verify upgrading `kalibrag==0.4.3` → `kalibrag==0.4.6` in a clean virtualenv outside the checkout preserves compatibility with existing `.kalibrag/runs/` snapshots and `.kalibrag/cache/` entries.
- **Non-goals:** No new evaluation metrics (`BF-007`/`BF-009`/`BF-010` wait for `v0.5.0`); no breaking config changes.
- **Exit gate:** `0` Node 20 deprecation annotations in GitHub Actions; `0` `pip-audit` vulnerabilities in core + optional CI profiles; `BF-021` unit tests + live `Qwen3.5-9B` stage-latency record committed; `13/13+` TestPyPI smoke jobs green.

---

### `v0.5.0` — Phase 10: Variance-Aware Diffing, Temporal Contradictions & Graph Bridge-Hop Metrics (`BF-007`, `BF-009`, `BF-010`) *(completed locally on `dev/v0.5.0`)*

- **Target modules:** `kalibrag/core/regression.py`, `kalibrag/core/runner.py`, `kalibrag/cli.py`, `kalibrag/api.py`, `kalibrag/evaluators/rag.py`, `kalibrag/evaluators/graph.py`, `docs/ONTOLOGY.md`, `docs/TRD.md`, `docs/DECISIONS.md`.
- **Deliverables:**
  1. **`BF-007` Multi-Run Judge Variance & Noise Band:** Add optional `repeats: int = 1` execution / multi-run summary metadata in `RunStore` plus `noise_tolerance` / `paired_bootstrap_test` significance filtering in `detect_regressions()`, `kalibrag diff`, and `kalibrag compare`. Label statistically indistinguishable deltas as `"within_noise"` when evaluating non-deterministic SUTs or `temperature > 0` judges.
  2. **`BF-009` Temporal / Superseded-Context Contradiction Taxonomy:** Add optional temporal metadata support (`context_metadata` keys `as_of`, `valid_until`, `superseded_by`) and an advisory `rag_diagnostics` breakdown splitting `contradiction_rate` into `direct_fabrication_or_conflict` vs. `stale_context_conflict`, preserving the primary `CONTRADICTED` verdict contract. Requires an ADR and a disjoint unseen temporal holdout before shipping.
  3. **`BF-010` GraphRAG Entity-Bridging Hop Coverage:** Add deterministic `bridge_hop_coverage` metric in `GraphEvaluator` measuring intermediate bridge-entity traversal across multi-chunk paths separately from single-chunk lexical recall (`RetrievalEvaluator`).
- **Non-goals:** Do not change default `repeats=1`, `extraction_mode="single_pass"`, or existing `faithfulness` / `contradiction_rate` denominators.
- **Exit gate:** One ADR logged in [DECISIONS.md](DECISIONS.md) per new metric/taxonomy; deterministic unit suites + unseen holdout verified on both `Qwen3.5-9B` and a cloud judge; zero regressions on `examples/prompt250_holdout.py`; TestPyPI `0.5.0` smoke matrix green.

---

### `v0.6.0` — Pre-`1.0` Ergonomics, Self-Contained `kalibrag demo` & Final Breaking-Cleanup Window *(completed locally on `dev/v0.6.0`)*

- **Target modules:** `kalibrag/cli.py`, `kalibrag/data/demo/` *(packaged wheel data)*, `kalibrag/__init__.py`, `kalibrag/core/config.py`, `kalibrag/core/cache.py`, `kalibrag/core/run_store.py`, `kalibrag/evaluators/rag.py`, `pyproject.toml`.
- **Deliverables:**
  1. **Zero-Clone `kalibrag demo` (`BF-014` follow-up):** Bundle the 5-row recorded zero-key showcase inside wheel package data and add `kalibrag demo [--dir ./kalibrag-demo]` so `pip install kalibrag && kalibrag demo` runs offline in ~2 seconds with zero `git clone` and zero API keys.
  2. **Standalone `build_normalized_context` Metadata Guard:** Provide an explicit safe helper (e.g., `return_metadata=True` option or `prepare_shared_eval_inputs()`) and update docstrings so standalone SDK callers using `graph_evidence="none"` cannot accidentally re-inject `metadata["graph_facts_retrieved"]` inside `RagEvaluator._prepare_context_text()`.
  3. **Pre-`1.0` Config, Schema & Deprecation Audit:** Review every `EvalConfig` field name, CLI flag, `EvaluationResult` / `ComparisonResult` attribute, `RunStore` JSON header (`schema_version`), and `FileCache` v3 entry format. Execute any final pre-`1.0` naming cleanups or deprecation removals here (with explicit migration errors/warnings). **`0.6.0` is the last minor allowed to make pre-`1.0` contract adjustments.**
- **Non-goals:** No new evaluator tracks or judge providers; no silent behavior changes without migration notes.
- **Exit gate:** `kalibrag demo` passes inside `testpypi-smoke.yml` outside the repo checkout on Ubuntu, Windows, and macOS; schema version fields documented in [ONTOLOGY.md](ONTOLOGY.md) and [ARCHITECTURE.md](ARCHITECTURE.md); migration tests loading `v0.4.x` `RunStore` snapshots pass.

---

### `v0.7.0` — Full `1.0`-Grade Empirical Benchmark & Calibration Refresh *(PR #3 → TestPyPI beta)*

- **Target modules:** `tools/render_benchmark.py`, `tools/render_validation.py`, `examples/fireworks_eval.py`, `examples/prompt250_holdout.py`, `docs/VALIDATION_PLAN.md`, `README.md`, `docs/assets/*.svg`.
- **Deliverables:**
  1. **Fresh Cross-Framework Shadow Benchmarks:** Rerun `RAGBench`, `RGB`, and `FRAMES` (plus an unseen multi-hop/abstention/temporal holdout) uncached on the current prompt (`2.5.0+`) against current `ragas`, `deepeval`, `trulens`, `zero_shot`, and isolated `ragchecker`, retiring the older `0.4.0rc2` / prompt `2.4.0` headline numbers.
  2. **Open-Weight vs. Cloud Judge Calibration Matrix:** Evaluate `single_pass` vs. `decoupled` paired with `IsotonicCalibrator`, `ConformalCalibrator`, and `ppi_confidence_interval` on local `Qwen3.5-9B-UD-Q4_K_XL` and a frontier cloud judge, publishing exact USD cost, stage latency (`BF-021`), coverage, ITT accuracy, ROC-AUC, ECE, and Brier score.
  3. **Reproducible Benchmark Bundle:** Commit runner scripts, exact dataset SHA-256 manifests, and per-case JSON outputs. Regenerate both `docs/assets/kalibrag-benchmark.svg` and `docs/assets/kalibrag-validation.svg` directly from those JSON artifacts.
- **Non-goals:** No prompt tweaking against benchmark test splits (`ADR-017` freeze discipline).
- **Release verification:** All headline `v0.7.0` suites — Fireworks calibration (`max_tokens=16384`), 6-framework shadow benchmarks (`max_tokens=8192`), and both local `Qwen3.5-9B` suites (`max_tokens=2048`) — rerun on `kalibrag 0.7.0` with frozen prompt `2.5.0`. See [ADR-024](DECISIONS.md#adr-024).
- **Exit gate:** Every benchmark table and SVG in `README.md` traces 1:1 to a committed `v0.7.0` JSON artifact and regenerates byte-identically offline.

---

### `v0.8.0` — Production Hardening, Fuzz/Property Testing, Security & Complete `1.0` Docs *(done on branch `dev/v0.8.0` — unpublished)*

- **Target modules:** `tests/`, `docs/`, `README.md`, `SECURITY.md`, `pyproject.toml`, `.github/workflows/`.
- **Deliverables:**
  1. ~~**Adversarial & Property-Based Testing (`hypothesis` in `[dev]`):** Fuzz `_parse_score`, `_parse_proof_payload`, `_salvage_truncated_claims`, `normalize_context`, `load_dataset` (CSV/JSONL/DataFrame), `compute_cypher_validity`, `TokenBucketRateLimiter`, `FileCache` concurrent corruption recovery, and `RunStore` path validation to ensure zero unhandled exceptions, ReDoS backtracking, or silent fail-open paths.~~ *(Done locally in `tests/test_v080_fuzz.py`; fixed `UnicodeDecodeError` in `FileCache.get_entry()` and non-`dict`/non-`EvalExample` validation in `dataset.py`.)*
  2. ~~**Scale & Resource Soak:** Benchmark `N >= 2,000` examples across sync (`Runner.run`) and async (`Runner.arun`, concurrency `16`–`32`), verifying bounded memory (`tracemalloc`), clean `SIGINT`/cancellation teardown, and deterministic `FileCache` hit rates.~~ *(Done locally in `tests/test_v080_soak.py`: `N=2,000` sync/async `concurrency=24` under `120 MB`, `100%` warm-cache hits, clean cancellation.)*
  3. **Supply-Chain & Security Audit:** Weekly **Dependabot** monitoring enabled (`.github/dependabot.yml`); `pillow==13.1.0` resolved `CVE-2026-137940` and cleared `ADR-026`'s temporary CI exception on `2027-01-02`. `bandit -r kalibrag -ll -ii` (`0` Medium/High), `pip-audit` (`0` vulnerabilities), SonarCloud quality gate green (`0` bugs, `0` vulnerabilities, `0` unreviewed security hotspots), and secret-redaction checks across logs, errors, `RunStore`, `FileCache`, and OpenInference spans.
  4. **Open Beta Field-Audit Items (`BF-024`–`BF-029`, all done locally on `dev/v0.8.0`):**
     - ~~`BF-028` (`P3`, docs): Document Ollama `qwen3.5:9b` `presence_penalty=0` override tip (ships with `1.5`) for local judging.~~
     - ~~`BF-026` (`P2`, code): Persist `answer_correctness` judge reasoning alongside scores (`metadata["answer_correctness_reasoning"]`).~~
     - ~~`BF-027` (`P2`, code): Opt-in bounded `verification_retries` (`0` default) on incomplete decoupled verification before failing closed.~~
     - ~~`BF-025` (`P2`, prompt — `ADR-027`): Promoted `ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"` (`12/16` vs `11/16` unseen `Qwen3.5-9B` holdout, `out_of_range_numeric 4/4`, zero regressions; `PROOF_PROMPT_VERSION` frozen at `"2.5.0"`).~~
     - ~~`BF-029` (`P3`, audit): Row-by-row audit of 7 `RGB information_integration` misses (`7/7` missing 2nd fact from all 6 context chunks; `ragas 0.4.4` passed at `0.50` via proportional dilution).~~
  5. ~~**`1.0` Documentation & Migration Guide:** Complete user and contributor docs covering the `0.4.x` → `1.0.0` upgrade path, SemVer compatibility policy, custom `BaseAdapter` / `BaseEvaluator` / `BaseJudgeBackend` / `BaseReporter` extension cookbook, troubleshooting table, and full CLI/SDK reference.~~ *(Done in [`docs/MIGRATION_AND_EXTENSIONS.md`](MIGRATION_AND_EXTENSIONS.md).)*
- **Non-goals:** No new runtime features or dependency additions to core install.
- **Exit gate:** Core test coverage `>= 92%`; `0` fuzz counterexamples; automated CI verification of all local `docs/*.md` links and runnable README/doc snippets passes.

---

### `v0.9.0` & `v1.0.0rc1` *(optional `v1.0.0rc2`)* — API Freeze & Release Candidate Soak on TestPyPI

- **Target modules:** `pyproject.toml`, `kalibrag/__init__.py`, `tests/test_public_api_contract.py` *(new freeze test)*, `.github/workflows/testpypi-smoke.yml` (or parameterized `package-smoke.yml` supporting `index: testpypi | pypi`).
- **Deliverables:**
  1. **`v0.9.0` Public Contract Freeze:** Add `tests/test_public_api_contract.py` pinning all `__all__` exports, function signatures/defaults of `evaluate`/`aevaluate`/`compare`/`assert_*`/`aassert_*`, `EvalConfig` and `ThresholdConfig` fields, CLI subcommands/flags/exit codes, and `RunStore`/`FileCache` schema versions. **Feature freeze begins at `v0.9.0`** — only bug fixes, documentation fixes, and dependency security bumps are permitted afterward.
  2. **`v1.0.0rc1` TestPyPI Dress Rehearsal:** Publish `1.0.0rc1` to TestPyPI. Run the full cross-OS (`ubuntu-latest`, `windows-latest`, `macos-latest`) × Python (`3.10`–`3.13`, plus `3.14` if supported) clean-env install, `kalibrag demo`, real LangChain/LlamaIndex/Haystack integration job, and sdist test suite against the installed wheel.
  3. **External Beta Soak Window (7–14 days):** Gather final external verification on `1.0.0rc1` with no feature additions. If any P0/P1 defect emerges, land a minimal fix with a regression test and publish `1.0.0rc2` on TestPyPI, resetting a 72-hour soak check.
- **Non-goals:** Zero API signature changes, zero new optional extras, zero unverified prompt edits.
- **Exit gate:** `0` open P0/P1/P2 bugs; `100%` wheel-to-checkout payload match (SHA-256 + normalized file diff); external soak completed with zero contract changes after the final RC.

---

### `v1.0.0` — Production PyPI General Availability (`pypi.org/project/kalibrag/`)

- **Target modules:** `pyproject.toml`, `kalibrag/__init__.py`, `README.md`, `CHANGELOG.md`, `docs/assets/*`, `.github/workflows/publish.yml`, `.github/workflows/package-smoke.yml`.
- **Deliverables:**
  1. Promote `pyproject.toml` classifier from `"Development Status :: 4 - Beta"` to `"Development Status :: 5 - Production/Stable"` (and add `"Programming Language :: Python :: 3.14"` if verified in CI).
  2. Switch primary installation instructions in `README.md` and `docs/` from `test.pypi.org` to production PyPI (`pip install kalibrag`, `uv pip install kalibrag`, `pip install "kalibrag[text-metrics,ragas]"`).
  3. Regenerate `docs/assets/kalibrag-demo.gif` and `docs/assets/kalibrag-validation.svg` reflecting `kalibrag 1.0.0` (keep `kalibrag-benchmark.svg` pinned to the `v0.7.0` JSON artifact unless rerun).
  4. Tag `v1.0.0` on `main`. **Only after explicit user approval**, manual-dispatch `.github/workflows/publish.yml` with `target=pypi` (protected by GitHub Environment `pypi` required-reviewer approval and PyPI OIDC Trusted Publisher).
  5. Immediately run the clean-env cross-OS smoke matrix against **production PyPI** (`pip install kalibrag==1.0.0`), verify wheel/sdist SHA-256 hashes on `pypi.org`, publish GitHub `v1.0.0` Release notes, and record final provenance in [VALIDATION_PLAN.md](VALIDATION_PLAN.md).
- **Non-goals:** Do not remove TestPyPI support from `publish.yml` (future `1.x` minor candidates continue staging on TestPyPI).

---

## 4. Frozen `1.0.0` Public Surface & SemVer Policy

| Surface | Guaranteed Stable in `1.x` (Breaking Changes Require `2.0.0`) | Allowed in `1.x` Minor Releases (Additive / Backwards-Compatible) |
| :--- | :--- | :--- |
| **Python SDK (`kalibrag.__all__`)** | Export names, required parameters, default semantics, and return types of `evaluate()`, `aevaluate()`, `compare()`, `load_dataset()`, `to_eval_examples()`, `assert_*`, `aassert_*` | New top-level helper exports, new optional keyword arguments with safe defaults |
| **Extension Contracts (`Base*`)** | `BaseAdapter`, `BaseEvaluator`, `BaseJudgeBackend`, `BaseReporter`, `AdapterResponse`, `registry` | New built-in adapters, evaluators, judge backends, reporters |
| **Configuration (`EvalConfig`, `ThresholdConfig`)** | Field names, validation invariants, safe defaults (`max_error_rate=0.0`, `save_run=False`, `cache_store_prompts=False`, `api_base=None`) | New opt-in fields with backwards-compatible defaults |
| **CLI (`kalibrag`)** | Subcommands (`validate`, `run`, `assert`, `compare`, `diff`, `runs list/show/delete`, `cache`, `demo`), flags, exit codes (`0` pass, `1` threshold/assertion fail, `2` config/usage error, `3` example-error gate) | New subcommands or optional flags |
| **Persistence & Cache Schemas** | `RunStore` JSON layout & `schema_version`, `FileCache` v3 entry contract | Additive optional keys ignored by older readers; cache namespace bumps when `PROOF_PROMPT_VERSION` changes |
| **Telemetry & Reports** | OpenInference span attributes (`eval.passed`, `eval.run_passed`, `eval.threshold_failures`, `eval.error`), `JSONReporter` top-level keys | Additive diagnostic keys and new report sections |

- **Deprecation policy (`1.0.0+`):** Any deprecated symbol, config field, CLI flag, or schema key MUST emit a `DeprecationWarning` (or CLI warning) for at least **2 minor releases** before removal in `2.0.0`, with a documented replacement in `CHANGELOG.md`.
- **Emergency yank-and-roll-forward runbook:** Never overwrite or delete a published `pypi.org` release. If a critical regression ships in `1.0.x`:
  1. Yank the defective release on `pypi.org` with a concise pip-visible reason pointing to the next safe patch.
  2. Cut a minimal hotfix commit with a regression test on `main`.
  3. Stage and smoke-test `1.0.(x+1)` on TestPyPI first, then publish `1.0.(x+1)` to `pypi.org` after explicit user approval.

---

## 5. Master `1.0.0` Go/No-Go Release Checklist

- [ ] **Code & Contracts:** `tests/test_public_api_contract.py` green; `0` open P0/P1/P2 bugs; `0` unapproved breaking changes since `v0.9.0`.
- [ ] **Empirical Benchmarks:** `README.md` tables and SVGs trace 1:1 to committed `v0.7.0` JSON artifacts (`Qwen3.5-9B` + frontier cloud judge + current external baselines).
- [ ] **Cross-OS / Python Matrix:** `ubuntu-latest`, `windows-latest`, `macos-latest` × Python `3.10`–`3.13` (plus `3.14` if added) green from clean virtualenvs outside the checkout, including `kalibrag demo` and real LangChain/LlamaIndex/Haystack integrations.
- [ ] **Security & Supply Chain:** `bandit -r kalibrag -ll -ii` (`0` Medium/High), `pip-audit` (`0` advisories on core + optional CI profiles), SonarCloud quality gate green, `twine check --strict dist/*` `PASSED`, `check-wheel-contents` `OK`, and `100%` wheel-to-checkout file parity.
- [ ] **Hardening & Coverage:** `hypothesis` fuzz suite green (`0` counterexamples), `N >= 2,000` soak verified, core coverage `>= 92%`.
- [ ] **PyPI Publishing Readiness:** PyPI OIDC Trusted Publisher configured for `devy52/kalibrag` (`publish.yml`), GitHub Environment `pypi` required-reviewer protection enabled, and explicit user approval granted.
- [ ] **Docs & Media Sync:** `Development Status :: 5 - Production/Stable`, primary install commands switched to `pypi.org`, `kalibrag-demo.gif` & `kalibrag-validation.svg` regenerated for `1.0.0`, `CHANGELOG.md` & `VALIDATION_PLAN.md` updated, and `0` broken local Markdown links.
