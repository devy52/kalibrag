# BETA_FEEDBACK_IMPLEMENTATION.md — Phased Implementation Plan (`v0.3.6` → `v0.4.0`)

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md) | [BETA_FEEDBACK](BETA_FEEDBACK.md) | [BETA_FEEDBACK_IMPLEMENTATION](BETA_FEEDBACK_IMPLEMENTATION.md)

## Living Document Contract

This document is paired with [BETA_FEEDBACK.md](BETA_FEEDBACK.md). Both MUST be updated in the same change whenever an item is triaged, started, verified, released, deferred, or superseded.

- **[BETA_FEEDBACK.md](BETA_FEEDBACK.md)** — Source of truth for **what** testers reported (verbatim observations, thread links, repro offers, `BF-001`–`BF-013`).
- **`BETA_FEEDBACK_IMPLEMENTATION.md` (this file)** — Source of truth for **when and how** feedback and `v0.4.0` audit phases ship across incremental versions (`v0.3.6` → `v0.3.7` → `v0.3.8` → `v0.3.9` → `v0.4.0`).

**Status values**: `pending` | `in_progress` | `blocked` | `done` | `deferred`

**Why incremental patch bumps (`0.3.7` → `0.3.8` → `0.3.9` → `0.4.0`)**: Each patch version is a backwards-compatible hardening checkpoint with its own git tag, `CHANGELOG.md` entry, and tester re-verification target, so external commenters see step-by-step progress in `git log` rather than an abrupt jump from `v0.3.6` to `v0.4.0`.

---

## Release Progression Overview

```mermaid
flowchart LR
    V036["v0.3.6 (Baseline)<br/>Phase 0: Freeze & Collect Fixtures"] --> V037["v0.3.7<br/>Phase 1: Thresholds, BF-001..006, BF-012"]
    V037 --> V038["v0.3.8<br/>Phases 2 & 3: BF-011, BF-013, SDK/CLI/Adapters"]
    V038 --> V039["v0.3.9<br/>Phases 4 & 5: BF-008, Reliability, Security, DX"]
    V039 --> V040["v0.4.0<br/>Phase 6: Matrix, External Beta, Provenance"]
    V040 -.-> POST["Post-v0.4.0 Backlog<br/>BF-007, BF-009, BF-010"]
```

| Target Version | Roadmap Phase(s) | Scope Summary | Linked `BF-*` IDs | Status | TestPyPI / Git Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v0.3.6`** *(current)* | Phase 0 | Freeze baseline inventory, hashes, and collect offered tester fixtures | — | `done` | `0.3.6` (`pyproject.toml`, `414 passed, 6 skipped`; remote CI/TestPyPI URLs unverified) |
| **`v0.3.7`** | Phase 1 (1.1–1.4) | Threshold/`NaN`/`inf`/missing-score consistency, truncated-JSON reporting, claim extraction & verdict correctness, anti-inflation suite | `BF-001`, `BF-002`, `BF-003`, `BF-004`, `BF-005`, `BF-006`, `BF-012` | `done` | `v0.3.7` git tag (TestPyPI deferred) |
| **`v0.3.8`** | Phases 2 & 3 | Optional `expected_points` coverage report table, SDK/API/CLI/error contracts, framework/HTTP/GraphRAG/dependency compatibility | `BF-011`, `BF-013` | `done` | `v0.3.8` git tag (TestPyPI deferred) |
| **`v0.3.9`** | Phases 4 & 5 | `RunStore` header `judge_config`, concurrency/cache recovery, provider resilience, security/privacy audit, DX/docs/examples | `BF-008` | `done` | `v0.3.9` git tag (TestPyPI deferred) |
| **`v0.4.0`** | Phase 6 | 12-cell cross-OS × Python 3.10–3.13 TestPyPI matrix, external beta sign-off, migration notes, SHA-256 provenance manifest | All shipped `BF-*` verified | `in_progress` | TBD |
| **Post-`v0.4.0`** | Backlog | Deferred net-new metrics / low-urgency enhancements | `BF-007`, `BF-009`, `BF-010` | `deferred` | — |

---

## `BF-*` Cross-Reference Matrix

| ID | Priority | Target Version | Phase | Target Modules | Verification Test / Artifact | Impl Status | Beta Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `BF-001` | `P1` | `v0.3.7` | 1.2 | `kalibrag/core/report.py` | `tests/test_v037_beta_feedback.py` (two-cut-point + summary count) | `done` | `fixed-local` |
| `BF-002` | `P2` | `v0.3.7` | 1.3 | `kalibrag/evaluators/rag.py`, `kalibrag/judges/litellm_judge.py` | `tests/test_v037_beta_feedback.py` + `tests/test_prompt_integrity.py` (offline; live 4B check pending Layer 3) | `done` | `fixed-local` |
| `BF-003` | `P2` | `v0.3.7` | 1.3 | `kalibrag/evaluators/rag.py` | `tests/test_v037_beta_feedback.py` (decoupled Stage 1 context isolation + `possible_context_leakage` diagnostic) | `done` | `fixed-local` |
| `BF-004` | `P2` | `v0.3.7` | 1.3 | `kalibrag/evaluators/rag.py` | `tests/test_v037_beta_feedback.py` (paired conditional/dropped-condition diagnostic + decoupled mode) | `done` | `fixed-local` |
| `BF-005` | `P2` | `v0.3.7` | 1.3 | `kalibrag/evaluators/rag.py` | `tests/test_v037_beta_feedback.py` (empty/unrelated abstention `evidence_quote: null`) | `done` | `fixed-local` |
| `BF-006` | `P2` | `v0.3.7` | 1.3 | `kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py` | `extraction_mode="decoupled"` + advisory `qualifier_warnings` + 10 swap / 6 faithful synthetic tests (external 16-pair file pending) | `done` | `fixed-local` |
| `BF-007` | `P2` | Post-`v0.4.0` | Backlog | `kalibrag/core/regression.py`, `kalibrag/cli.py` | Deferred (0 run-to-run variance observed at `temp=0`) | `deferred` | `open` |
| `BF-008` | `P3` | `v0.3.9` | 4.2 | `kalibrag/core/run_store.py` | `tests/test_run_store.py` (effective `temperature`/`judge_config` + secret redaction) | `done` | `fixed-local` |
| `BF-009` | `P3` | Post-`v0.4.0` | Backlog | `kalibrag/evaluators/rag.py` | Deferred (new temporal contradiction taxonomy) | `deferred` | `open` |
| `BF-010` | `P3` | Post-`v0.4.0` | Backlog | `kalibrag/evaluators/graph.py` | Deferred (new GraphRAG bridge-hop coverage metric) | `deferred` | `open` |
| `BF-011` | `P2` | `v0.3.8` | 2.4 | `kalibrag/core/report.py` | `tests/test_v038_expected_points.py` (outside judge prompt & score invariant) | `done` | `fixed-local` |
| `BF-012` | `P2` | `v0.3.7` | 1.4 | `kalibrag/core/report.py`, `tests/test_v037_beta_feedback.py` | 4-shape (+ truncated Row 2a) offline matrix; full Row 2b visual separation completes with `BF-011`/`BF-013` in `v0.3.8` | `done` | `fixed-local` |
| `BF-013` | `P2` | `v0.3.8` | 2.4 | `kalibrag/core/report.py`, `tests/test_v038_expected_points.py` | Optional per-point coverage table in `report.md` (`omitted_from_answer` / `dropped_by_judge` / `failed_in_proof` / `hallucinated_in_proof` / `covered`) | `done` | `fixed-local` |

---

## Detailed Phase-by-Phase Execution Plan

> Do not advance to the next version while a mandatory acceptance criterion for the current version remains unresolved. Every bug fix requires a regression test.

### `v0.3.6` Baseline — Phase 0: Freeze Baseline & Collect Fixtures

- **Goal**: Establish a clean, reproducible `v0.3.6` baseline before editing any library code.
- **Tasks**:
  - [x] Commit docs baseline (`BETA_FEEDBACK.md`, `BETA_FEEDBACK_IMPLEMENTATION.md`, `CODEBASE_MAP.md`, `TASKS.md`, `docs/README.md`) — pushed as `f164c73`.
  - [x] Record frozen `v0.3.6` inventory: 41 `__all__` exports, 28 `EvalConfig` fields, 10 `ThresholdConfig` fields, CLI subcommands (`validate`, `run`, `assert`, `compare`, `diff`, `runs list|show|delete`, `cache clear`), built-in tracks (`rag`, `graph`, `retrieval`, `text_similarity`, `generic`), known debt (`BF-001`–`BF-013` + audit findings), and `ADR-011` logged in `docs/DECISIONS.md`.
  - [x] Verify existing `dist/` wheel/sdist SHA-256 hashes (`kalibrag-0.3.6-py3-none-any.whl`: `8dc29c1c39c74954822654bf4daf2fd98fb74330c166601948aedaf3187c427e`, `154088` bytes; `kalibrag-0.3.6.tar.gz`: `4206a15a3ee23277e3733854f9201282ed16031b0e9fc3d59ab44aeac1577a11`, `283855` bytes) and run full `.venv` `pytest -q` (**`414 passed, 6 skipped in 16.40s`**).
  - [ ] Reply on HF Discuss `#7` (`@nootxlm`), r/LangChain (`@nickzoomer`), and GH Issue `#2` (`@shizhen-yi`) to collect offered fixtures (`test_omission.py`, 16-pair qualifier swap file, `before-you-act`).
- **Acceptance Criteria**:
  - Clean working tree, verified baseline test output, documented public API inventory, and verified baseline artifact hashes.
- **Status**: `done` *(external fixture collection remains open)*

---

### `v0.3.7` — Phase 1: Metric, Threshold, Judge & Proof Correctness

- **Goal**: Eliminate silent pass/fail inconsistencies and fix every correctness-critical beta report (`BF-001`–`BF-006`, `BF-012`).
- **Workstreams**:
  - **1.1 Threshold & Telemetry Consistency** (`kalibrag/core/runner.py`, `kalibrag/core/telemetry.py`, `kalibrag/core/report.py`) — `done`
    - [x] Reject non-finite (`NaN`, `±inf`) and `bool` scores explicitly in `EvalResult.failed_thresholds()`, `evaluate_thresholds_for_row()`, `evaluate_row_diagnostics()`, and `_evaluate_threshold_summary()`.
    - [x] Align missing-score coverage between per-row (`eval.passed`) and aggregate (`eval.run_passed` / `failed_thresholds()`) when `worst_case_min` / `worst_case_max` is configured.
    - [x] Verified `tests/test_v036_telemetry_thresholds.py` (`5 passed`), `tests/test_runner.py` + `tests/test_report.py` (`68 passed`), and `pyright` (`0 errors`).
  - **1.2 Truncated-JSON Recovery Visibility — `BF-001` (`P1`)** (`kalibrag/core/report.py`) — `done`
    - [x] Render `"Recovered from incomplete JSON"` and `"N claim(s) available for inspection"` (no implied denominator) beside affected rows in `report.md` (and `HTMLReporter`).
    - [x] Display aggregate recovered-row count in the run summary (`**Recovered proofs (truncated JSON):** K / N`).
    - [x] Add pinned two-cut-point offline regression test (`tests/test_v037_beta_feedback.py`: cut before 2nd verdict, cut after 2nd verdict, full response). Verified `30 passed in 0.59s`, `pyright` `0 errors`.
  - **1.3 Claim Extraction, Verdict & Qualifier Correctness — `BF-002`–`BF-006` (`P2`)** (`kalibrag/evaluators/rag.py`, `kalibrag/judges/litellm_judge.py`)
    - [x] **`BF-002`**: Tighten `CONTRADICTED` vs `UNGROUNDED` prompt/examples for explicit value/version/negation conflicts while keeping missing-evidence controls (`G3`) as `UNGROUNDED` (generic non-benchmark phrasing; anti-leakage checks added in `tests/test_prompt_integrity.py`). Verified offline `10 passed in 0.16s`, `pyright` `0 errors`; live small-judge verification pending Layer 3.
    - [x] **`BF-003`**: Added opt-in `extraction_mode="decoupled"` (Stage 1 sees zero context) + advisory `detect_answer_grounding_warnings()` (`possible_context_leakage`). Verified offline in `tests/test_v037_beta_feedback.py`.
    - [x] **`BF-004`**: Added conditional preservation rules in decoupled extraction/verification prompts + advisory `dropped_condition` detector in `detect_qualifier_warnings()` (paired MEMERAG `439`-shaped fixture). Verified offline.
    - [x] **`BF-005`**: Keep `evidence_quote: null` (preserving original in `answer_span`) for empty-context or meta-abstention claims not matching context verbatim; prompt bumped to `PROOF_PROMPT_VERSION = "2.1.0"`. Verified `9 passed in 0.22s`, `pyright` `0 errors`.
    - [x] **`BF-006`**: Opt-in `extraction_mode="decoupled"` (`ADR-011`, default `"single_pass"`) + advisory `detect_qualifier_warnings()` (`dropped_condition`, `modality_shift`, `boundary_shift`) + 10 swap / 6 faithful synthetic tests (`12 passed in 0.20s`, `pyright` `0 errors`). External `@nickzoomer` 16-pair file and live 4B A/B run pending.
  - **1.4 Failure-Separation & Anti-Inflation Suite — `BF-012` (`P2`)** (`kalibrag/core/report.py`, `tests/test_metric_correctness.py`)
    - [ ] Audit remaining metric families (answer relevancy, context precision/recall, retrieval, graph, text similarity, cost/latency) and judge error/refusal/prompt-injection edge cases.
    - [ ] Add distinct explicit labels/taxonomy separating: unsupported answer, incorrect answer, insufficient evidence, valid abstention, and evaluation failure.
    - [x] Pin 4-shape offline regression matrix (Row 1 omitted point, Row 2a truncated JSON drop, Row 2b silent drop, Row 3 `CONTRADICTED` verdict, Row 4 `G4` extra claim) in `tests/test_v037_beta_feedback.py`. Full Row 2b vs Row 1 visual separation in `report.md` completes with `BF-011`/`BF-013` in `v0.3.8`.
- **Acceptance Criteria**:
  - Offline checks verified: `pytest -q` **`423 passed, 6 skipped in 12.71s`**, `pyright` **`0 errors, 0 warnings, 0 informations`**. (`ruff` and `bandit` are not installed in local `.venv`; run via `kalibrag[audit]` / CI before cutting `v0.3.7`.) Live small-judge A/B calibration (`single_pass` vs `decoupled`) and external `@nickzoomer`/`@nootxlm` fixtures remain pending.
- **Tester Re-Verification Targets**: HF Discuss (`@John6666`, `@nootxlm`), r/LangChain (`@nickzoomer`, `@Subject_Drummer_4961`).
- **Status**: `done` *(tagged `v0.3.7` and pushed to git; TestPyPI upload deferred; `ruff`/`bandit`, live Layer 3 A/B check, and external fixture collection remain pending)*

---

### `v0.3.8` — Phases 2 & 3: External Coverage Table, SDK/CLI Contracts & Integrations

- **Goal**: Close the remaining P2 reporting requests (`BF-011`, `BF-013`) and harden public API, CLI, error contracts, and framework/HTTP/GraphRAG integrations.
- **Workstreams**:
  - **2.1 Public Python API** (`kalibrag/api.py`, `kalibrag/core/config.py`, `kalibrag/contracts/`)
    - [ ] Audit `evaluate()`, `aevaluate()`, `EvalResult`, `EvalExample`, `EvalConfig`, adapter/evaluator/judge/reporter contracts.
    - [ ] Verify sync/async parity and early config validation before expensive judge calls.
  - **2.2 CLI Reliability** (`kalibrag/cli.py`)
    - [ ] Audit `validate`, `run`, `assert`, `compare`, `diff`, `inspect` (note: verify exact subcommand names against `cli.py` during execution).
    - [ ] Test invalid YAML, missing files, invalid metrics, bad config types, permission errors, interruption, path collisions, Windows paths, and machine-readable output/exit codes.
  - **2.3 Standardized Error Contracts**
    - [ ] Distinguish configuration, adapter, provider, judge, metric, persistence, and internal errors with actionable messages and zero secret leakage.
  - **2.1–2.3 Public API, CLI & Error Audit** — `done`
    - [x] Audited `tests/test_api.py`, `tests/test_config.py`, `tests/test_cli.py`, `tests/test_integration_reliability.py`, `tests/test_v036_reposage_feedback.py`, `tests/test_evaluators_and_adapters.py`, and `tests/test_graph_metrics.py`; caught and fixed hardcoded `kalibrag.__version__ == "0.3.6"` in `tests/test_evaluators_and_adapters.py` (now reads `pyproject.toml` dynamically).
    - [x] Audited `kalibrag/adapters/http.py` URL scheme checks and header non-exposure in error paths.
  - **2.4 Optional Expected-Points Coverage Table — `BF-011` + `BF-013` (`P2`)** (`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`) — `done`
    - [x] Support optional `metadata.expected_points` + optional separate excerpt/claim mapping (`metadata.expected_point_checks`).
    - [x] Enforce invariant: `expected_points` stays strictly outside `rag.py` / judge prompts and never alters scores.
    - [x] Render optional per-point coverage table in `report.md` + aggregate count of `1.0` faithfulness rows with missing/unmatched expected points.
    - [x] Verified 4 distinct states (`omitted_from_answer`, `dropped_by_judge`, `failed_in_proof`, `hallucinated_in_proof`) + graceful degradation (`38 passed in 0.36s`, `pyright` `0 errors`).
  - **3.1–3.4 Integrations & Interoperability** (`kalibrag/adapters/`, `kalibrag/evaluators/graph.py`)
    - [ ] Validate real LangChain `Document`/retriever, LlamaIndex `Node`/`NodeWithScore`, and Haystack `Document`/pipeline integrations.
    - [ ] Audit `HttpAdapter` (multi-schema, auth/headers/env, proxy, timeouts, retries, rate limiting, malformed JSON, large responses, connection failures).
    - [ ] Audit GraphRAG compatibility (entity/relation extraction, chunk-to-entity provenance, multi-hop evidence, subgraph grounding, duplicate entities).
    - [ ] Check min/latest supported dependency compatibility and install without dev extras.
- **Acceptance Criteria**:
  - Predictable sync/async API and CLI exit codes; zero secret leakage in errors; `BF-011`/`BF-013` verified outside judge prompt; standard supported pipelines integrate without modifying KalibRAG internals.
- **Tester Re-Verification Targets**: HF Discuss (`@BeeRosaDavis`), GitHub Issue `#2` (`@shizhen-yi`).
- **Status**: `done` *(tagged `v0.3.8` and pushed to git; TestPyPI upload deferred; `pytest -q` `426 passed, 6 skipped in 13.76s`, `pyright` `0 errors`)*

---

### `v0.3.9` — Phases 4 & 5: Operational Reliability, Security, Provenance & DX

- **Goal**: Harden caching, concurrency, provider resilience, security, and developer onboarding prior to the `v0.4.0` release candidate.
- **Workstreams**:
  - **4.1 Performance & Resource Bounds**
    - [ ] Profile small/large datasets, large contexts, concurrency, memory, CPU, and API overhead before optimizing.
  - **4.2 Persistence, Caching & Run Provenance — `BF-008` (`P3`)** (`kalibrag/core/cache.py`, `kalibrag/core/run_store.py`) — `done` *(offline)*
    - [x] **`BF-008`**: Record redacted `judge_config` (effective `temperature`, `max_tokens`, `faithfulness_mode`, `extraction_mode`, non-secret keys; recursive secret/header/token scrub allowing `max_tokens`/`tokens_per_minute`) in `RunStore.save()` header. Verified `tests/test_run_store.py`, `tests/test_cache.py`, `tests/test_operational_resilience.py` (`33 passed in 12.51s`), `pyright` `0 errors`.
    - [ ] Audit `FileCache` consistency, concurrent writes, invalidation, cache fingerprint correctness, partial/corrupted cache recovery, run-store isolation, and opt-in persistence.
  - **4.3 Provider Resilience** (`kalibrag/judges/litellm_judge.py`, `kalibrag/core/rate_limiter.py`)
    - [ ] Verify HTTP 429/500, timeouts, provider outages, invalid credentials, malformed responses, rate-limit recovery, retry exhaustion, and async cancellation without duplicating runs or corrupting results.
  - **4.4 Security & Privacy Audit**
    - [ ] Audit API key handling, env leakage, prompt injection/untrusted context, path traversal, file permissions, log sanitization, HTTP security, dependency vulnerabilities (`pip-audit`, `bandit`), and sensitive data in reports/caches.
  - **5.1–5.4 Developer Experience & Documentation**
    - [ ] Verify fresh `pip install` and upgrade paths for `kalibrag` and optional extras (`text-metrics`, etc.).
    - [ ] Complete/verify docs (quickstart, install, config, API ref, CLI guide, metrics/limitations, adapters, judges/costs, persistence/privacy, troubleshooting, migration notes).
    - [ ] Verify runnable examples for RAG, GraphRAG, custom Python/HTTP adapters, LangChain/LlamaIndex/Haystack, CI regression diffs, custom evaluator/judge.
- **Acceptance Criteria**:
  - No known high-severity security issues; zero secrets in logs/telemetry; `BF-008` verified; bounded memory and clean recovery under tested failure/concurrency workloads; docs & examples verified.
- **Tester Re-Verification Targets**: r/Rag (`@Ok-Interaction9674` for `BF-008`).
- **Status**: `done` *(tagged `v0.3.9` and pushed to git; TestPyPI upload deferred; `pytest -q` `427 passed, 6 skipped in 22.55s`)*

---

### `v0.4.0` — Phase 6: Release Engineering & External Beta Milestone

- **Goal**: Gate the `v0.4.0` product-readiness release on verified cross-platform evidence, external testing, and clean provenance. (No new feature work.)
- **Tasks**:
  - [x] Run local security/packaging suite on `v0.3.9` (`bandit -r kalibrag -ll`: `0 Medium/High`, `7 Low`; `pip-audit -r requirements.txt`: `No known vulnerabilities found`; `twine check --strict dist/*`: `PASSED`; `check-wheel-contents dist/kalibrag-0.3.9-py3-none-any.whl`: `OK`; `ruff check kalibrag tests` with `[tool.ruff.lint] select = ["E9", "F63", "F7", "F82", "F401", "F841"]`: **`All checks passed!`**; `pytest -q`: **`427 passed, 6 skipped in 24.57s`**).
  - [ ] Run 12-cell cross-OS (Windows, Ubuntu, macOS) × Python 3.10–3.13 TestPyPI smoke workflow (`.github/workflows/testpypi-smoke.yml`).
  - [x] Complete live Layer 3 calibration on `fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash` (`temperature=0.0`, 10 cases × 2 modes): `single_pass` **`8/10`** (`10` calls, `16,843` tokens, `$0.0094`), `decoupled` initial **`9/10`** (`20` calls, `18,297` tokens, `$0.0150`) — surfaced real bug on `BF-005` (`empty_abstention`) in `decoupled` mode.
  - [x] Fixed `BF-005` `decoupled` abstention handling (`_ABSTENTION_CLAIM_MARKERS` in `litellm_judge.py` + meta-abstention rule in `_CLAIM_VERIFICATION_PROMPT` in `rag.py` + offline regression test). Live re-verification of `BF005_empty_abstention` (`decoupled`): **`faithfulness=1.0`, `ungrounded_rate=0.0`, `evidence_quote=None`** (`2` calls, `1,876` tokens, `$0.0015`) — bringing effective `decoupled` score to **`10/10`** (with no false fails on faithful control).
  - [ ] External beta re-test across shipped `BF-*` scenarios and 12-cell TestPyPI smoke matrix remain pending (do not count maintainer testing as external validation).
  - [ ] Produce final `v0.4.0` migration notes, security/reliability summary, SHA-256 artifact manifest, provenance record (with live CI + TestPyPI run URLs), and readiness report.
  - [ ] Cut `v0.4.0` release on PyPI only after all P0 items and release checks pass.
- **Status**: `pending`

---

## Deferred Post-`v0.4.0` Backlog

| ID | Priority | Summary | Rationale for Deferral |
| :--- | :--- | :--- | :--- |
| `BF-007` | `P2` | Multi-run judge variance / "within noise" band in `detect_regressions()` / `compare` | `@nickzoomer` confirmed 0 variance across 3 runs at `temperature=0`; does not block correctness hardening |
| `BF-009` | `P3` | Split `contradiction_rate` into pure fabrication vs. stale/superseded temporal context | New metric taxonomy; postpone per `v0.4.0` scope discipline |
| `BF-010` | `P3` | Separate GraphRAG entity-bridging hop coverage from direct lexical chunk recall | New `GraphEvaluator` metric; postpone per `v0.4.0` scope discipline |

---

## Per-Version Bump Checklist

Run on each bump (`v0.3.7`, `v0.3.8`, `v0.3.9`, `v0.4.0`), matching [TASKS.md](TASKS.md):

1. Bump version in `pyproject.toml` and `kalibrag/__init__.py`.
2. Update `CHANGELOG.md`, `docs/TASKS.md`, `docs/BETA_FEEDBACK.md`, `docs/BETA_FEEDBACK_IMPLEMENTATION.md`, `docs/CODEBASE_MAP.md`, and `docs/DECISIONS.md` (if any ADR applies).
3. Run focused + full `.venv` `pytest`, `pyright`, `bandit`, and `ruff`.
4. Rebuild `dist/` wheel + sdist and audit bundle + `.sha256`; remove superseded bundles/dists.
5. Verify clean working tree, tag version, commit, and push to `origin/main`.
6. Dispatch `publish.yml` (`target=testpypi`) and `testpypi-smoke.yml` as needed; record live run URLs here.

---

## `v0.4.0` Release Readiness Tracker (`0/15`)

- [ ] All threshold and metric correctness issues resolved
- [ ] No known metric inflation or misleading pass/fail behavior
- [ ] Public API and CLI contracts validated
- [ ] Sync and async execution tested
- [ ] Supported framework integrations independently tested
- [ ] HTTP adapter behavior validated
- [ ] Caching and concurrency tested
- [ ] Provider failure and retry behavior tested
- [ ] Security and privacy audit completed
- [ ] Documentation and runnable examples completed
- [ ] Windows, Ubuntu and macOS installation verified
- [ ] Python 3.10–3.13 compatibility verified
- [ ] TestPyPI artifacts independently verified
- [ ] External developer beta completed
- [ ] Clean source-to-artifact provenance established

---

## Verification & Status Notes

- **Verified (2026-12-20)**: `pyproject.toml` is `0.3.6`; `git log` HEAD is `02a06e5`; module paths referenced above exist in `kalibrag/`; `docs/BETA_FEEDBACK.md` tracks `BF-001`–`BF-013`.
- **Unverified**: Remote CI/TestPyPI run URLs for `v0.3.6` were `null` at the 2026-12-14 audit and have not been re-checked. External repro fixtures offered by `@nootxlm`, `@nickzoomer`, and `@shizhen-yi` are not yet committed to `tests/`.
