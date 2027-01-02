# BETA_FEEDBACK_IMPLEMENTATION.md — Phased Implementation Plan (`v0.3.6` → `v0.4.0`)

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md) | [BETA_FEEDBACK](BETA_FEEDBACK.md) | [BETA_FEEDBACK_IMPLEMENTATION](BETA_FEEDBACK_IMPLEMENTATION.md) | [ROADMAP_1_0](ROADMAP_1_0.md)

## Living Document Contract

This document is paired with [BETA_FEEDBACK.md](BETA_FEEDBACK.md). Both MUST be updated in the same change whenever an item is triaged, started, verified, released, deferred, or superseded.

- **[BETA_FEEDBACK.md](BETA_FEEDBACK.md)** — Source of truth for **what** testers reported (verbatim observations, thread links, repro offers, `BF-001`–`BF-023`).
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
    V039 --> RC1["0.4.0rc1<br/>Local verification"] --> RC2["0.4.0rc2<br/>Evidence and modal checks"]
    RC2 --> V040["v0.4.0<br/>Phase 6: Release & PyPI"]
    V040 --> V041["v0.4.1<br/>Phase 7: 4B Prompt & Testing"]
    V041 --> V042["v0.4.2<br/>Phase 8: External Beta & Audit"]
    V042 --> V043["v0.4.3<br/>Audit fix: BF-013"]
    V043 --> V044["v0.4.4<br/>Correctness + Docs: A23-A25, BF-017, BF-018, BF-014, BF-020"]
    V044 --> V045["v0.4.5<br/>DX & Fixtures: BF-015, BF-016, BF-019, BF-022, BF-023"]
    V045 --> V046["v0.4.6<br/>Phase 9: Deps, Integrations, BF-021"]
    V046 -.-> V050["v0.5.0+<br/>Phase 10: BF-007, BF-009, BF-010"]
```

| Target Version | Roadmap Phase(s) | Scope Summary | Linked `BF-*` IDs | Status | TestPyPI / Git Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ~~**`v0.3.6`** *(baseline)*~~ | ~~Phase 0~~ | ~~Freeze baseline inventory, hashes, and collect offered tester fixtures~~ | ~~—~~ | ~~`done`~~ | ~~`0.3.6` (`pyproject.toml`, `414 passed, 6 skipped`; remote CI/TestPyPI URLs unverified)~~ |
| ~~**`v0.3.7`**~~ | ~~Phase 1 (1.1–1.4)~~ | ~~Threshold/`NaN`/`inf`/missing-score consistency, truncated-JSON reporting, claim extraction & verdict correctness, anti-inflation suite~~ | ~~`BF-001`, `BF-002`, `BF-003`, `BF-004`, `BF-005`, `BF-006`, `BF-012`~~ | ~~`done`~~ | ~~`v0.3.7` git tag (TestPyPI deferred)~~ |
| ~~**`v0.3.8`**~~ | ~~Phases 2 & 3~~ | ~~Optional `expected_points` coverage report table, SDK/API/CLI/error contracts, framework/HTTP/GraphRAG/dependency compatibility~~ | ~~`BF-011`, `BF-013`~~ | ~~`done`~~ | ~~`v0.3.8` git tag (TestPyPI deferred)~~ |
| ~~**`v0.3.9`**~~ | ~~Phases 4 & 5~~ | ~~`RunStore` header `judge_config`, concurrency/cache recovery, provider resilience, security/privacy audit, DX/docs/examples~~ | ~~`BF-008`~~ | ~~`done`~~ | ~~`v0.3.9` git tag (TestPyPI deferred)~~ |
| ~~**`0.4.0rc1`**~~ | ~~Local candidate~~ | ~~A01–A22, compatibility review and package verification~~ | ~~Includes BF-005 after the 0.3.9 tag~~ | ~~`done`~~ | ~~Local only~~ |
| ~~**`0.4.0rc2`**~~ | ~~TestPyPI RC2~~ | ~~BF-005/BF-006 prompt `2.4.0`, RC2 shadow benchmarks (`ragas 0.4.4` / `deepeval 4.3.7`), README/SVG refresh, TestPyPI publish & 12-cell matrix~~ | ~~[Verification](VALIDATION_PLAN.md#040rc2-shadow-benchmarks-prompt-240)~~ | ~~`done`~~ | ~~TestPyPI `0.4.0rc2` ([publish `50759065194`](https://github.com/devy52/kalibrag/actions/runs/50759065194)); 13/13 smoke matrix ([`50759553362`](https://github.com/devy52/kalibrag/actions/runs/50759553362))~~ |
| **`v0.4.0`** | Phase 6 | Tagged `v0.4.0` (`63402ce`, prompt `2.4.0`, [ADR-017](DECISIONS.md#adr-017)); live on TestPyPI (TestPyPI-only during beta) | RC2 matrix passed | `done` | Tag `v0.4.0` · TestPyPI [`50769446717`](https://github.com/devy52/kalibrag/actions/runs/50769446717) |
| **`v0.4.1`** | Phase 7 | Prompt `2.5.0` general verdict-boundary clarity ([ADR-018](DECISIONS.md#adr-018)) + disjoint 8-pair Fireworks holdout (`16/16` per mode) + local Qwen3 4B (`7/8` single-pass, `8/8` decoupled) | `BF-006` follow-up | `done` | `v0.4.1` git tag (`33fa88b`) · [Qwen 2.5.0](qwen-250-results.json) |
| **`v0.4.2`** | Phase 8 | `@nootxlm` `#193807/10` log + 4-shape `MarkdownReporter` coverage test + `report.py` verdict fallback fix, `pip-audit`/`bandit` verification, TestPyPI-only beta docs | `BF-012` / `BF-013` | `done` | `v0.4.2` (`f885338`) · TestPyPI [`50856542476`](https://github.com/devy52/kalibrag/actions/runs/50856542476) |
| **`v0.4.3`** | Audit fix | Fix false `covered` (`missing_proof_claim`, `ambiguous_proof_claim`, `invalid_verdict`, `claim_id`), runnable `prompt250_holdout.py`, README/SVG/GIF/docs sync, fresh TestPyPI smoke matrix | `BF-013` | `done` | `v0.4.3` (`b155ef9`) · TestPyPI [`50866254962`](https://github.com/devy52/kalibrag/actions/runs/50866254962) · 13/13 smoke [`50866773998`](https://github.com/devy52/kalibrag/actions/runs/50866773998) |
| ~~**`v0.4.4`**~~ | ~~Correctness + docs~~ | ~~Open `0.4.3` audit fixes (`A23`–`A25`), `expected_point_checks` cross-validation (`BF-017`), labels-only heuristic warning (`BF-018`), `git clone` install line (`BF-014`), benchmark defaults note (`BF-020`)~~ | ~~`A23`–`A25`, `BF-014`, `BF-017`, `BF-018`, `BF-020`~~ | ~~`done`~~ | ~~`d6d6e8a` (yanked on TestPyPI; carried into `v0.4.5`)~~ |
| ~~**`v0.4.5`**~~ | ~~DX & fixtures~~ | ~~Zero-key demo negative/abstention rows (`BF-015`), LangChain/LlamaIndex recipes (`BF-016`), multi-hop & cross-language fixtures (`BF-019`, `BF-023`), per-bucket salvaged counts (`BF-022`), `Qwen3.5-9B` prompt `2.5.0` check~~ | ~~`BF-015`, `BF-016`, `BF-019`, `BF-022`, `BF-023`~~ | ~~`done`~~ | ~~Local `dev/v0.4.5` (unpushed/unpublished)~~ |
| ~~**`v0.4.6`**~~ | ~~Phase 9~~ | ~~Dependency/integration checks (`accelerate`/`transformers`/RAGChecker/RefChecker, `BERTScore`/`TruLens`), Node 24 GH Actions bump + Python `3.14`, upgrade check, & per-stage judge latency (`BF-021`)~~ | ~~Audit step 7, `BF-021`~~ | ~~`done`~~ | ~~Local `dev/v0.4.6` (unpushed/unpublished)~~ |
| ~~**`v0.5.0`**~~ | ~~Phase 10~~ | ~~Variance-aware diffing (`BF-007`), temporal contradiction breakdown (`BF-009`), & GraphRAG `bridge_hop_coverage` (`BF-010`)~~ | ~~`BF-007`, `BF-009`, `BF-010`~~ | ~~`done`~~ | ~~Local `dev/v0.5.0` (unpushed/unpublished)~~ |

---

## `BF-*` Cross-Reference Matrix

| ID | Priority | Target Version | Phase | Target Modules | Verification Test / Artifact | Impl Status | Beta Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ~~`BF-001`~~ | ~~`P1`~~ | ~~`v0.3.7`~~ | ~~1.2~~ | ~~`kalibrag/core/report.py`~~ | ~~`tests/test_v037_beta_feedback.py` (two-cut-point + summary count)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-002`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.3~~ | ~~`kalibrag/evaluators/rag.py`, `kalibrag/judges/litellm_judge.py`~~ | ~~`tests/test_v037_beta_feedback.py` + `tests/test_prompt_integrity.py` (offline; live 4B check pending Layer 3)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-003`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.3~~ | ~~`kalibrag/evaluators/rag.py`~~ | ~~`tests/test_v037_beta_feedback.py` (decoupled Stage 1 context isolation + `possible_context_leakage` diagnostic)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-004`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.3~~ | ~~`kalibrag/evaluators/rag.py`~~ | ~~`tests/test_v037_beta_feedback.py` (paired conditional/dropped-condition diagnostic + decoupled mode)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-005`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.3~~ | ~~`kalibrag/evaluators/rag.py`~~ | ~~`tests/test_v037_beta_feedback.py` (empty/unrelated abstention `evidence_quote: null`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-006`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.3~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`, `tests/test_prompt_integrity.py`~~ | ~~`extraction_mode="decoupled"` + prompt `2.4.0` + `_modal_review()` deadline swaps + independent 16-pair Fireworks run (`32/32` per mode, [JSON](bf006-independent-16pair-results.json))~~ *(Phase 7/8 open: `single_pass` 4B misses & external 16-pair file)* | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-007`~~ | ~~`P2`~~ | ~~`v0.5.0`~~ | ~~Phase 10~~ | ~~`kalibrag/core/regression.py`, `kalibrag/cli.py`, `kalibrag/core/runner.py`~~ | ~~`tests/test_v050_phase10.py` (`ADR-019`, `repeats`, `classify_regressions`, `--bootstrap`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-008`~~ | ~~`P3`~~ | ~~`v0.3.9`~~ | ~~4.2~~ | ~~`kalibrag/core/run_store.py`~~ | ~~`tests/test_run_store.py` (effective `temperature`/`judge_config` + secret redaction)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-009`~~ | ~~`P3`~~ | ~~`v0.5.0`~~ | ~~Phase 10~~ | ~~`kalibrag/evaluators/rag.py`, `kalibrag/core/report.py`~~ | ~~`tests/test_v050_phase10.py` + live `Qwen3.5-9B` 3-case temporal holdout (`ADR-020`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-010`~~ | ~~`P3`~~ | ~~`v0.5.0`~~ | ~~Phase 10~~ | ~~`kalibrag/evaluators/graph.py`, `kalibrag/__init__.py`~~ | ~~`tests/test_v050_phase10.py` (`ADR-021`, `compute_bridge_hop_coverage`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-011`~~ | ~~`P2`~~ | ~~`v0.3.8`~~ | ~~2.4~~ | ~~`kalibrag/core/report.py`~~ | ~~`tests/test_v038_expected_points.py` (outside judge prompt & score invariant)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-012`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~1.4~~ | ~~`kalibrag/core/report.py`, `tests/test_v037_beta_feedback.py`~~ | ~~4-shape (+ truncated Row 2a) offline matrix; full Row 2b visual separation completes with `BF-011`/`BF-013` in `v0.3.8`~~ *(Phase 8 open: external `test_omission.py`)* | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-013`~~ | ~~`P2`~~ | ~~`v0.3.8`~~ | ~~2.4~~ | ~~`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`~~ | ~~Optional per-point coverage table in `report.md` (`omitted_from_answer` / `dropped_by_judge` / `failed_in_proof` / `hallucinated_in_proof` / `covered`)~~ *(Phase 8 open: external confirmation)* | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-014`~~ | ~~`P2`~~ | ~~`v0.4.4`~~ | ~~—~~ | ~~`README.md`, `kalibrag/cli.py`~~ | ~~Add `git clone` line before zero-key demo in `v0.4.4` (`kalibrag demo` CLI command optional later)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-015`~~ | ~~`P2`~~ | ~~`v0.4.5`~~ | ~~—~~ | ~~`examples/rag_example/`, `tests/fixtures/`~~ | ~~Add fabricated/unsupported answer + abstention to zero-key demo~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-016`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~—~~ | ~~`README.md`~~ | ~~Short LangChain LCEL & LlamaIndex `callable` adapter recipes~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-017`~~ | ~~`P1`~~ | ~~`v0.4.4`~~ | ~~—~~ | ~~`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`~~ | ~~Cross-check `expected_point_checks` text, excerpt, proof ID binding, & inherit proof verdict (`A23`/`A24`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-018`~~ | ~~`P2`~~ | ~~`v0.4.4`~~ | ~~—~~ | ~~`kalibrag/core/report.py`, `README.md`~~ | ~~Explicit warning that labels-only `expected_points` uses heuristic token matching~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-019`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~—~~ | ~~`tests/test_metric_correctness.py`~~ | ~~Multi-hop cross-chunk claim regression test~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-020`~~ | ~~`P3`~~ | ~~`v0.4.4`~~ | ~~—~~ | ~~`README.md`~~ | ~~Clarify judge model, `temperature`, and framework defaults in shadow benchmark table~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-021`~~ | ~~`P3`~~ | ~~`v0.4.6`~~ | ~~Phase 9~~ | ~~`kalibrag/core/judge_usage.py`, `kalibrag/core/report.py`~~ | ~~Per-document & aggregate judge wall-clock latency by stage (`tests/test_v046_phase9.py` + live `Qwen3.5-9B` check)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-022`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~—~~ | ~~`kalibrag/core/report.py`~~ | ~~Per-bucket breakdown of `salvaged_from_truncated_json` counts~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-023`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~—~~ | ~~`tests/test_metric_correctness.py`~~ | ~~Bidirectional English ↔ Hindi cross-language paraphrase grounding fixture~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-024`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`README.md`~~ | ~~Document `answer_correctness` cutoff guidance & illustrative 3-band example (`5a261fe`) + question-grouped calibration~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-025`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`kalibrag/evaluators/rag.py`, `docs/v080-answer-correctness-ab-results.json`~~ | ~~Promote `answer_correctness` prompt `2.0.0` (`ADR-027`, `12/16` vs `11/16` unseen holdout)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-026`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v080_phase_a.py`~~ | ~~Persist `answer_correctness` judge reasoning under `metadata["answer_correctness_reasoning"]` (`a48429b`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-027`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v080_phase_a.py`~~ | ~~Opt-in `verification_retries` (`0` default) on incomplete decoupled verification (`a48429b`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-028`~~ | ~~`P3`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`README.md`~~ | ~~Document Ollama `qwen3.5:9b` `presence_penalty: 0` tip (`a48429b`)~~ | ~~`done`~~ | ~~`fixed-local`~~ |
| ~~`BF-029`~~ | ~~`P3`~~ | ~~`v0.8.0`~~ | ~~—~~ | ~~`docs/VALIDATION_PLAN.md`~~ | ~~Row-by-row audit of 7 `RGB information_integration` misses (`7/7` missing 2nd fact from context; `ragas` `0.50` dilution)~~ | ~~`done`~~ | ~~`fixed-local`~~ |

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

## Audit repair plan

**Status** — `in_progress`. Steps 1–6 have local regression coverage for [A01–A21](BETA_FEEDBACK.md#internal-audit-findings). The 29 failing cases are now part of [44 passing tests](../tests/test_audit_repairs.py). See [validation evidence](VALIDATION_PLAN.md#audit-verification). Local wheel and sdist checks passed. Steps 7–8 remain open for optional model integrations, upgrades and external release validation.

### Work order and acceptance tests

Use one reviewable change per row, splitting further if necessary. Reproduce each case against the baseline, then land its regression test with the fix. Record the test name, before/after result and relevant commit in the paired tracker. Add a passing control alongside each failure mode. The [validation plan](VALIDATION_PLAN.md#audit-verification) defines shared checks.

| Done | Work and IDs | Implementation scope | Evidence required to close |
|---|---|---|---|
| ~~[x]~~ | ~~1. Proof integrity · A01, A02~~ | ~~Start in `judges/litellm_judge.py` and `evaluators/rag.py`. Separate extraction and verdict parsing. Match each verified claim to its locked claim and reject missing, extra, duplicate or changed entries. Preserve valid verdicts with harmless extra fields.~~ | ~~Both original false 1.0 cases fail safely. Verify sync, async, cache replay, ensemble members and reordered results. Preserve complete proofs, BF-005 abstentions and single-pass recovery warnings. Review [ADR-012](DECISIONS.md#adr-012) before changing behavior.~~ |
| ~~[x]~~ | ~~2. Quality gates · A05–A07~~ | ~~Validate finite bounds, percentiles 0–100 and failure rates 0–1 in `core/config.py`. Reject non-finite scores in pytest helpers. Share the run-level rule function between the runner and reports. Telemetry consumes runner failures.~~ | ~~All six report cases agree with the runner. The three invalid configurations fail before any judge call. Pytest sync and async reject NaN. Retain ADR-009 row versus run semantics and existing CLI exit codes.~~ |
| ~~[x]~~ | ~~3. Retrieval and graph metrics · A03, A04, A14, A15~~ | ~~Clear stale positional metadata on context replacement. Normalize graded IDs before both DCG calculations. Define zero credit for empty retrieval with known positives. Validate paths after trimming.~~ | ~~Replacement recall is 0, two-row NDCG is 0.5, numeric-ID NDCG is 1.0, blank paths earn no credit. Test absent labels separately. Document score denominators in TRD and ONTOLOGY.~~ |
| ~~[x]~~ | ~~4. Run comparisons · A08–A10~~ | ~~In `core/dataset.py`, `core/regression.py` and CLI, detect ambiguous IDs, error transitions, missing metrics and unmatched rows. Exclude volatile measurements from generated identity.~~ | ~~Both CLI comparison paths expose lost coverage and ambiguous pairs. A cost-only change still pairs. Explicit IDs remain stable. Test loading old RunStore snapshots and document migration before changing IDs. Keep BF-007 variance work deferred.~~ |
| ~~[x]~~ | ~~5. Input and configuration · A11–A13, A17, A20~~ | ~~Share offline validation for SDK, CLI and Runner. Reject empty runs, empty tracks and unequal columns. Recognize inline JSONL before path checks. Coerce nested labels consistently.~~ | ~~Cover lists and files, scalar broadcasting, URLs, missing files, nested labels and invalid extraction modes. Confirm validation makes zero provider calls.~~ |
| ~~[x]~~ | ~~6. Statistics and API parity · A16, A18, A19, A21~~ | ~~Correct F1 in `api.py`. Expose skipped frameworks and fail clearly when none can run. Store resolved ensemble settings with redaction. Route evaluator options through pytest helpers.~~ | ~~Inverted labels give F1 0. Test partial and total framework absence, redacted ensemble history matching reports, and two-stage sync and async assertions with custom judges.~~ |
| [ ] | 7. Dependencies and CI | Audit the actual resolved environments. Split benchmark pins from the core and Ragas profiles, reconcile requirements and extras, remove stale paper guidance and add Ruff to CI. Verify minimum supported versions before raising bounds. | Follow the dependency checks below. Record fresh install and upgrade results, audit output and any remaining limitations. |
| [ ] | 8. Release candidate | Reconcile all rows, repeat live proof and abstention controls, update migration notes, then resume Phase 6. | Record source revision, artifact hashes, test results and unresolved decisions. Use a distinct package version for changed artifacts. Keep publication and external verification separate. |

### Dependency checks

Start resolution work independently from step 1. Keep dependency changes separate from scoring patches so test differences can be attributed correctly.

- [x] Reproduce the Windows Python 3.12 comparison with and without constraints for `.[dev,ragas,text-metrics]`. Both passed 434 tests at the audit baseline. The constrained profile included flagged diskcache 5.6.3 and orjson 3.13.0. The fresh profile selected diskcache 5.6.4, omitted orjson and had no third-party advisory matches in that scan.
- [x] Regenerate and review the resolved profile. Tested candidates included LiteLLM 1.114.2, PyYAML 6.0.5, OpenAI 3.74.1 and langchain-openai 1.8.11. Recheck the full dependency tree after resolution.
- [ ] Investigate accelerate 0.31.0 and transformers 4.57.6 in the broader constraints. The full file returned 12 unique advisory IDs across four packages. Test benchmark integrations separately, including DeepEval, RAGChecker and TruLens. Add a real BERTScore smoke test where model downloads are available. Record skipped integrations explicitly.
- [ ] Check editable metadata and clean installs outside the checkout. The audited local distribution reported 0.3.6 while the source reported 0.3.9. Refresh the local installation separately from release version changes.

The rebuilt profile has 132 exact constraints. A fresh editable install passed `uv pip check` and the full suite. The constraints scan returned no known advisories. CI now runs Ruff and audits the resolved optional environment. RAGChecker 0.1.9 still resolves to accelerate 0.31.0 and transformers 4.57.6. RefChecker requires transformers below 5, so a dry run with transformers 5.10 or later failed resolution. RAGChecker is excluded from both development and benchmark installs until a compatible profile is verified. DeepEval is separate. BERTScore, TruLens and external comparison runs are pending.

**Live follow-up** — [Fireworks checks](VALIDATION_PLAN.md#fireworks-live-verification) passed 10/10 in decoupled mode and 10/10 in single-pass mode after prompt 2.2.0, up from 7/10 on the initial full checks. Ragas passed both live faithfulness controls. Dependency checks and the full 479-test run passed without skips on Python 3.12. Repeat on the packaged candidate and evaluate independent cases before release.

### Updating the living documents

For each change, update both beta files and [TASKS](TASKS.md) together. Record design choices and superseded behavior in [DECISIONS](DECISIONS.md). Update the relevant contracts, flows, guardrails, metric definitions, test instructions and module map when they change. Add user-visible behavior and migration notes to the README and changelog. Record evidence against the tested revision. Keep unverified release checks open.

## Local release candidate

The 0.4.0rc1 source includes A22 and the BF-005 fix from `a9c050d`. The old 0.3.9 distributions contain the earlier judge and RAG evaluator. Keep those artifacts separate. Build the candidate from a local commit and verify its wheel and sdist outside the checkout. Keep artifact hashes and the source commit in the local audit bundle. This step excludes Git tags, remote pushes and uploads.

The [migration notes](../README.md#upgrading-from-039-to-080) cover cache misses, failed incomplete proofs, stricter validation, labeled retrieval misses, changed automatic IDs and optional dependency changes. Final promotion still needs compatibility review, independent beta feedback and the cross-platform matrix. The rc1 artifacts remain tied to `a0d6f54`.

- ~~[x] Reproduce and repair A22. Verify the four threshold cases and the Ragas-enabled 483-test suite without skips.~~
- ~~[x] Run [fresh Fireworks controls](VALIDATION_PLAN.md#local-040rc1-verification) using unchanged prompt 2.2.0. Single pass passed 8/8, decoupled 7/8 on full checks, Ragas 2/2.~~
- ~~[x] Resolve the BF-005 follow-up in source after rc1. [ADR-015](DECISIONS.md#adr-015) separates incidental context from abstention evidence. [Validation](VALIDATION_PLAN.md#bf-005-follow-up) records the original failure, the Fireworks rerun, public QA pairs and the local Qwen 4B check.~~
- ~~[x] Isolate the BF-006 verification miss, compare the pilot and targeted prompts, and record [RC2 results](VALIDATION_PLAN.md#bf-006-modal-checks).~~
- ~~[x] Run the published 2.4.0 prompt with Qwen3 4B on the six modal examples plus separate deadline and approval probes. [Recorded outcomes](qwen-240-results.json) include the single-pass approval verdict miss.~~
- [ ] Phase 8 (`v0.4.2`) when received — verify the external tester's 16 pairs and the separate omission script.

### `v0.4.0` — Phase 6: Release Engineering & External Beta Milestone

- **Goal**: Gate the `v0.4.0` product-readiness release on verified cross-platform evidence, external testing, and clean provenance. (No new feature work.)
- **Tasks**:
  - ~~[x] Run local security/packaging suite on `v0.3.9` (`bandit -r kalibrag -ll`: `0 Medium/High`, `7 Low`; `pip-audit -r requirements.txt`: `No known vulnerabilities found`; `twine check --strict dist/*`: `PASSED`; `check-wheel-contents dist/kalibrag-0.3.9-py3-none-any.whl`: `OK`; `ruff check kalibrag tests` with `[tool.ruff.lint] select = ["E9", "F63", "F7", "F82", "F401", "F841"]`: **`All checks passed!`**; `pytest -q`: **`427 passed, 6 skipped in 24.57s`**).~~
  - ~~[x] [TestPyPI smoke workflow](https://github.com/devy52/kalibrag/actions/runs/50759553362) passed 12 installation cells and the real-framework integration job.~~
  - ~~[x] Complete live Layer 3 calibration on `fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash` (`temperature=0.0`, 10 cases × 2 modes): `single_pass` **`8/10`** (`10` calls, `16,843` tokens, `$0.0094`), `decoupled` initial **`9/10`** (`20` calls, `18,297` tokens, `$0.0150`) — surfaced real bug on `BF-005` (`empty_abstention`) in `decoupled` mode.~~
  - ~~[x] Fixed `BF-005` `decoupled` abstention handling (`_ABSTENTION_CLAIM_MARKERS` in `litellm_judge.py` + meta-abstention rule in `_CLAIM_VERIFICATION_PROMPT` in `rag.py` + offline regression test). Live re-verification of `BF005_empty_abstention` (`decoupled`): **`faithfulness=1.0`, `ungrounded_rate=0.0`, `evidence_quote=None`** (`2` calls, `1,876` tokens, `$0.0015`) — bringing effective `decoupled` score to **`10/10`** (with no false fails on faithful control).~~
  - [ ] Phase 8 (`v0.4.2`): External beta confirmation is deferred until contributors respond. The [maintainer replay](VALIDATION_PLAN.md#testpypi-rc2-verification) is tracked separately.
  - ~~[x] Produced `v0.4.0` migration notes (`README.md`, `CHANGELOG.md`), mode-guidance decision ([`ADR-017`](DECISIONS.md#adr-017)), security/verification summary, and local SHA-256 hashes ([`VALIDATION_PLAN.md`](VALIDATION_PLAN.md#local-040-release-preparation)).~~
  - ~~[x] Tag `v0.4.0` (`63402ce`), publish to TestPyPI ([`50769446717`](https://github.com/devy52/kalibrag/actions/runs/50769446717)). Production PyPI intentionally deferred until exiting beta.~~
- **Status**: `done` *(TestPyPI-only while in beta; `v0.4.1` / `v0.4.2` carry follow-ups)*

---

## Completed Phases (`v0.4.1` – `v0.4.3`)

### ~~Phase 7 (`v0.4.1`) — Small-Model Prompt & Independent Testing~~ *(done)*
- ~~[x] Improve `single_pass` prompt handling for small local models (`PROOF_PROMPT_VERSION = "2.5.0"`, [`ADR-018`](DECISIONS.md#adr-018): explicit modal-shift & conditional-bypass `CONTRADICTED` rules, zero probe leakage).~~
- ~~[x] Run broader independent unseen qualifier, deadline, condition, and scope/negation holdout ([`v041-prompt250-unseen-results.json`](v041-prompt250-unseen-results.json): Fireworks `deepseek-v4p1-flash`, `16/16` `single_pass` + `16/16` `decoupled`).~~
- ~~[x] Re-verified `single_pass` vs `decoupled` on local Qwen3 4B ([`qwen-250-results.json`](qwen-250-results.json): `decoupled` **`8/8`** exact verdicts, `single_pass` **`7/8`** recorded checks / **`6/8`** exact verdicts — approval bypass fixed to `CONTRADICTED`, `modal` shifted to `UNGROUNDED`, `new_strengthening` still missed). Keep `ADR-017` guidance (`decoupled` recommended for local 4B).~~

### ~~Phase 8 (`v0.4.2` – `v0.4.3`) — External Beta Closure & Audit Fixes~~ *(done)*
- ~~[x] Logged `@nootxlm`'s `0.4.0` replay (`HF Discuss #193807/10`), added `test_nootxlm_omission_four_shape_markdown_table`, and fixed false `covered` statuses in `report.py` (`0.4.2` verdict inheritance; `0.4.3` `claim_id` lookup + `missing_proof_claim` / `ambiguous_proof_claim` / `invalid_verdict`).~~
- ~~[x] Verified `pip-audit -r requirements.txt` (`No known vulnerabilities found`), `bandit -r kalibrag -ll -ii` (`0` Medium/High, `6` Low), and `13/13` TestPyPI `0.4.3` smoke jobs ([`50866773998`](https://github.com/devy52/kalibrag/actions/runs/50866773998)).~~

---

## Next Phases (`v0.4.4` → `v0.5.0+`)

### ~~`v0.4.4` — Correctness & Quick Docs Warnings~~ *(done)*
- ~~[x] Fix `A23`–`A25` (`report.py` missing claim / conflicting verdict, `prompt250_holdout.py` exit code + `MANIFEST.in`).~~
- ~~[x] **`BF-017` (`P1`)**: Cross-check `expected_point_checks` claim text, answer excerpt presence, proof ID binding, and always inherit the proof's actual verdict.~~
- ~~[x] **`BF-018` (`P2`)**: Warn in `report.md` and `README.md` that labels-only `expected_points` is heuristic token matching (`expected_point_checks` is reliable).~~
- ~~[x] **`BF-014` (`P2`)**: Add explicit `git clone` step before `examples/rag_example/config.yaml` in `README.md` *(optional `kalibrag demo` CLI command deferred unless needed)*.~~
- ~~[x] **`BF-020` (`P3`)**: Clarify judge model, `temperature`, and framework defaults in `README.md` shadow benchmark table.~~

### ~~`v0.4.5` — First-Run DX & Regression Fixtures~~ *(done locally on `dev/v0.4.5`)*
- ~~[x] **`BF-015` (`P2`)**: Add 1 fabricated/unsupported answer and 1 abstention to the zero-key demo (`examples/rag_example/`).~~
- ~~[x] **`BF-016` (`P3`)**: Add short LangChain LCEL & LlamaIndex `callable` adapter recipes to `README.md`.~~
- ~~[x] **`BF-019` (`P3`)**: Add multi-hop cross-chunk claim test in `tests/test_metric_correctness.py`.~~
- ~~[x] **`BF-022` (`P3`)**: Add per-bucket breakdown of `salvaged_from_truncated_json` recovered rows in `report.md`.~~
- ~~[x] **`BF-023` (`P3`)**: Add bidirectional English ↔ Hindi cross-language paraphrase grounding fixture in `tests/test_metric_correctness.py`.~~
- ~~[x] Local **`Qwen3.5-9B-UD-Q4_K_XL`** prompt `2.5.0` check (`docs/qwen35-9b-250-results.json`: `8/8` checks & `8/8` exact verdicts in both modes).~~

### ~~Phase 9 (`v0.4.6`) — Optional Integrations, Dependencies & Judge Latency Telemetry~~ *(done locally on `dev/v0.4.6`)*
- ~~[x] Resolve or isolate `accelerate 0.31.0` / `transformers 4.57.6` / `RAGChecker 0.1.9` / `RefChecker` (`transformers<5`) dependency conflicts (`requirements-benchmarks.txt` updated; dry-run confirmed conflict with `bert-score==0.3.13` / `transformers==5.27.1`).~~
- ~~[x] Verify `BERTScore` and `TruLens` dependency resolution (`uv` dry-run only; no multi-GB weights or live TruLens API runs) and Python `3.12.14` `.[dev,ragas,text-metrics]` (`538 passed, 0 skipped`; unfixed upstream `ragas 0.4.4 -> pillow 13.0.0` `CVE-2026-137940` noted; core `requirements.txt` clean).~~
- ~~[x] Verify clean outside-checkout upgrade (`0.4.3 → local dev/v0.4.6` wheel: `RunStore` compatible, clean one-time `FileCache` miss from Wave 2 `cache_key`) and bump GH Actions to Node 24 + Python `3.14` CI matrix.~~
- ~~[x] **`BF-021` (`P3`)**: Track and report per-document and aggregate (`mean`/`p50`/`p95`) judge wall-clock latency by stage (`extraction` vs `verification` etc.) in `report.md`, `HTMLReporter`, `JSONReporter`, `RunStore`, SDK, and CLI (live `Qwen3.5-9B` check recorded in [VALIDATION_PLAN.md](VALIDATION_PLAN.md)).~~

### ~~Phase 10 (`v0.5.0`) — Deferred Post-`v0.4.0` Metrics Backlog~~ *(done locally on `dev/v0.5.0`)*

> See [ROADMAP_1_0.md](ROADMAP_1_0.md) for the full `v0.6.0` → `v1.0.0` milestone breakdown, API freeze contract, and production PyPI exit gates.

| ID | Priority | Summary | Status / Commit |
| :--- | :--- | :--- | :--- |
| ~~`BF-007`~~ | ~~`P2`~~ | ~~Multi-run judge variance / "within noise" band in `detect_regressions()` / `compare`~~ | ~~`fixed-local` (`e62ee50`, `ADR-019`)~~ |
| ~~`BF-009`~~ | ~~`P3`~~ | ~~Split `contradiction_rate` into pure fabrication vs. stale/superseded temporal context~~ | ~~`fixed-local` (`64ab097`, `ADR-020`)~~ |
| ~~`BF-010`~~ | ~~`P3`~~ | ~~Separate GraphRAG entity-bridging hop coverage from direct lexical chunk recall~~ | ~~`fixed-local` (`32a13c5`, `ADR-021`)~~ |

---

## Per-Version Bump Checklist

Run on each bump (`v0.3.7`, `v0.3.8`, `v0.3.9`, `v0.4.0`), matching [TASKS.md](TASKS.md):

1. Bump version in `pyproject.toml` and `kalibrag/__init__.py`.
2. Update `README.md` (install version, `Live checks` scores/tables, `Status`), regenerate `docs/assets/kalibrag-validation.svg` and `docs/assets/kalibrag-demo.gif`, and update `CHANGELOG.md`, `docs/TASKS.md`, `docs/BETA_FEEDBACK.md`, `docs/BETA_FEEDBACK_IMPLEMENTATION.md`, `docs/CODEBASE_MAP.md`, `docs/VALIDATION_PLAN.md`, and `docs/DECISIONS.md` (if any ADR applies).
3. Run focused + full `.venv` `pytest`, `pyright`, `bandit`, and `ruff`.
4. Rebuild `dist/` wheel + sdist and audit bundle + `.sha256`; remove superseded bundles/dists.
5. Verify clean working tree, tag version, commit, and push to `origin/main`.
6. **Only after explicit user approval**, dispatch `publish.yml` (`target=testpypi`) and `testpypi-smoke.yml`; record live run URLs here. Never auto-publish on a version bump.

---

## `v0.4.0` Release Readiness Tracker (`8/15`)

- [x] All threshold and metric correctness issues resolved *(local/RC2 verified; known `single_pass` 4B misses documented in `ADR-017`, scheduled for `v0.4.1`)*
- [ ] No known metric inflation or misleading pass/fail behavior *(external `test_omission.py` / 16-pair confirmation deferred)*
- [x] Public API and CLI contracts validated
- [ ] Sync and async execution tested
- [ ] Supported framework integrations independently tested *(CI `real-framework-integrations` passed; external beta deferred)*
- [ ] HTTP adapter behavior validated
- [ ] Caching and concurrency tested
- [x] Provider failure and retry behavior tested *(RC2 benchmarks confirmed all errors were reasoning-token exhaustion; zero auth/network errors)*
- [x] Security and privacy audit completed *(`bandit -r kalibrag -ll -ii`: `0` Medium/High, `6` Low)*
- [x] Documentation and runnable examples completed *(README audit, `ADR-017`, `CHANGELOG.md`, `VALIDATION_PLAN.md`)*
- [x] Windows, Ubuntu and macOS installation verified
- [x] Python 3.10–3.13 installation smoke checks passed
- [ ] TestPyPI artifacts independently verified *(maintainer verified; external confirmation deferred)*
- [ ] External developer beta completed *(deferred until contributors respond)*
- [x] Clean source-to-artifact provenance established *(TestPyPI `50759065194`, smoke `50759553362`, local `0.4.0` SHA-256 in `VALIDATION_PLAN.md`)*

---

## Verification & Status Notes

- **Historical baseline** — `v0.3.6` at `02a06e5` preceded the beta fixes. The internal audit baseline is `a9c050d`, two commits after the `v0.3.9` tag. See [audit verification](VALIDATION_PLAN.md#audit-verification).
- **Unverified**: Remote CI/TestPyPI run URLs for `v0.3.6` were `null` at the 2026-12-14 audit and have not been re-checked. External repro fixtures offered by `@nootxlm`, `@nickzoomer`, and `@shizhen-yi` are not yet committed to `tests/`.
