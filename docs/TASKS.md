# TASKS.md — Library Refinement Plan & Session Handoff

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## Current State / Next Step

- **Current State**: Features 1–5 complete for `kalibrag v0.3.2` (`compare()` safe gateway routing, SDK parity, CLI `--version`/`validate`/`runs show|delete`, async `aassert_*` pytest helpers, PyPI `publish.yml`).
- **Next Step**: Release `v0.3.2` and continue with `v0.3.3` comparison telemetry and pre-publish audit hardening.

---

## `v0.3.2` Completed Workstream

1. **Feature 1 — Strip Web/Service Specs from `docs/` & Repo Configs** (`done`): Removed `API-SPEC.md` / `UI-SPEC.md`, aligned `docs/` & `.env.example` / `.gitignore` to the pure Python library.
2. **Feature 2 — Fix `kalibrag.compare()` Default Model & Gateway Routing** (`done`): Defaulted `judge_model="gpt-4o-mini"` and `api_base=None` (no NVIDIA NIM fallback).
3. **Feature 3 — Python SDK Parity (`evaluate`, `aevaluate`, `EvaluationResult`)** (`done`): Added `thresholds`, `evaluator_config`, `cache_dir`, `save_run`, `run_id`, `runs_dir`, `EvaluationResult.passed`, `threshold_failures`, `save_report()`, and top-level `EvalConfig`/`ThresholdConfig` exports.
4. **Feature 4 — CLI Ergonomics (`--version`, `validate`, `runs show|delete`)** (`done`): Added `RunStore.delete()`, `kalibrag --version`, zero-token `kalibrag validate --config ...`, and `kalibrag runs show|delete <run_id>`.
5. **Feature 5 — Async `pytest` Helpers & PyPI Release Workflow (`v0.3.2`)** (`done`): Added `aassert_faithful`, `aassert_rag_quality`, `aassert_graph_grounded`, updated `CHANGELOG.md` + `README.md`, and added `.github/workflows/publish.yml`.
