# VALIDATION_PLAN.md — Library Verification Matrix

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

This document defines the automated verification matrix for `kalibrag v0.3.2`. The printed `strict` faithfulness score is a decision rule, not a calibrated probability; statistical calibration helpers live in `kalibrag.core.calibration`, and graph/span tracks are diagnostic rather than release gates.

## Automated Verification Matrix

| Layer | Scope | Command | Pass Criterion |
|---|---|---|---|
| **Static Types** | `kalibrag/` and `tests/` | `.\.venv\Scripts\pyright.exe` | `0 errors, 0 warnings, 0 informations` |
| **SDK & API Parity** | `evaluate`, `aevaluate`, `compare`, `EvaluationResult` | `pytest tests/test_api.py` | Safe gateway routing, thresholds, persistence, reports |
| **CLI Ergonomics** | `--version`, `validate`, `run`, `assert`, `compare`, `diff`, `runs`, `cache` | `pytest tests/test_cli.py` | Exit codes `0`/`1`/`2`/`3`, offline validation, `runs show|delete` |
| **Async `pytest` Helpers** | `assert_*` and `aassert_*` | `pytest tests/test_pytest_plugin.py` | Sync/async threshold pass/fail assertions |
| **Full Suite & Packaging** | All library modules + wheel/sdist build | `pytest tests/`, `python -m build` | `0 failed, 0 skipped`, clean wheel & sdist smoke tests |
