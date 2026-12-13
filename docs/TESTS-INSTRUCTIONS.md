# TESTS-INSTRUCTIONS.md — Test, Type-Check, & Build Runbook

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Python Virtual Environment

Always run Python checks using the project virtual environment at `.venv`:
- **Python**: `.venv\Scripts\python.exe`
- **Pytest**: `.venv\Scripts\pytest.exe`
- **Pyright**: `.venv\Scripts\pyright.exe`

---

## 2. Core Package Verification (Implemented `v0.3.1`)

Run the full package test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -rs -q
```

Run with coverage reporting:
```powershell
.\.venv\Scripts\python.exe -m pytest --cov=kalibrag --cov-report=term-missing
```

Run static type verification (`0 errors, 0 warnings, 0 informations` via `pyrightconfig.json`):
```powershell
.\.venv\Scripts\pyright.exe
```

Verify isolated wheel and sdist builds:
```powershell
.\.venv\Scripts\python.exe -m build
```

Reproduce the jointly verified optional-dependency environment (`pip check` clean):
```powershell
pip install -c constraints.txt -e ".[dev,ragas,text-metrics]"
pip check
```

---

## 3. Planned Service & Dashboard Verification Gates

- **Service API & Security Tests** (once Features 1–4 land):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/service/ -rs -q
  ```
- **Frontend Build & Type Check** (once Features 5–6 land in `web/`):
  ```powershell
  Push-Location web; npm ci; npx tsc --noEmit; npm run build; Pop-Location
  ```
