# TESTS-INSTRUCTIONS.md — Test, Type-Check, & Build Runbook

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Python Virtual Environment

Always run Python checks using the project virtual environment at `.venv`:
- **Python**: `.venv\Scripts\python.exe`
- **Pytest**: `.venv\Scripts\pytest.exe`
- **Pyright**: `.venv\Scripts\pyright.exe`

---

## 2. Verification Commands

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

Verify isolated wheel and sdist builds and pre-publish packaging/security audits:
```powershell
.\.venv\Scripts\bandit.exe -r kalibrag -ll -ii
.\.venv\Scripts\python.exe -m build
.\.venv\Scripts\twine.exe check --strict dist/*
.\.venv\Scripts\check-wheel-contents.exe dist/*.whl
```

Reproduce the jointly verified optional-dependency environment (`pip check` clean):
```powershell
pip install -c constraints.txt -e ".[dev,ragas,text-metrics]"
pip check
```
