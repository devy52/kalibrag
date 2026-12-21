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

## Internal audit regressions

Run `python -m pytest -q tests/test_audit_repairs.py` from the checkout. Use an editable install in the same environment so CLI subprocesses read the same cache version. Run `ruff check kalibrag tests` and check the resolved constrained environment with `pip-audit --skip-editable`. Keep benchmark packages in a separate environment. The optional CI suite covers Ragas and text metrics.

## Ragas and live Fireworks checks

Use the constrained Python 3.12 profile above. The first two checks below run locally. The last command sends synthetic prompts to Fireworks and incurs API charges. Provide `FIREWORKS_API_KEY` in the environment or an ignored root `.env` file. Run from the repository root.

```powershell
python -m pytest -v -rs tests/test_ragas_backed.py tests/test_v030_audit_fixes.py tests/test_v034_hardening.py -k ragas
python -m pytest -q -rs --junitxml=verification.xml
python examples/fireworks_eval.py --live
```

Use `python examples/fireworks_eval.py --live --suite rc1` to run the eight additional synthetic cases in both modes plus two Ragas controls. This is a separate billable run. Keep the development and candidate results separate. Neither suite tests a local 4B model.

Expect eight targeted passes and zero full-suite skips in this profile. Use `--mode single_pass`, `--mode decoupled` or `--mode ragas` to limit paid reruns. The live script exits nonzero on a failed check. Keep the local JUnit file out of commits.
