# TESTS-INSTRUCTIONS.md — Test, Type-Check, & Build Runbook

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Python Virtual Environment

Use `.venv` for routine development and static checks. The default profile can skip six RAGAS tests. For release verification, use the separate Python 3.12 profile below.
- **Python**: `.venv\Scripts\python.exe`
- **Pytest**: `.venv\Scripts\pytest.exe`
- **Pyright**: `.venv\Scripts\pyright.exe`

---

## 2. Verification Commands

Run the development suite and inspect skips.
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

### Release verification with all optional tests

After the constrained install and `pip check` succeed, CI runs Pyright, the zero-skip test suite and finally `pip-audit`. Each check can fail the job. A failed type check or test does not suppress the remaining checks unless the run is cancelled.

**Temporary advisory exception ([ADR-026](DECISIONS.md#adr-026), expires `2027-01-27`):** `optional-extras-verification` temporarily passes `--ignore-vuln CVE-2026-137940` solely for optional `ragas 0.4.4 -> pillow 13.0.0` (no upstream fix on PyPI yet). All other advisories and all core/static security checks remain blocking, and CI automatically fails after `2027-01-27` if unpatched. When a patched Pillow ships: update `constraints.txt`, remove `--ignore-vuln CVE-2026-137940` and the date check in `.github/workflows/ci.yml`, and rerun tests and audits. Do not extend automatically without an explicit risk reassessment.

From the repository root, use a separate Python 3.12 environment for RAGAS 0.4.4 and text metrics. All six optional tests must run. The optional dependency Pillow 13.0.0 has an open advisory (CVE-2026-137940). Keep this profile isolated and recheck for a patched release.

```powershell
py -3.12 -m venv _local_archive/full-tests
$full = ".\_local_archive\full-tests\Scripts\python.exe"
& $full -m pip install -c constraints.txt -e ".[dev,ragas,text-metrics]"
& $full -m pip check
& $full -m pytest -q -rs
```

## Internal audit regressions

Run `python -m pytest -q tests/test_audit_repairs.py` from the checkout. Use an editable install in the same environment so CLI subprocesses read the same cache version. Run `ruff check kalibrag tests` and check the resolved constrained environment with `pip-audit --skip-editable`. Keep benchmark packages in a separate environment. The optional CI suite covers Ragas and text metrics.

## Ragas and live Fireworks checks

For the [BF-006 checks](VALIDATION_PLAN.md#bf-006-modal-checks), replace `--suite evidence` with `--suite modal` in the commands below. Preserve the three matched controls and report both extraction modes. Fireworks Ragas uses the first changed and unchanged pair. The local Qwen run uses the two KalibRAG modes.

To refresh the README assets from the repository root, run `python tools/render_validation.py` after updating the live check records. On Windows with PowerShell 7 run `./tools/render-demo.ps1 -Cli .venv/Scripts/kalibrag.exe` using an installed checkout. Confirm the CLI version, complete command descriptions and the final four-second hold. Keep original cross-framework results separate until the same datasets and judges are rerun.

Use the constrained Python 3.12 profile above. Activate it first or replace `python` with `& $full` in PowerShell. The first two checks below run locally. The last command sends synthetic prompts to Fireworks and incurs API charges. Provide `FIREWORKS_API_KEY` in the environment or an ignored root `.env` file. Run from the repository root.

```powershell
python -m pytest -v -rs tests/test_ragas_backed.py tests/test_v030_audit_fixes.py tests/test_v034_hardening.py -k ragas
python -m pytest -q -rs --junitxml=verification.xml
python examples/fireworks_eval.py --live
```

Use `python examples/fireworks_eval.py --live --suite rc1` to run the eight additional synthetic cases in both modes plus two Ragas controls. This is a separate billable run. Keep the development and candidate results separate. Neither suite tests a local 4B model.

Expect eight targeted passes and zero full-suite skips in this profile. Use `--mode single_pass`, `--mode decoupled` or `--mode ragas` to limit paid reruns. The live script exits nonzero on a failed check. Keep the local JUnit file out of commits.

### BF-005 follow-up

The following two Fireworks commands are billable. For the second command, save the [pinned HaluEval QA file](https://huggingface.co/datasets/pminervini/HaluEval/resolve/12a856119f03975a94509091e8cada3e6be6ead7/qa/data-00000-of-00001.parquet) under `_local_archive/`. The script verifies its digest before reading the first four answer pairs. The Ragas comparison uses the first pair. These labels measure QA agreement and may differ from passage support.

```bash
python examples/fireworks_eval.py --live --suite evidence
python examples/fireworks_eval.py --live --suite halueval --parquet _local_archive/data-00000-of-00001.parquet
```

For a local check, run the following commands with the model path adjusted to your installation. Leave the first process open while running the other commands in another terminal. The `--local` flag selects the loopback API and a placeholder credential. Omission of this flag selects paid Fireworks calls.

```bash
llama-server -m Qwen3-4B-Instruct-2507-Q4_K_M.gguf --host 127.0.0.1 --port 18085 -c 4096 -t 4 -np 1 --alias qwen3-4b --no-webui
python examples/fireworks_eval.py --live --local --suite evidence --mode decoupled
python examples/fireworks_eval.py --live --local --suite evidence --mode single_pass
```

<a id="benchmark-070"></a>
## Reproducing the 0.7.0 calibration run

Use Python 3.12 with the constrained RAGAS and text extras for the full test suite. Run `python -m pytest -q -rs` and verify that the six optional tests ran. The dry run uses the bundled holdout offline. The second command incurs Fireworks charges and needs `FIREWORKS_API_KEY` plus the frozen RAGBench file in the local archive. Verify its SHA-256 against [the recorded hashes](v070-benchmark-results.json). Omit `--extra-dataset` to evaluate only the holdout.

```bash
python examples/v070_benchmark_suite.py --mode dry-run
python examples/v070_benchmark_suite.py --mode calibration --workers 10 --max-tokens 16384 --extra-dataset _local_archive/benchmarks_v034/ragbench_60.jsonl --checkpoint-dir _local_archive/new070 --output _local_archive/new070/cal.json
```

Use a fresh directory for independent runs. Reusing the directory resumes matching checkpoints, including recorded failures. Keep partial failures in ITT. See [ADR-024](DECISIONS.md#adr-024). Inspect errors before promoting results into docs. Keep the local Qwen run and its original provenance. Regenerate both SVGs with `python tools/render_benchmark.py` and `python tools/render_validation.py`.

<a id="shadow-070"></a>
## Reproducing the isolated RAGChecker comparison

**Offline check.** From a checkout with KalibRAG installed, recompute the matched statistics and check both frameworks' evaluated counts and ITT accuracy. The committed file contains the 60 IDs, binary labels and scores for this pair. A missing score is JSON `null`. The command requires neither the original prompts nor an API key.

```bash
python examples/v070_benchmark_suite.py --verify-ragchecker docs/v070-benchmark-results.json
```

Expected result for the recorded run is 52 matched judgments. This verifies the arithmetic on the saved scores. It cannot verify the judge responses independently.

**Live rerun.** These commands incur Fireworks charges. Set `FIREWORKS_API_KEY` and supply the original frozen JSONL files and `dataset_manifest.json` in `_local_archive/benchmarks_v034`. These inputs are outside Git. Verify the SHA-256 digests against the [release evidence](VALIDATION_PLAN.md). Run from the checkout with Python 3.12 and uv. The following PowerShell commands use separate environments for the five main frameworks and RAGChecker. The pinned versions reproduce the recorded configuration. The dependency sets were checked with `uv pip install --dry-run`.

```powershell
uv venv --python 3.12 _local_archive/shadow-main
uv venv --python 3.12 _local_archive/shadow-rc
$main = ".\_local_archive\shadow-main\Scripts\python.exe"
$rc = ".\_local_archive\shadow-rc\Scripts\python.exe"
uv pip install --python $main -e . litellm==1.80.0 ragas==0.4.4 deepeval==4.3.7 trulens==2.17.2 trulens-providers-openai==2.17.2
uv pip install --python $rc -e . litellm==1.115.1 ragchecker==0.1.9 refchecker==0.2.17
$run = "_local_archive/shadow-070-new"
& $main examples/v070_benchmark_suite.py --mode shadow --checkpoint-dir "$run/main" --output "$run/results.json"
if ($LASTEXITCODE) { throw "Main benchmark failed" }
& $rc examples/v070_benchmark_suite.py --mode shadow --datasets ragbench_60 --frameworks ragchecker --checkpoint-dir "$run/rc" --merge-into "$run/results.json"
if ($LASTEXITCODE) { throw "RAGChecker merge failed" }
& $main examples/v070_benchmark_suite.py --verify-ragchecker "$run/results.json"
```

Use a new `$run` for a fresh evaluation. Reusing it resumes cached calls. The second run updates the first JSON atomically. It needs the new comparison rows from the first run. Older aggregate-only outputs must be regenerated. Keep model, endpoint, temperature, token budget, prompt, KalibRAG version and dataset hashes identical. The isolated RAGChecker run records its LiteLLM version separately. Inspect error rates before promoting new numbers. Live scores may vary.
