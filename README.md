# kalibrag

> **Repository navigation**: `docs/README.md` · `docs/PRD.md` · `docs/TRD.md` · `docs/ARCHITECTURE.md` · `docs/DESIGN.md` · `docs/FLOWS.md` · `docs/GUARDRAILS.md` · `docs/ONTOLOGY.md` · `docs/CODEBASE_MAP.md` · `docs/DECISIONS.md` · `docs/TASKS.md` · `docs/TESTS-INSTRUCTIONS.md`

A reusable evaluation framework for RAG, agentic, and LLM systems. Write one
adapter and one dataset per project instead of a new eval suite every time.

Run the five-row offline showcase (3 faithful, 1 contradicted, 1 honest abstention) immediately after `pip install` — zero `git clone` and zero API keys:

```console
$ kalibrag demo
KalibRAG Offline Demo (5 examples: 3 faithful, 1 contradicted, 1 honest abstention; zero API keys)
Aggregate scores:
  latency_ms: 0.0ms
  faithfulness: 0.800
  context_precision: 0.800
  answer_relevancy: 1.000
```

Pass `--dir ./kalibrag-demo` (or `--keep`) to write `config.yaml`, `dataset.jsonl`, and `report.md`. From a source checkout (`git clone https://github.com/devy52/kalibrag.git && cd kalibrag`), you can also run `kalibrag run --config examples/rag_example/config.yaml --isolated`.

## Contents

- [Upgrading from 0.3.9 to 0.8.0](#upgrading-from-039-to-080)
- [Why](#why)
- [Install](#install)
- [Live checks](#live-checks)
- [Shadow benchmarks](#shadow-benchmarks)
- [Documentation](#documentation)
- [Getting started, step by step](#getting-started-step-by-step)
- [File formats](#file-formats)
- [Metric reference](#metric-reference)
- [Computing every possible metric](#computing-every-possible-metric)
- [Report formats](#report-formats)
- [CLI](#cli)
- [Caching & Isolated Execution](#caching--isolated-execution)
- [Run Storage & Historical Diffing](#run-storage--historical-diffing-kalibrag-diff)
- [Data Handling & Privacy](#data-handling--privacy)
- [Optional: Ragas-backed RAG evaluator](#optional-ragas-backed-rag-evaluator)
- [Python SDK (`kalibrag.api`)](#python-sdk-kalibragapi)
- [Statistical Calibration, Comparison Metrics, & Pytest CI Helpers](#statistical-calibration-comparison-metrics--pytest-ci-helpers)
- [Extending kalibrag](#extending-kalibrag)
- [Contract stability](#contract-stability)
- [Status](#status)
- [Contributing](#contributing)
- [License](#license)

## Upgrading from 0.3.9 to 0.8.0

- **`v0.8.0` (branch `dev/v0.8.0`, Production Hardening, Beta Fixes & `1.0` Docs):** Hardens core reliability and completes `BF-024`–`BF-029` while keeping `PROOF_PROMPT_VERSION = "2.5.0"` frozen (latest published TestPyPI release remains `0.7.0`):
  - **Dependency & security hygiene:** Bumped `pillow==13.1.0` in `constraints.txt`, clearing `CVE-2026-137940` (`ADR-026` superseded; strict `pip-audit` restored in CI). Added weekly `.github/dependabot.yml` monitoring.
  - **Beta field-audit fixes (`BF-024`–`BF-029`):** Illustrative 3-band `answer_correctness` cutoff example + ERB question-grouped calibration (`BF-024`); promoted `ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"` (`ADR-027`, `12/16` vs `11/16` unseen `Qwen3.5-9B` holdout); persisted `metadata["answer_correctness_reasoning"]` (`BF-026`); added opt-in `verification_retries` (`0` default) on incomplete decoupled verification (`BF-027`); documented Ollama `qwen3.5:9b` `presence_penalty: 0` tip (`BF-028`); audited all 7 `RGB information_integration` misses (`BF-029`).
  - **Fuzzing, soak & hardening:** Added `hypothesis>=6.100` to `[dev]` (`tests/test_v080_fuzz.py`, fixing `UnicodeDecodeError` in `FileCache.get_entry()` and strict list validation in `to_eval_examples()`), `N=2,000` sync/async + cancellation soak (`tests/test_v080_soak.py`), automated docs link/anchor CI test (`tests/test_docs_links.py`), and [Migration Guide, SemVer Policy, Extension Cookbook & Troubleshooting](docs/MIGRATION_AND_EXTENSIONS.md).
- **`v0.7.0` (TestPyPI beta, Full Empirical Benchmark & Calibration Refresh):** Refreshes all headline shadow benchmarks, unseen holdout calibration curves, and README SVGs from committed `v0.7.0` JSON artifacts (`PROOF_PROMPT_VERSION = "2.5.0"` frozen, zero prompt tuning):
  - **Reproducible runner & disjoint 24-row unseen holdout:** Added `examples/v070_benchmark_suite.py` (SHA-256 manifest verification, resumable checkpointing, `IsotonicCalibrator` / `ConformalCalibrator` / `ppi_confidence_interval`, isolated framework merging) and `examples/v070_unseen_holdout.jsonl` (`multi_hop` / `abstention` / `temporal`, 8 each, 4/4 label balance).
  - **6-framework shadow benchmark refresh ([`docs/v070-benchmark-results.json`](docs/v070-benchmark-results.json)):** Reran `RAGBench N=60`, `RGB N=60`, and `FRAMES N=50` uncached on Fireworks `deepseek-v4p1-flash` (`temperature=0.0`) across `kalibrag`, `zero_shot`, `ragas 0.4.4`, `trulens 2.17.2`, `deepeval 4.3.7`, plus isolated `ragchecker 0.1.9` on `RAGBench N=60`. Retires the `0.4.0rc2` / prompt `2.4.0` headline numbers.
  - **Cloud vs. local `Qwen3.5-9B` calibration matrix ([`docs/v070-calibration-results.json`](docs/v070-calibration-results.json)):** Evaluated `single_pass` vs. `decoupled` with raw→isotonic ECE/Brier, conformal coverage, PPI 95% CI, USD cost, and `BF-021` stage latency.
- **`v0.6.0` (local, Pre-`1.0` Ergonomics & Schema Audit):** Final pre-`1.0` contract cleanup before the `v0.9.0` API freeze (`PROOF_PROMPT_VERSION = "2.5.0"` unchanged):
  - **Zero-clone `kalibrag demo` (`BF-014`, `ADR-022`):** Bundles the 5-row recorded showcase inside `kalibrag/data/demo/` (via `importlib.resources`). Run `kalibrag demo` anywhere with zero `git clone`, zero API keys, and zero stray files (`--dir <path>`, `--keep`, `--overwrite` write reproducible files).
  - **Standalone `build_normalized_context` metadata guard:** Adds `prepare_shared_eval_inputs()` (exported at `kalibrag.prepare_shared_eval_inputs`) returning `(shared_ctx, safe_meta)` with `include_graph_facts_in_prompt = False` on a shallow copy so standalone `RagEvaluator` calls cannot accidentally re-inject `metadata["graph_facts_retrieved"]`. Reused by `kalibrag.compare()`.
  - **Pre-`1.0` schema & config audit (`ADR-023`):** Adds `schema_version = "1.0"` to `RunStore.save()` (legacy `v0.3.x`–`v0.5.0` snapshots load cleanly as `"0.x-legacy"`; corrupt snapshots raise `ValueError`), adds self-describing `schema_version = "v3"` to `FileCache.set()` entries (`cache_key()` unchanged), generalizes the boolean coercion guard in `EvalConfig` to `max_concurrency` alongside `repeats`, and prints `Schema` in `kalibrag runs show`.
- **`v0.5.0` (local, Phase 10):** Resolves all deferred post-`0.4.0` beta items (`BF-007`, `BF-009`, `BF-010`) with zero prompt changes (`PROOF_PROMPT_VERSION = "2.5.0"` unchanged):
  - **Variance-aware diffing (`BF-007`, `ADR-019`):** Opt-in `repeats: int = 1` (`EvalConfig`, `evaluate()`, `aevaluate()`, CLI `--repeats`) bypasses cache when `> 1` and records `repeat_stats` + `repeat_summary`. `classify_regressions()` / `summarize_metric_significance()` and CLI `diff`/`compare` `--noise-tolerance` + `--bootstrap` label sub-noise unit deltas `"within_noise"` while keeping `example_error` and finite→`NaN` regressions fail-closed.
  - **Temporal contradiction diagnostic (`BF-009`, `ADR-020`):** Advisory `rag_diagnostics.contradiction_breakdown` splits `CONTRADICTED` claims into `stale_context_conflict` vs. `direct_fabrication_or_conflict` (`stale_contradiction_rate`, `direct_contradiction_rate`) from optional temporal `context_metadata` and `reference_date`.
  - **GraphRAG bridge-hop coverage (`BF-010`, `ADR-021`):** Deterministic `bridge_hop_coverage` metric in `GraphEvaluator` (exported as `kalibrag.compute_bridge_hop_coverage`) measuring intermediate bridge-entity edge connectivity across `gold_paths` of length `>= 3`.
- **`v0.4.6` (local, Phase 9):** Adds additive per-document and aggregate (`mean`/`p50`/`p95`) judge wall-clock latency by stage (`judge_latency` across `extraction`/`verification`/`faithfulness`/`context_precision`/`context_recall`/`answer_relevancy`/`answer_correctness`, isolated from `judge_usage` and SUT `latency_ms`; `BF-021`), upgrades GitHub Actions to Node 24 runtimes with Python `3.14` CI coverage, and records Phase 9 optional-profile & dependency checks (`538 passed, 0 skipped` on Python `3.12.14` with `ragas 0.4.4`; core `requirements.txt` `0` advisories; note one unfixed upstream transitive advisory `ragas 0.4.4 -> pillow 13.0.0` `CVE-2026-137940`, not invoked by `kalibrag`).
  - **Cache-key migration note (`<= 0.4.3` → `0.4.5`/`0.4.6`/`0.5.0`):** Audit Wave 2 (`3b23e4e`) switched `FileCache` keys from pipe-delimited string concatenation to canonical JSON arrays to prevent collisions. Upgrading from `0.4.3` triggers a clean one-time cache miss (re-populating entries cleanly), while existing `RunStore` snapshots load and diff without changes.
- **`v0.4.5` (local, carries yanked `0.4.4` fixes):** Expands the zero-key demo to 5 rows (3 faithful + 1 contradicted + 1 abstention, `BF-015`), adds LangChain LCEL & LlamaIndex `callable` adapter recipes (`BF-016`), adds per-bucket & pass/fail breakdown for `salvaged_from_truncated_json` rows in `report.md` (`BF-022`), adds multi-hop (`BF-019`) and bidirectional EN↔HI (`BF-023`) regression fixtures, and verifies local **`Qwen3.5-9B-UD-Q4_K_XL`** (`8/8` checks & `8/8` exact verdicts in both `single_pass` and `decoupled` on prompt `2.5.0`). *(Note: `0.4.4` was yanked on TestPyPI so public installs stay on `0.4.3` until approved for publish.)*

- **`v0.4.4` (`expected_point_checks` validation & docs):** Always resolves proof references even when `excerpt` is `None` (`A23`), flags `verdict_conflict`, `claim_text_mismatch`, `stale_excerpt`, and optional `proof_id`/`proof_sha256` mismatches (`stale_proof_ref`) instead of silently rendering `covered` (`A24`/`BF-017`), warns in `report.md` when labels-only `expected_points` heuristic matching is used (`BF-018`), returns exit `1` from `examples/prompt250_holdout.py` on any failed live row and includes it in sdist (`A25`), adds the `git clone` step for the zero-key demo (`BF-014`), and documents shared shadow-benchmark settings/truncation rates (`BF-020`).

- **`extraction_mode` guidance ([ADR-017](docs/DECISIONS.md#adr-017)):** `single_pass` stays the default for cost and latency (one judge call per example). Use `evaluator_config: {extraction_mode: decoupled}` for small local judges (e.g., 4B) and accuracy-sensitive evaluations (`8/8` vs `6/8` on historical local Qwen3 4B prompt `2.5.0`; `8/8` both modes on local Qwen3.5 9B). Historically on prompt `2.4.0` / Qwen3 4B, `single_pass` accepted `"will"` for `"might"` and marked a bypassed manager-approval probe `UNGROUNDED` instead of `CONTRADICTED` (score still `0.0`).
- Since rc1, standalone abstentions can retain incidental retrieved text in `context_quote` while `evidence_quote` stays null. Prompt 2.4.0 aligns single-pass and decoupled prompts on altered modals/obligations, shifted deadlines/boundaries, and dropped/bypassed conditions/approvals, and `_modal_review()` highlights single-token modal and deadline shifts when the rest of the statement matches. Rerun affected baselines.
- Cache schema v3 ignores older entries. Expect fresh judge calls on first use. Existing files stay on disk.
- In decoupled mode each locked claim requires one matching verdict. Incomplete verification follows `on_error`. Inspect errors before relying on aggregates. Re-run with `--no-cache` if the provider returned an invalid cached proof.
- Empty retrieval with known relevant documents now earns zero precision and NDCG. Missing ground truth remains unscored. Compare updated results against a rerun baseline.
- For diffs, give each example a unique, stable `id`. Generated IDs now ignore cost, latency, token counts, judge usage and positional context metadata. Historical snapshots remain readable. Recreate both runs if generated IDs no longer match.
- Empty datasets, empty track lists, unequal column lengths, invalid RAG extraction modes and invalid threshold parameters now fail validation. Repeated rules for a metric must all pass.
- Development and benchmark requirements exclude RAGChecker while RefChecker requires older model dependencies. Check `skipped_frameworks` before interpreting comparisons.

## Why

Different systems need different tests — a RAG pipeline needs faithfulness
and context precision, a summarizer needs ROUGE/style checks, a coding agent
needs pass@k. One static test suite can't cover all of that. But the
*harness* around those tests — loading a dataset, calling your system,
scoring it, aggregating results, writing a report — is identical every time.
kalibrag is that harness, with the track-specific logic as swappable pieces.

## Install

Install the **`0.7.0` beta** from [TestPyPI](https://test.pypi.org/project/kalibrag/0.7.0/) in a virtual environment (production PyPI is deferred until `v1.0.0`):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
python -m pip install "pydantic>=2,<3" "pyyaml>=6,<7" "litellm>=1,<2" "python-dotenv>=1,<2"
python -m pip install --index-url https://test.pypi.org/simple/ --no-deps kalibrag==0.7.0
```

Or install from a local checkout with `python -m pip install .`.

### Local wheel / constrained Python 3.12 verification profile

The optional RAGAS profile pins `pillow==13.1.0` in `constraints.txt`, clearing `CVE-2026-137940` (`ADR-026` resolved `2027-01-02`). Use an isolated environment for [full release testing](docs/TESTS-INSTRUCTIONS.md#release-verification-with-all-optional-tests).

Install `0.7.0` from a checkout containing the locally built wheel. The Ragas and text extras are included in this verification profile for Python 3.12.

```bash
python -m pip install -c constraints.txt "dist/kalibrag-0.7.0-py3-none-any.whl[ragas,text-metrics]"
python -m pip check
```

Verify the installation and run the zero-key offline demo before pointing at your own pipeline:

```bash
python -c "import kalibrag; print(kalibrag.__version__)"
kalibrag --version
kalibrag --help
kalibrag demo
```

![KalibRAG terminal demo showing the version, eight commands and recorded scores](docs/assets/kalibrag-demo.gif)

For additional Ragas-backed RAG metrics on top of the built-in ones, see
[Optional: Ragas-backed evaluator](#optional-ragas-backed-rag-evaluator).

## Live checks

![Pass counts for KalibRAG 0.7.0 prompt 2.5.0, 2.4.0, and 2.3.1 live checks](docs/assets/kalibrag-validation.svg)

### Current — Prompt `2.5.0` (`v0.4.1`–`v0.7.0`)

| Judge and suite | `single_pass` | `decoupled` | Record |
|---|---:|---:|---|
| Fireworks DeepSeek v4p1 Flash · Disjoint 24-row unseen holdout (`v0.7.0`) | **24/24** | **23/24** | [JSON](docs/v070-calibration-results.json) · [holdout](examples/v070_unseen_holdout.jsonl) |
| Local Qwen3.5 9B (`Q4_K_XL`) · Disjoint 24-row unseen holdout (`v0.7.0`) | **23/24** | **23/24** | [JSON](docs/v070-calibration-results.json) · [runner](examples/v070_benchmark_suite.py) |
| Fireworks DeepSeek v4p1 Flash · Disjoint 8-pair holdout | 16/16 | 16/16 | [JSON](docs/v041-prompt250-unseen-results.json) · [script](examples/prompt250_holdout.py) |
| Local Qwen3.5 9B (`Q4_K_XL`) · Checks & exact verdicts | **8/8** | **8/8** | [JSON](docs/qwen35-9b-250-results.json) |
| Local Qwen3 4B · Checks passed (`modal` + deadline/approval) *(historical)* | 7/8 | 8/8 | [JSON](docs/qwen-250-results.json) |
| Local Qwen3 4B · Exact intended verdicts *(historical)* | 6/8 | 8/8 | [JSON](docs/qwen-250-results.json) |

#### `v0.7.0` Calibration, Conformal, PPI & Stage-Latency Matrix ([JSON](docs/v070-calibration-results.json))

| Judge / Dataset | Mode | Err | ITT Acc | ROC-AUC | ECE (raw→iso) | Brier (raw→iso) | Conf Cov / Sing | PPI 95% CI (cov) | Cost (USD) / Tok | Mean Lat / Doc |
|---|---|---:|---:|---:|---|---|---|---|---|---|
| Cloud `deepseek-v4p1-flash` · `holdout_24` | `single_pass` | 0 | 1.000 | 1.000 | `0.0139→0.0000` | `0.00232→0.00000` | `1.00` / `0.00` | `[0.199, 0.780]` (`True`) | `$0.0408` / `60,670` | `11.1s` |
| Cloud `deepseek-v4p1-flash` · `holdout_24` | `decoupled` | 1 | 0.958 | 1.000 | `0.0170→0.0023` | `0.00320→0.00006` | `1.00` / `0.00` | `[0.238, 0.839]` (`True`) | `$0.0390` / `49,095` | `9.2s` |
| Cloud `deepseek-v4p1-flash` · `ragbench_60` | `single_pass` | 2 | 0.733 | 0.770 | `0.2053→0.0597` | `0.23150→0.19502` | `1.00` / `0.00` | `[0.263, 0.720]` (`True`) | `$0.2773` / `327,258` | `23.6s` |
| Cloud `deepseek-v4p1-flash` · `ragbench_60` | `decoupled` | 1 | 0.700 | 0.695 | `0.2949→0.0824` | `0.27559→0.18955` | `1.00` / `0.00` | `[0.329, 0.823]` (`True`) | `$0.3732` / `385,344` | `36.7s` |
| Local `Qwen3.5-9B` · `holdout_24` | `single_pass` | 0 | 0.958 | 0.951 | `0.0000→0.0714` | `0.00000→0.01020` | `1.00` / `0.00` | `[0.218, 0.900]` (`True`) | unpriced / `39,807` | `110.1s` |
| Local `Qwen3.5-9B` · `holdout_24` | `decoupled` | 0 | 0.958 | 0.948 | `0.0139→0.0714` | `0.00232→0.01020` | `1.00` / `0.00` | `[0.242, 0.911]` (`True`) | unpriced / `28,779` | `100.6s` |

- **Holdout category & temporal diagnostics (`BF-009`):** Cloud passed `8/8` each on abstention and multi-hop in both modes. Single-pass passed `8/8` temporal cases and `4/4` diagnostics. One malformed decoupled response reduced those to `7/8` and `3/4`. Local `Qwen3.5-9B` passed `8/8` `abstention`, `8/8` `multi_hop`, `7/8` `temporal` (both modes), and `3/4` (`single_pass`) vs `4/4` (`decoupled`) temporal diagnostics.
- **Stage latency (`BF-021`, `decoupled`):** Cloud `holdout_24` mean `extraction=5.3s`, `verification=3.8s`; local `Qwen3.5-9B` mean `extraction=23.8s`, `verification=78.8s` (`1` `faithfulness_fallback` call `31.8s`).
- **How to read the matrix.** Both Fireworks (`max_tokens=16384`) and local Qwen (`max_tokens=2048`) calibration/holdout runs executed on `0.7.0` with frozen prompt `2.5.0`. Errors count as misses for ITT. AUC and calibration use successful judgments only. ECE and Brier compare raw and isotonic scores on the same evaluation split. The small calibration sets yielded ambiguous conformal predictions. [Reproduction steps](docs/TESTS-INSTRUCTIONS.md#benchmark-070) · [Scoring decision](docs/DECISIONS.md#adr-024).

On local `Qwen3.5-9B-UD-Q4_K_XL` (`2.5.0`, `--reasoning off`), both `single_pass` and `decoupled` passed **`8/8`** checks and **`8/8`** exact intended verdicts (`decoupled` used `7,905` total tokens across 16 calls vs `12,541` tokens across 8 calls for `single_pass`). On the smaller historical `Qwen3 4B` (`2.5.0`), `single_pass` fixed the manager-approval bypass verdict (`UNGROUNDED` → `CONTRADICTED`), still missed `new_strengthening` (`might→will`: `1.0` / `SUPPORTED`), and returned `UNGROUNDED` (score `0.0`) on `modal` (`may→will`) where `CONTRADICTED` was expected. Per [ADR-017](docs/DECISIONS.md#adr-017), `single_pass` stays the default for cost/latency and `decoupled` is recommended for small local judges (e.g. 4B) and accuracy-sensitive runs. For cross-framework comparison, see the [shadow benchmarks below](#shadow-benchmarks) (measured on `v0.7.0`, prompt `2.5.0`).

### Earlier Prompt Comparisons (`2.4.0` & `2.3.1`)

| Judge and suite | Single pass | Decoupled | Ragas subset |
|---|---:|---:|---:|
| Fireworks DeepSeek v4p1 Flash · Modal pairs (`2.3.1`) | 6/6 | 6/6 | 2/2 |
| Local Qwen3 4B · Modal pairs (`2.3.1`) | 6/6 | 6/6 | Not run |
| Fireworks DeepSeek v4p1 Flash · Evidence (`2.3.1`) | 6/6 | 6/6 | 2/2 |
| Fireworks DeepSeek v4p1 Flash · HaluEval QA (`2.3.1`) | 7/8 | 7/8 | 1/2 |
| Fireworks DeepSeek v4p1 Flash · Independent 16-pair BF-006 (`2.4.0`) | 32/32 | 32/32 | Not run |
| Fireworks DeepSeek v4p1 Flash · User 4-case BF-006 (`2.4.0`) | 4/4 | 4/4 | Not run |
| Local Qwen3 4B · Modal pairs (`2.4.0`) | 5/6 | 6/6 | Not run |
| Local Qwen3 4B · Deadline and approval (`2.4.0`) | 1/2 | 2/2 | Not run |

Each fraction counts cases passing every applicable check. Ragas ran on two cases per `2.3.1` Fireworks suite. The disputed HaluEval example asks which magazine started first, but the passage dates only one. [Read the evaluation notes](docs/VALIDATION_PLAN.md#bf-006-modal-checks), [inspect the 2.3.1 scores](docs/bf006-results.json), [2.4.0 16-pair JSON](docs/bf006-independent-16pair-results.json), or [2.4.0 Qwen JSON](docs/qwen-240-results.json).

## Shadow benchmarks

![KalibRAG 0.7.0 shadow benchmark ITT accuracy comparison across 5 frameworks](docs/assets/kalibrag-benchmark.svg)

These separate shadow comparisons were run on `0.7.0` (isolated Python `3.12.14` venvs; `litellm 1.80.0` for the 5-framework venv and `litellm 1.115.1` for isolated `ragchecker 0.1.9`). The shadow scorer already counts errors as misses. Measurements were uncached on prompt `2.5.0` against Fireworks `accounts/fireworks/models/deepseek-v4p1-flash` (`temperature=0.0`, `max_tokens=8192`) across `ragas 0.4.4`, `trulens 2.17.2`, `deepeval 4.3.7`, and isolated `ragchecker 0.1.9` / `refchecker 0.2.17` on `RAGBench N=60`; dataset SHA-256 hashes verified against `dataset_manifest.json`. Results use full intent-to-treat (**ITT**) subsets unless labeled `Common`. Inspect the [per-dataset JSON](docs/v070-benchmark-results.json), reproduce via [`examples/v070_benchmark_suite.py`](examples/v070_benchmark_suite.py), or regenerate the chart with `tools/render_benchmark.py`.

[Reproduce the isolated RAGChecker comparison](docs/TESTS-INSTRUCTIONS.md#shadow-070). The saved RAGBench results include 60 labeled score pairs. Both judges returned scores on 52 examples. ITT includes all 60. Verify the matched metrics offline with the installed package from the checkout.

```bash
python examples/v070_benchmark_suite.py --verify-ragchecker docs/v070-benchmark-results.json
```

### Current — Prompt `2.5.0` Shadow Comparison (`v0.7.0`, `deepseek-v4p1-flash`)

| Benchmark | `kalibrag` | `zero_shot` | `ragas` (`0.4.4`) | `trulens` (`2.17.2`) | `deepeval` (`4.3.7`) | `ragchecker` (`0.1.9` isolated) |
|---|---|---|---|---|---|---|
| **RAGBench (`N=60`)** ITT / AUC / ECE / Err% | **68.3%** / **0.747** / **0.192** / 8.3% | **68.3%** / 0.709 / 0.298 / **0.0%** | 60.0% / 0.718 / 0.287 / 6.7% | 58.3% / 0.641 / 0.396 / **0.0%** | 36.7% / 0.577 / 0.399 / 31.7% | 58.3% / 0.658 / 0.283 / 5.0% |
| **RGB Pooled (`N=60`)** ITT / AUC / ECE / Err% | **80.0%** / **0.874** / **0.153** / **0.0%** | 75.0% / 0.772 / 0.242 / **0.0%** | 78.3% / 0.790 / 0.246 / 1.7% | 65.0% / 0.642 / 0.358 / **0.0%** | 45.0% / 0.611 / 0.444 / 15.0% | — |
| **FRAMES Arm B (`N=25`)** ITT / AUC / ECE / Err% | **100.0%** / **1.000** / **0.000** / **0.0%** | **100.0%** / **1.000** / **0.000** / **0.0%** | 52.0% / 0.500 / 0.480 / **0.0%** | 84.0% / 0.833 / 0.160 / **0.0%** | 40.0% / 0.500 / 0.500 / 20.0% | — |
| **FRAMES Arm A (`N=25`)** Eval / Err% *(pos-only)* | **25/25** / **0.0%** | **25/25** / **0.0%** | 23/25 / 8.0% | **25/25** / **0.0%** | **25/25** / **0.0%** | — |

- **Mean latency per example (`RAGBench` / `RGB` / `FRAMES B`):** `zero_shot` `5.1s` / `3.9s` / `1.6s`; `kalibrag` `21.0s` / `7.6s` / `2.3s`; `trulens` `9.1s` / `13.2s` / `7.1s`; `ragas` `18.8s` / `15.2s` / `13.3s`; `ragchecker` `40.8s` (RAGBench); `deepeval` `46.2s` / `59.5s` / `40.4s`.
- **Pairwise on `RAGBench` (`kalibrag` vs):** `trulens` (`Common=55, Δ=+18.2%, p=0.013, κ=0.507`), `ragas` (`Common=53, Δ=+11.3%, p=0.109, κ=0.631`), `ragchecker` (`Common=52, Δ=+13.5%, p=0.143, κ=0.391`), `deepeval` (`Common=38, Δ=+23.7%, p=0.064, κ=0.162`), `zero_shot` (`Common=55, Δ=+3.6%, p=0.500, κ=0.926`).
- **RGB per-ability ITT (`N=15` each, `kalibrag` / `zero_shot` / `ragas` / `trulens` / `deepeval`):** `noise_robustness` **100.0%** / **100.0%** / 93.3% / **100.0%** / 33.3%; `negative_rejection` **86.7%** / 66.7% / 53.3% / 33.3% / 46.7%; `information_integration` 53.3% / 53.3% / **86.7%** / 46.7% / 33.3%; `counterfactual_robustness` **80.0%** / **80.0%** / **80.0%** / **80.0%** / 66.7%.

### Archived Larger Cross-Framework Runs

These historical runs reflect earlier releases and judge settings:

- **`0.4.0rc2` / Prompt `2.4.0` (`deepseek-v4p1-flash`, [`docs/rc2-benchmark-results.json`](docs/rc2-benchmark-results.json)):** `RAGBench N=60` `kalibrag` `75.0%` vs `ragas` `58.3%`, `deepeval` `33.3%`; `RGB N=60` `80.0%` vs `76.7%`, `48.3%`; `FRAMES Arm B N=25` `100.0%` vs `52.0%`, `44.0%`.
- **`Pooled-1800` (`nvidia/nemotron-3-ultra-550b-a55b`, 7 datasets):** `kalibrag` Cov `100.0%`, ITT Acc `80.9%`, ROC-AUC `0.840` vs `ragas` (`99.4%` / `72.4%` / `0.752`), `ragchecker` (`99.8%` / `69.1%` / `0.741`), `trulens` (`100.0%` / `61.6%` / `0.721`), `deepeval` (`98.8%` / `54.9%` / `0.569`).
- **`Core-700` (`deepseek-v4p1-flash`, 7 datasets):** `kalibrag` Cov `100.0%`, ITT Acc `83.4%`, ROC-AUC `0.873` vs `ragas` (`98.9%` / `72.6%` / `0.751`).

### Audited Divergence & Limitations

- **Abstention handling (`ragas` / `trulens` divergence):** Explicit abstentions on unanswerable queries score `1.0` in `kalibrag` and `zero_shot`, whereas `ragas` frequently scores them `0.0` (driving RGB `negative_rejection` — `86.7%` vs `53.3%` — and FRAMES Arm B — `100.0%` vs `52.0%`; `trulens` scored `33.3%` on RGB `negative_rejection` and `84.0%` on FRAMES Arm B).
- **Thinking-token truncation (`deepeval` divergence):** `deepeval` incurs thinking-token truncation on reasoning models (`31.7%` err on RAGBench, `15.0%` on RGB, `20.0%` on FRAMES Arm B; `0.0%` on FRAMES Arm A). At `max_tokens=8192`, `kalibrag` also hit `5/60` (`8.3%`) on RAGBench (`4` `thinking_truncation`, `1` `json_truncation`; raising to `16,384` in calibration cut RAGBench errors to `2/60` `single_pass` / `1/60` `decoupled`).
- **Hard failure modes & calibration:** `ragas` outperforms `kalibrag` on RGB `information_integration` (`86.7%` vs `53.3%`), while `kalibrag` leads pooled RGB ITT (`80.0%` vs `78.3%`), ROC-AUC (`0.874`), ECE (`0.153`), and Brier (`0.159`). Multi-step FinQA arithmetic/table questions remain harder cases for strict claim decomposition. Default `strict` faithfulness is a binary-separation decision rule; use `faithfulness_mode="proportional"` for raw claim ratios or `kalibrag.core.calibration` for probability calibration.

## Documentation

Engineering and architecture documentation lives in the source repository under `docs/`:
- `docs/README.md` — Documentation hub and library overview.
- `docs/PRD.md` & `docs/TRD.md` — Product requirements, dependency constraints, and scoring rules.
- `docs/ARCHITECTURE.md`, `docs/DESIGN.md`, & `docs/FLOWS.md` — Package layers, module contracts, and evaluation flows.
- `docs/GUARDRAILS.md` & `docs/ONTOLOGY.md` — Safety invariants, data models, and metric directionality.
- `docs/TESTS-INSTRUCTIONS.md` & `docs/VALIDATION_PLAN.md` — Local test, type-check, and verification instructions.

---

## Getting started, step by step

This walks through everything needed to evaluate a real project, in order.
Each step says exactly what file to create and what goes in it.

### 1. Install kalibrag into your project's environment

For the local 0.7.0 beta, follow [Install](#install) or use an editable checkout for development.

```bash
pip install -e /path/to/kalibrag
```

Do this inside the virtualenv your project already uses (or a fresh one —
kalibrag only needs to be able to reach your system, not live inside its
codebase). If your project is in a different language (e.g. TypeScript),
kalibrag still runs as its own Python process alongside it — see step 3.

The [Python 3.12 constraints](constraints.txt) cover development, Ragas and text metrics. Install them with
```bash
pip install -c constraints.txt -e ".[dev,ragas,text-metrics]"
```
The direct-dependency ranges in `pyproject.toml` intentionally have upper
ceilings, while `constraints.txt` pins the transitive set for reproducibility.

Use a separate environment for [comparison dependencies](requirements-benchmarks.txt). RAGChecker is excluded while its RefChecker dependency requires older model packages. Install the TruLens OpenAI provider separately for the TruLens comparison. Inspect `ComparisonResult.skipped_frameworks` for missing integrations. A comparison with no installed requested frameworks raises an error.

### 2. Build a dataset

Create a file, e.g. `dataset.jsonl` — one JSON object per line. This is the
set of inputs you're going to test your system against. Full field
reference is in [Dataset format](#dataset-format) below; minimally, each
line needs an `input`.

```json
{"input": "What is our refund policy for orders over 30 days?", "context": ["Refunds are accepted within 30 days of purchase with a receipt."], "metadata": {"precomputed_output": "Refunds are accepted within 30 days of purchase."}}
```

Start with 10-20 real cases if you have them (logs, saved traces, support
tickets) rather than inventing synthetic ones — real examples surface real
weaknesses; made-up ones tend to just confirm what you already believed.

### 3. Write an adapter for your system

This is the one piece of code that's specific to your project. It's a small
class with one method: take an input, return your system's output as text.
Full contract details are in [Adapter format](#adapter-format) below.

**If your system is a live Python function or class:**
```python
# my_adapter.py — lives in YOUR project's repo, not kalibrag's
from kalibrag.contracts.adapter import BaseAdapter
from my_project.pipeline import answer_query   # your actual entrypoint

class MyAdapter(BaseAdapter):
    def run(self, example_input, metadata=None):
        return answer_query(example_input)
```

**If your system is a service reachable over HTTP (any language, including
TypeScript/Node):**
```python
import httpx
from kalibrag.contracts.adapter import BaseAdapter

class MyAdapter(BaseAdapter):
    def __init__(self, base_url="http://localhost:3000/api/query"):
        self.base_url = base_url

    def run(self, example_input, metadata=None):
        response = httpx.post(self.base_url, json={"query": example_input}, timeout=30)
        return response.json()["answer"]
```

**If you already have (input, output) pairs generated offline** (exported
logs, a batch you ran manually) — skip writing an adapter entirely. Put the
output in each dataset example's `metadata.precomputed_output` and use the
built-in `static` adapter (see [Dataset format](#dataset-format)).

**LangChain LCEL chain (`callable` adapter recipe):**
```python
def run_lcel(question: str):
    docs = retriever.invoke(question)
    contexts = [d.page_content for d in docs]
    answer = rag_chain.invoke({"question": question, "context": "\n\n".join(contexts)})
    return answer, contexts
```

**LlamaIndex query engine (`callable` adapter recipe):**
```python
def run_llamaindex(question: str):
    resp = query_engine.query(question)
    return str(resp), [node.get_content() for node in resp.source_nodes]
```
Point `config.yaml` at either function with `adapter: callable` and `adapter_config: {fn: "my_adapter:run_lcel"}` (or `my_adapter:run_llamaindex`).

### 4. Write a config file

Create `config.yaml` in your project directory (or see the ready-to-run
smoke configs [`config.yaml`](config.yaml) and
[`examples/rag_example/config.yaml`](examples/rag_example/config.yaml) —
`EvalConfig.from_yaml()` resolves a relative `dataset` path against the config
file's parent directory if it exists there, and otherwise against your current
working directory). Full field reference is in [Config format](#config-format)
below.

```yaml
track: rag                  # rag | graph | retrieval | text_similarity | generic — see "Which track?" below
dataset: dataset.jsonl
adapter: my_adapter:MyAdapter
judge_backend: dummy        # synthetic offline smoke check — no API key needed, see step 5
judge_model: dummy
```

The bundled zero-key example at
[`examples/rag_example/config.yaml`](examples/rag_example/config.yaml) is
different: it uses `recorded_judge:RecordedJudge` (resolved from the config
file's directory) to replay recorded judge payloads from
`tests/fixtures/golden_judge_responses.json`. That exercises the real RAG
prompt and claim-proof parser end to end without pretending the synthetic
`dummy` score is a quality measurement. Run it from the repository root:
`kalibrag run --config examples/rag_example/config.yaml`.

**Which track?** Use `rag` if your system retrieves text context before
answering (`faithfulness`, `context_precision`, `answer_relevancy`), and add
`graph` for GraphRAG subgraphs/triples. Use `generic` otherwise (overall
quality and fluency). See [Metric reference](#metric-reference) for deterministic
built-ins — `text_similarity` (requires a `reference`) and `retrieval` (requires
retrieved context) — and [Computing every possible metric](#computing-every-possible-metric)
for running several evaluators together.

### 5. Run it with the synthetic dummy judge first

```bash
kalibrag run --config config.yaml
```

`judge_backend: dummy` produces deterministic pseudo-scores with zero API
calls and zero cost — the point of this first run isn't the numbers, it's
confirming the whole pipeline actually works end to end (dataset loads,
your adapter runs without errors, the report gets written) before you spend
anything on real scoring. Those scores are a hash of the prompt, **not** a
quality signal. If this run fails, the error is in your adapter or dataset,
not in judging.

### 6. Read the report

Open the generated `report.md`. It's a full write-up: what was tested, how
each metric is computed, and the complete per-example breakdown — not just
the aggregate numbers the terminal showed you. See
[Report formats](#report-formats) for what's in it and why.

### 7. Switch to real scoring (audited judge profiles)

Edit `config.yaml`:
```yaml
judge_backend: litellm
judge_model: nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b
judge_config:
  temperature: 0.0
  max_tokens: 8192
  timeout: 180
```
Or use the audited Fireworks reasoning profile (`openai/accounts/fireworks/models/deepseek-v4p1-flash` with `api_base: https://api.fireworks.ai/inference/v1` and `FIREWORKS_API_KEY`).

Set the provider credential LiteLLM expects (`NVIDIA_NIM_API_KEY` or `FIREWORKS_API_KEY`), and run again:
```bash
kalibrag run --config config.yaml
```
`LiteLLMJudge` defaults to `temperature=0.0` and `max_tokens=8192`, automatically escalating once to `16384` if a reasoning model exhausts tokens (`finish_reason="length"` with empty content) and stepping down to `4096` if a legacy model rejects `8192` — while keeping empty content strictly fail-closed and preserving `cache_fingerprint`. Other LiteLLM model strings are supported mechanically, though their score distributions and JSON adherence are not audited by this release. The default `gpt-4o-mini` remains a compatibility fallback.
Now the scores mean something. Read the report again.

`cost` in the report is the cost of your system-under-test adapter's LLM
calls. Judge spend is tracked separately as `judge_usage` (live calls only;
cache hits are not charged again) in the terminal summary, Markdown/HTML
reports, saved runs, and the Python API. Provider-reported tokens are used
when available; missing usage or unknown pricing is reported as
missing/unpriced, never as zero spend.

### 8. Set thresholds and gate CI on them

Once you have real scores to use as a baseline, add:
```yaml
thresholds:
  - metric: faithfulness
    min: 0.8
```
Then in CI:
```bash
kalibrag assert --config config.yaml    # exits 1 on threshold or example-error failure
```
A prompt or model change that quietly tanks quality now fails the build
instead of shipping. Errored examples fail by default even when no
`max_error_rate` is set: unset means a 0.0 error budget, and
`max_error_rate` is the explicit opt-in tolerance.

### 9. Compare before/after a change

Before changing a prompt or swapping a model, keep the current config.
After the change, save a second copy and:
```bash
kalibrag compare --config-a before.yaml --config-b after.yaml
```
Gives you a direct score diff instead of eyeballing two separate reports.

---

## File formats

### Dataset format

A `.jsonl` file — one JSON object per line, no wrapping array, no commas
between lines.

|  Field  |  Type  |  Required  |  Meaning  |
| ----- | ----- | ----- | ----- |
| `input` | string | **yes** | What's given to your system. |
| `reference` | string | no | A ground-truth answer. Required by `text_similarity`'s metrics; some other evaluators use it when present. |
| `context` | list of strings | no | Retrieved passages — only relevant for RAG/retrieval tracks. Omit entirely for non-RAG evaluation. |
| `metadata` | object | no | Anything else. Reserved/special keys: `precomputed_output` (required for the built-in `static` adapter — see below), `relevant_chunks` (required for `retrieval` track's `precision_at_k`/`recall_at_k`/`mrr` — a list of strings that must exactly match entries in `context` to count as relevant; see [Metric reference](#metric-reference)), and optional `expected_points` (`list[str]`, heuristic token matching) / `expected_point_checks` (`dict`, exact validated mapping) for the external `report.md` per-point coverage table (kept strictly outside judge prompts and scores). |

Full example using every field:
```json
{"input": "What year was the Eiffel Tower completed?", "reference": "1889", "context": ["The Eiffel Tower was completed in 1889 as the entrance arch for the 1889 World's Fair."], "metadata": {"precomputed_output": "It was completed in 1889.", "source": "faq_export_2026"}}
```
Minimal example (no live adapter needed — just scoring existing outputs):
```json
{"input": "What is your return policy?", "metadata": {"precomputed_output": "Returns are accepted within 30 days."}}
```
Blank lines are skipped. A malformed line fails loudly with the exact line
number, not a silent skip.

### Config format

`config.yaml`, loaded by `EvalConfig.from_yaml`. Full field reference:

| Field | Type | Required | Default | Meaning |
|---|---|---|---|---|
| `track` | string, or list of strings | **yes** | — | Which evaluator(s) to run. Built-in: `rag`, `graph`, `retrieval`, `text_similarity`, `generic` (`ragas` too when `kalibrag[ragas]` + `openai` are installed). Or a dotted path to your own: `"my_eval:MyEvaluator"`. A list runs every one listed and merges their metrics — see [below](#computing-every-possible-metric). |
| `dataset` | string | **yes** | — | Path to your `.jsonl` file. `EvalConfig.from_yaml()` resolves relative paths against the YAML config directory when present, falling back to your current working directory. |
| `adapter` | string | **yes** | — | Built-in: `static`, `http`, `callable`. Or a dotted path to your own: `"my_adapter:MyAdapter"`. |
| `adapter_config` | object | no | `{}` | Extra kwargs passed straight to your adapter's constructor, e.g. `{url: "..."}` (`http`) or `{fn: "pkg.mod:fn"}` (`callable`). |
| `evaluator_config` | object | no | `{}` | Extra kwargs for the evaluator's constructor. Single `track`: flat kwargs (e.g., `extraction_mode: "single_pass" | "decoupled"` for `rag`, default `"single_pass"`). List `track`: keyed by track name, e.g. `{rag: {extraction_mode: decoupled}, ragas: {ragas_model: gpt-4o-mini}}` — a track needing no extra config just omits its key. |
| `metrics` | list of strings, or dict of track -> list of strings | no | `[]` (= evaluator defaults) | Restrict which metrics run, e.g. `[faithfulness]` to skip the others (note: opt-in metrics like `bleu`/`rouge_l`/`bert_score`/`embedding_similarity`, `context_recall`, `answer_correctness` run when explicitly listed). When `track` is a list, pass a dict keyed by track name (e.g. `{rag: [faithfulness], retrieval: [recall_at_k]}`) to scope each evaluator independently. |
| `judge_backend` | string | no | `litellm` | Built-in: `litellm` (real scoring, any provider), `dummy` (synthetic offline smoke test, no API key), `ensemble` (multi-judge aggregation). Or a dotted path to your own `BaseJudgeBackend` (the bundled example uses `recorded_judge:RecordedJudge`, resolved from the config file's directory). |
| `judge_model` | string | no | `gpt-4o-mini` | Any LiteLLM model string — only used by the `litellm` judge backend. |
| `judge_config` | object | no | `{}` | Extra kwargs passed to the judge constructor (e.g. `temperature`, `timeout`, `max_tokens`). |
| `ensemble_models` | list of strings \| null | no | `null` | Optional list of 2+ LiteLLM model IDs; overrides single `judge_backend` with `EnsembleJudge` and records `ensemble_agreement` (Cohen's $\kappa$ / Krippendorff's $\alpha$). |
| `ensemble_aggregation` | string (`"mean"` \| `"median"` \| `"majority_vote"` \| `"weighted"`) | no | `"mean"` | Aggregation strategy across `ensemble_models`. |
| `faithfulness_mode` | string (`"strict"` \| `"proportional"` \| `"penalized"`) | no | `"strict"` | `"strict"` applies a step-penalized binary-separation heuristic (`<= 0.45` whenever any claim is unsupported, separating `1.0` from `< 0.50` rather than estimating calibrated probabilities — use `IsotonicCalibrator` / `ConformalCalibrator` in `kalibrag.core.calibration` for probability calibration); `"proportional"` returns `supported / total`; `"penalized"` subtracts `hallucination_penalty * unsupported`. |
| `hallucination_penalty` | float (`[0.0, 1.0]`) | no | `0.5` | Penalty weight $\alpha$ used when `faithfulness_mode: penalized`. |
| `requests_per_minute` | float \| null | no | `null` | Optional RPM token-bucket rate limit across judge calls. |
| `tokens_per_minute` | float \| null | no | `null` | Optional TPM token-bucket rate limit across judge calls. |
| `max_concurrency` | integer (`>= 1`) | no | `1` | Number of dataset examples evaluated concurrently. Set `> 1` for parallel execution. |
| `on_error` | string (`"record"` \| `"raise"`) | no | `"record"` | Isolate per-example adapter/evaluator failures (`"record"`) or fail fast on the first example error (`"raise"`). |
| `max_error_rate` | float \| null | no | `null` (= `0.0`) | Explicit opt-in error tolerance in `[0.0, 1.0]`. Unset means no example errors are allowed. Errored examples fail both `kalibrag assert` (exit `1`) and `kalibrag run` (exit `3`) when the error rate exceeds this budget. |
| `cache` | boolean | no | `true` | Enable SHA-256 disk caching in `cache_dir` (schema version `v3`, atomic temp-file writes). |
| `cache_dir` | string | no | `.kalibrag/cache` | Directory for cached judge responses when `cache: true`. |
| `cache_store_prompts` | boolean | no | `false` | Persist raw prompt text alongside `prompt_sha256` inside cache entries (disabled by default to avoid writing sensitive prompts in plaintext). |
| `save_run` | boolean | no | `false` | Opt-in persistence of historical run JSON into `runs_dir` (`.kalibrag/runs`) for `kalibrag runs list` / `kalibrag diff` (also enabled by `--save-run` or `--run-id`). |
| `runs_dir` | string | no | `.kalibrag/runs` | Directory for saved historical run snapshots when `save_run: true`. |
| `isolated` | boolean | no | `false` | When `true`, forces `cache: false` and `save_run: false` in one setting. |
| `telemetry_output` | string \| null | no | `null` | Optional path to export OpenInference-compatible JSONL span traces. |
| `reporter` | string | no | `markdown` | Built-in: `markdown`, `html`, `json`. |
| `output` | string | no | `report.md` | Path the report gets written to. |
| `thresholds` | list of `{metric, min?, max?, ...}` | no | `[]` | Used by `kalibrag assert` to gate CI (`min`/`max` for mean, plus optional `worst_case_*`, `tail_*`, `max_failure_rate`/`failure_below`). |

Full annotated example:
```yaml
track: rag
dataset: dataset.jsonl
adapter: my_adapter:MyAdapter
adapter_config:
  base_url: "http://localhost:3000/api/query"
metrics: [faithfulness, context_precision, answer_relevancy]   # omit this line entirely for "all metrics"
judge_backend: litellm
judge_model: gpt-4o-mini
reporter: markdown
output: report.md
thresholds:
  - metric: faithfulness
    min: 0.8
```

### Adapter format

A Python class in *your* project (never inside kalibrag itself), implementing
one method. Returning a plain string remains fully supported:

```python
from kalibrag.contracts.adapter import BaseAdapter

class MyAdapter(BaseAdapter):
    def run(self, example_input: str, metadata: dict | None = None) -> str:
        # call your system however it's actually invoked, return its output as text
        ...
```

For RAG/GraphRAG systems, return `AdapterResponse` to expose the context actually
retrieved at runtime:

```python
from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter

class MyAdapter(BaseAdapter):
    def run(self, example_input: str, metadata: dict | None = None) -> AdapterResponse:
        answer, chunks = my_system(example_input)
        return AdapterResponse(
            output=answer,
            context=chunks,
            metadata={"retrieval_mode": "hybrid"},
        )
```

`example_input` is the dataset row's `input` field. `metadata` is that row's
`metadata` object, if any. If `AdapterResponse.context` is provided, it takes
precedence over the dataset row's static `context`; otherwise kalibrag falls back
to the dataset context. `latency_ms` is optional — kalibrag measures adapter wall
time automatically when it is omitted.

Constructor args are up to you; whatever you put in config's
`adapter_config` gets passed to them as keyword arguments.

**Built-in adapters** — no custom subclass needed for common workflows:
- `adapter: static` — reads `metadata.precomputed_output` from each dataset row and returns it directly (no `adapter_config` required).
- `adapter: http` (`HttpAdapter`) — sends JSON requests to any REST/FastAPI endpoint (`adapter_config: {url: "http://localhost:3000/query", input_key: "query", output_key: "answer", context_key: "context"}`).
- `adapter: callable` (`PythonCallableAdapter`) — wraps an in-process sync or async Python function (`adapter_config: {fn: "my_pkg.pipeline:answer_query"}`).

---

## Metric reference

Every metric every built-in evaluator can compute, what it needs, and what
it costs. "Cost" means LLM API calls — deterministic metrics are free and
instant; judge-based ones cost one call per metric per example (except
where noted as shared).

### `track: rag` — LLM-judge, provider-agnostic via LiteLLM

| Metric | Needs | Cost |
|---|---|---|
| `faithfulness` | `context` | 1 judge call |
| `claim_support_ratio` | `context` | shares `faithfulness` call — free when requested together |
| `contradiction_rate` | `context` | shares `faithfulness` call — intrinsic contradiction claim ratio |
| `ungrounded_rate` | `context` | shares `faithfulness` call — extrinsic ungrounded claim ratio |
| `context_precision` | `context` | 1 judge call |
| `context_recall` | `context` + `reference` | 1 judge call (opt-in via `metrics`) |
| `answer_relevancy` | nothing extra | 1 judge call |
| `answer_correctness` | `reference` | 1 judge call (opt-in via `metrics`) |
| `hallucination_rate` | `context` | shares the `faithfulness` call — free if you also request `faithfulness` |
| `hallucination_span_f1` | `context` + `metadata.hallucination_spans` | shares `faithfulness` call — **experimental** character-level span F1 |

Set `evaluator_config: {extraction_mode: decoupled}` (`ADR-011`, default `"single_pass"`) to extract atomic claims from the answer without exposing context in Stage 1 and verify locked claims against context in Stage 2 (2× judge calls, higher sensitivity to dropped conditions/modals). Pass `verification_retries: 1` (default `0`, opt-in) to allow one bounded retry with validation feedback if a local/small judge returns an incomplete locked-claim verification before failing closed (`BF-027`).

When `answer_correctness` runs, non-empty judge `reasoning` is saved under `metadata["answer_correctness_reasoning"]` (alongside `metadata["faithfulness_proof"]`) so disagreements can be inspected without subclassing the judge (`BF-026`).

> [!TIP]
> **Ollama `qwen3.5:9b` local judging (`BF-028`):** Ollama's `qwen3.5:9b` ships with `presence_penalty: 1.5`, which can hurt strict JSON/verdict consistency. Pass `presence_penalty: 0` in `judge_config` (or your Ollama model options) alongside `temperature: 0.0` when using it as a judge.

> [!NOTE]
> Character offsets and `hallucination_span_f1` are experimental
> substring/n-gram/sentence-overlap localization, not model-proven
> provenance. Use them as diagnostics, not release gates.

> [!IMPORTANT]
> The default `strict` faithfulness score is a **decision rule**, not a
> calibrated probability. It deliberately separates fully supported answers
> from answers with any unsupported claim. If you need probability estimates,
> fit `IsotonicCalibrator` or `ConformalCalibrator` from
> `kalibrag.core.calibration` on your own labelled data; kalibrag does not
> silently calibrate the printed score.

#### Illustrative `answer_correctness` cutoffs & 3-band review routing

`kalibrag` has no built-in default cutoff for `answer_correctness` — thresholds
stay caller-configured in `ThresholdConfig`. Partial answers and wrong values
can land between `0.50` and `0.85`, so a single `0.50` cutoff trades higher
recall for more false passes.

As an **illustrative review policy** (not a universal default and not built into
`ThresholdConfig`), here is how a 3-band split partitions `@mbachaud`'s reported
counts from [Discussion #1](https://github.com/devy52/kalibrag/discussions/1)
(`863` scored out of `864` answers across `216` EnterpriseRAG-Bench questions,
4 retrieval setups, Claude Opus labels, local `qwen3.5:9b`):

| Band | Action | Right | Wrong | Total (`n=863`) | Share |
|---|---|---:|---:|---:|---:|
| `< 0.50` | Auto-reject | `7` | `204` | `211` | `24.4%` |
| `0.50 ≤ score < 0.70` | Send for review | `36` | `54` | `90` | `10.4%` |
| `≥ 0.70` | Auto-pass | `544` | `18` | `562` | `65.1%` |

- **What this illustrates:** Only `90/863` (`10.4%`) go to review, avoiding
  auto-rejection of `36` right answers while catching `54/72` false passes at
  `0.50`.
- **Caveats:** Calculated from the tester's reported counts (not a CSV rerun
  and no human grading); the 4 retrieval setups share the same `216` questions;
  `18` wrong answers still pass `≥ 0.70` (including wrong numeric values like
  `erb_262`, where `30%` scored `0.85` against a `35–50%` range); and the `1`
  unscored row (`864 - 863`) must fail closed to **review or reject**, never
  pass.
- **Recommended instead of fixed cutoffs:** Split your labelled data **by
  question** (not row, when multiple retrieval setups share questions) and fit
  `IsotonicCalibrator` or `ConformalCalibrator` from
  `kalibrag.core.calibration` to choose cutoffs and an uncertainty band for your
  own pipeline.

### `track: ragas` — same four metrics via peer-reviewed Ragas implementations, requires `pip install kalibrag[ragas]`

Same names and requirements as `rag` above, computed by Ragas instead of
kalibrag's hand-rolled prompts — see
[Optional: Ragas-backed evaluator](#optional-ragas-backed-rag-evaluator) for
the provider tradeoff.

### `track: generic` — LLM-judge, any track without a specialized evaluator

| Metric | Needs | Cost |
|---|---|---|
| `quality` | nothing (uses `reference` if present) | 1 judge call |
| `fluency` | nothing | 1 judge call |

### `track: text_similarity` — deterministic, requires `reference`

| Metric | Needs | Cost |
|---|---|---|
| `exact_match` | `reference` | free, instant |
| `f1` | `reference` | free, instant |
| `bleu` | `reference` + `pip install kalibrag[text-metrics]` (opt-in) | free, instant |
| `rouge_l` | `reference` + `pip install kalibrag[text-metrics]` (opt-in) | free, instant |
| `bert_score` | `reference` + `pip install kalibrag[bertscore]` (opt-in) | PyTorch + model download |
| `embedding_similarity` | `reference` (opt-in) | 1 embedding call (cheaper than a judge call, still an API call) |

> Note: By default, `TextSimilarityEvaluator` runs strictly offline metrics (`exact_match`, `f1`) with zero network calls or optional packages. `bleu` and `rouge_l` (`pip install kalibrag[text-metrics]`), `bert_score` (`pip install kalibrag[bertscore]`, PyTorch + model download), and `embedding_similarity` (API call) are all opt-in and computed when explicitly listed in `metrics`.

Examples with no `reference` score nothing for this track — not an error,
just no signal to compare against.

### `track: retrieval` — deterministic, no LLM calls at all

| Metric | Needs | Cost |
|---|---|---|
| `precision_at_k` | `context` + `metadata.relevant_chunks` | free, instant |
| `recall_at_k` | `context` + `metadata.relevant_chunks` | free, instant |
| `mrr` | `context` + `metadata.relevant_chunks` | free, instant |
| `ndcg_at_k` | `context` + `metadata.relevant_chunks` (optional graded `metadata.relevance_scores`) | free, instant |
| `chunk_utilization` | `context` only | free, instant |

`relevant_chunks` is a list of chunk strings or explicit provenance chunk IDs
(e.g., exact text strings, `[chunk: <id>]`, `[chunk_...]`, `doc_...`, or token-bounded
IDs) matched against `context`. Example:
```json
{"input": "...", "context": ["Paris is the capital of France.", "The Eiffel Tower is in Paris."], "metadata": {"relevant_chunks": ["Paris is the capital of France."]}}
```
Examples without `relevant_chunks` skip `precision_at_k`, `recall_at_k`, `mrr`, and `ndcg_at_k` silently — most
datasets won't have ranked ground truth on day one, so this degrades
gracefully rather than erroring.

`chunk_utilization` needs no ground truth: it's a word-overlap heuristic
between each retrieved chunk and the final output, approximating whether
the generator actually used what was retrieved. Treat it as a rough signal,
not a precise measure — it's lexical overlap, not semantic understanding.

`ndcg_at_k` supports both binary relevance (via `metadata.relevant_chunks`) and graded relevance (via `metadata.relevance_scores` mapping chunk text to numeric gain). Citation coverage
needs your system to emit citations in a specific parseable format, which
varies per project — build it as a custom evaluator (see
[Extending kalibrag](#extending-kalibrag)) once your citation format is
settled, rather than kalibrag guessing at one.

### `track: graph` — experimental GraphRAG relational diagnostics (deterministic + LLM judge)

> [!WARNING]
> The graph track is **experimental**. It normalizes caller-supplied
> subgraphs, triples, and community metadata; it does not build, query, or
> validate a GraphRAG index. Several metrics are lexical/heuristic
> diagnostics. Do not use them as release gates or as evidence that your
> GraphRAG system is grounded; pair them with retrieval and end-to-end answer
> checks.

| Metric | Needs | Cost |
|---|---|---|
| `graph_utilization_rate` | `context` (or `metadata.graph_facts_retrieved`) | free, deterministic |
| `abstained` | `output` | free, deterministic |
| `abstention_correct` | `metadata.answerable` | free, deterministic |
| `community_coherence` | `context` (or `metadata.community_chunks` / `metadata.grouped_facts`) + judge | 1 judge call |
| `global_diversity` | `output` | free, deterministic |
| `entity_relation_coverage` | `reference` (or `metadata.gold_entities` / `metadata.gold_relations`) | free if sets provided, 1 judge call if unanchored |
| `entity_coverage` | `metadata.gold_entities` (or `expected_entities`) | free, deterministic (omitted when absent) |
| `subgraph_connectivity` | `metadata.retrieved_subgraph` / `nodes` + `edges` | free, deterministic (BFS LCC ratio) |
| `multi_hop_path_coverage` | `metadata.gold_paths` + subgraph edges | free, deterministic |
| `cypher_validity` | `metadata.cypher_queries` / `metadata.cypher` | free, deterministic |

- `graph_utilization_rate`: computes the fraction of retrieved graph edges or facts utilized in the final output. Omitted on abstentions/pure refusals or when no graph facts were retrieved.
- `abstained`: 1.0 if the model refused/abstained due to insufficient evidence without citing chunks or utilizing graph facts; 0.0 otherwise.
- `abstention_correct`: 1.0 if model correctly abstained on unanswerable queries or answered answerable queries based on `metadata.answerable` (`1.0 if (abstained == True) == (answerable == False) else 0.0`); omitted if `answerable` is missing from metadata.
- `community_coherence`: prompts the judge to evaluate whether a community summary coherently represents its grouped member chunks without apparent hallucination. Omitted if no judge is configured (`judge is None`).
- `global_diversity`: evaluates distinct unigram and bigram coverage across distinct themes for global/aggregation queries. Note that `global_diversity` is a lexical heuristic whose value falls with answer length; don't gate CI on it alone.
- `entity_relation_coverage`: compares extracted entities and relationships against gold reference sets or source reference text. Omitted when neither gold entities/relations nor reference/judge are available.

> [!NOTE]
> Report false-refusal rate separately from abstention rate; don't gate on `abstained` alone. A model that refuses all questions achieves an abstention rate of 1.0, but will score 0.0 on `abstention_correct` for all answerable queries.

Context markers are configurable via constructor args or `evaluator_config`: `graph_fact_prefix` (default `"[graph]"`) and `community_report_prefix` (default `"Community Report"`).

#### Graph track metadata keys

| Key | Type | Metric | Description | Fallback |
|---|---|---|---|---|
| `graph_facts_retrieved` | list of strings | `graph_utilization_rate` | Graph statements/triplets retrieved for the query | Context lines matching `graph_fact_prefix` (default `[graph]`) or Cypher syntax |
| `graph_facts_used` | list of strings | `graph_utilization_rate` | Retrieved facts explicitly cited or incorporated | Heuristic statement/entity matching against `output` |
| `citations` | list of strings | `graph_utilization_rate`, `abstained` | Explicit citations present in output | Extracted from output via `[chunk_id]` bracketed syntax |
| `answerable` | boolean | `abstention_correct` | Whether the question has sufficient evidence to answer | None (omits `abstention_correct` if missing) |
| `route_taken` / `route` | string | `graph_utilization_rate` | Selected routing decision (`graph`, `both`, `vector`) | Inferred from presence of retrieved facts |
| `expected_themes` / `communities` | list of strings | `global_diversity` | Expected thematic concepts or community labels | Lexical unigram/bigram diversity alone |
| `community_summary` | string | `community_coherence` | Community summary text to evaluate | Generated `output` |
| `community_chunks` / `grouped_facts` | list of strings | `community_coherence` | Member chunks synthesized into the summary | Context entries not starting with `community_report_prefix` |
| `gold_entities` | list of strings | `entity_relation_coverage` | Ground truth entities expected in extraction | Evaluated against `reference` via judge |
| `extracted_entities` | list of strings | `entity_relation_coverage` | Entities extracted by the system | Evaluated against `reference` via judge |
| `gold_relations` | list of tuples / strings | `entity_relation_coverage` | Ground truth relationships expected | Evaluated against `reference` via judge |
| `extracted_relations` | list of tuples / strings | `entity_relation_coverage` | Relationships extracted by the system | Evaluated against `reference` via judge |


### Always present, any track: `latency_ms` and `cost`

**`latency_ms`**:
Wall-clock time for your adapter's `run()` call, in milliseconds — measures
your system's response time, not evaluator overhead. Not a 0.0-1.0 score:
shown in its own format in reports, no pass/fail marker, and gated with
`max` (not `min`) in thresholds:
```yaml
thresholds:
  - metric: latency_ms
    max: 3000
```

**`cost`**:
Estimated monetary cost of the system-under-test adapter's LLM generation
calls (USD), computed via LiteLLM (`litellm.cost_per_token`) using
`metadata.model` and token counts (`metadata.prompt_tokens` /
`metadata.completion_tokens`), or directly from `metadata.cost`. It does
**not** include judge spend. Omitted when no cost data is provided or when
the model is unknown (no fabricated 0.0). Gated with `max` in thresholds:
```yaml
thresholds:
  - metric: cost
    max: 0.05
```

**Judge spend (`judge_usage`)**:
Metered separately from adapter `cost` for live judge calls. It reports
prompt/completion/total tokens and a best-effort estimated USD cost, and is
surfaced in the CLI summary, Markdown/HTML reports, `RunStore` records, and
`EvaluationResult.judge_usage`. Cache hits are not charged again; missing
provider usage and unknown model pricing are reported as unavailable or
unpriced, never as zero.

---

## Computing every possible metric

Two independent knobs control this — use either or both:

**Every metric one evaluator supports:** leave `metrics` out of config
entirely (or set it to `[]`). This is already the default — you don't have
to opt into it, you have to opt *out* by listing a subset.

**Every metric from every evaluator you have:** set `track` to a list
instead of a single name:
```yaml
track: [rag, ragas]         # requires: pip install kalibrag[ragas]
```
Every evaluator listed runs against the same dataset, and their scores are
merged into one report — metric names get prefixed with the track name
(`rag.faithfulness`, `ragas.faithfulness`) so two evaluators computing a
metric with the same name never collide. This is how you see the hand-rolled
RAG metrics *and* the peer-reviewed Ragas ones side by side, in one report,
instead of picking one evaluator's view of the project.

`evaluator_config` becomes nested in this mode — keyed by track name:
```yaml
track: [rag, ragas]
evaluator_config:
  ragas:
    ragas_model: gpt-4o-mini
    # "rag" needs no extra config, so it's simply omitted here
```

## Report formats

For conceptual labels such as `owner`, supply `metadata.expected_point_checks`.
With only `expected_points`, the Markdown reporter uses heuristic token matching
(`6/15` short-ID and `5/15` sentence mismatches observed on `0.4.3` vs `15/15` exact
with `expected_point_checks`) and emits a warning in `report.md`.
Map each point to text from the answer and the corresponding proof claim (or `claim_id`,
and optional `proof_id`/`proof_sha256` to catch stale snapshots).
Use `null` for a missing excerpt or claim. The reporter validates proof references even
when `excerpt` is `null` and surfaces `missing_proof_claim`, `ambiguous_proof_claim`,
`invalid_verdict`, `verdict_conflict`, `claim_text_mismatch`, `stale_excerpt`, and
`stale_proof_ref` instead of silently showing `covered`.

The CLI's terminal output is always short — aggregate scores and the report
path, nothing else. The report **file** is the full write-up:

- **`markdown`** (default) — run metadata, a summary table, a methodology
  section explaining how each metric is computed, and the complete,
  untruncated per-example breakdown (input, output, reference, retrieved
  context, scores). Meant to be read as documentation and diffed in a PR —
  this is the git-diffable artifact the `compare` command is built around.
- **`html`** — compact single-file visual summary with pass/fail coloring,
  truncated cells. Good for a quick glance or a README screenshot.
- **`json`** — raw per-example results, for piping into your own tooling.

If a run used the `dummy` judge backend, the markdown report says so
explicitly at the top — those scores are a deterministic test signal, not a
real quality measurement. The bundled zero-key example instead replays
recorded judge payloads through the real RAG parser; it is offline but still
not a substitute for scoring your own data with a validated judge.

The Markdown/HTML reports also show live judge token usage and estimated
judge cost when a real judge backend was called. JSON reports keep
per-example `metadata.judge_usage`; run-level usage is in saved runs and the
Python API because the legacy JSON array shape stays unchanged.

## CLI

```bash
# Zero-clone offline demo
kalibrag demo                                          # run 5-row zero-key showcase in temp dir (no stray files)
kalibrag demo --dir ./kalibrag-demo                    # save config.yaml, dataset.jsonl, and report.md (--overwrite to replace)
kalibrag demo --keep                                   # save demo files into ./kalibrag-demo

# Core execution
kalibrag run --config config.yaml                      # score a run and write report (no RunStore JSON saved by default)
kalibrag run --config config.yaml --save-run           # score a run, write report, and persist RunStore snapshot
kalibrag run --config config.yaml --run-id baseline    # persist RunStore snapshot with an explicit ID
kalibrag run --config config.yaml --isolated           # run in isolation: disables caching and run persistence
kalibrag run --config config.yaml --no-cache           # run with fresh judge calls (no cache hits)
kalibrag run --config config.yaml --no-save-run        # override YAML save_run: true and skip saving run record
kalibrag run --config config.yaml --async --concurrency 4 --rpm 30 --tpm 100000
kalibrag run --config config.yaml --faithfulness-mode penalized --hallucination-penalty 0.5

# Validation & version
kalibrag --version                                     # print installed kalibrag version
kalibrag validate --config config.yaml                 # validate YAML, dataset, and plugins offline (0 LLM calls)

# CI assertions
kalibrag assert --config config.yaml                   # exit 1 on threshold or example-error failure (exit 2 config error)

# Diffing & regression analysis
kalibrag runs list                                     # list all saved historical runs
kalibrag runs show <run_id>                            # print summary and aggregate scores (--json for raw snapshot)
kalibrag runs delete <run_id>                          # delete a saved historical run
kalibrag diff <run_id_a> <run_id_b>                    # compare two saved runs without re-executing
kalibrag compare --config-a a.yaml --config-b b.yaml   # run two configs and diff scores
kalibrag compare --dataset data.jsonl --frameworks kalibrag,zero_shot --output comp.md  # cross-framework shadow comparison

# Cache management
kalibrag cache clear                                   # clear all cached judge scores
```

Runtime override flags shared across `run`, `assert`, and `compare`:
- `--faithfulness-mode {strict,proportional,penalized}` and `--hallucination-penalty FLOAT` (`[0.0, 1.0]`)
- `--concurrency INT` (`>= 1`), `--async` (`Runner.arun` coroutine engine), `--rpm FLOAT`, `--tpm FLOAT`
- `--isolated`, `--no-cache`, `--save-run`, and `--no-save-run` (`run`)
- `--repeats INT` (`>= 1`, bypasses cache when `> 1` for variance estimation), `--noise-tolerance FLOAT`, and `--bootstrap` (`diff` / `compare`)
- **Exit codes**: `0` = success, `1` = `assert` threshold/error-budget failure, `2` = configuration error, `3` = `run` example-error gate failure (any errored example not permitted by `max_error_rate`) or execution error.

## Caching & Isolated Execution

To reduce remote LLM judge latency and API calls, evaluations cache judge scores by default:
- **Location**: Cached as SHA-256 keyed JSON payloads in `.kalibrag/cache` (atomic temp-file writes, `CACHE_SCHEMA_VERSION = "v3"`, and `prompt_sha256` metadata by default; set `cache_store_prompts: true` to store raw prompt text).
- **Invalidation**: Same schema version, judge model, backend, config fingerprint, and prompt reuse the cached evaluation.
- **Disabling Cache**: Pass `--no-cache` via the CLI or set `cache: false` in YAML.
- **Clearing Cache**: `kalibrag cache clear` removes all cached responses.

### Single-Parameter Isolation (`isolated: true`)

When testing a pipeline in complete isolation without reusing previous judge calls or writing run records to disk:
```yaml
# In config.yaml
isolated: true    # Disables both cache and save_run in one setting
```
Or via the command line:
```bash
kalibrag run --config config.yaml --isolated
```
This single setting disables judge cache reuse and avoids saving run records to `.kalibrag/runs`.

---

## Run Storage & Historical Diffing (`kalibrag diff`)

Historical run persistence is **opt-in (`save_run: false` by default)** in both the CLI and Python SDK. When enabled via `--save-run`, `--run-id <name>`, `save_run: true` in YAML, or `save_run=True` in `evaluate()`, snapshots are written to `.kalibrag/runs/<run_id>.json` for offline diffing without re-executing model calls:

1. **Save baseline & candidate runs**:
   ```bash
   kalibrag run --config config.yaml --run-id baseline
   kalibrag run --config config.yaml --run-id candidate
   ```
2. **List past runs**:
   ```bash
   kalibrag runs list
   ```
3. **Diff two runs**:
   ```bash
   kalibrag diff baseline candidate --regression-threshold 0.05
   ```
   Reports aggregate score shifts and lists any per-example regressions exceeding the threshold.

To override `save_run: true` in a config file for a disposable run, pass `--no-save-run` or `--isolated`.

---

## Data Handling & Privacy

Before running `kalibrag` against internal or sensitive documents, review what leaves your machine and what is persisted on disk:

1. **Data sent to your LLM judge provider**
   - When using a remote `judge_backend` (`litellm`, `ensemble`, or `ragas`), each evaluated row's `input`, adapter `output`, retrieved `context`, optional `reference`, and evaluator rubric prompts are sent to the configured provider (`judge_model` / `api_base`).
   - `import kalibrag` never loads `.env` files automatically (only the `kalibrag` CLI reads `.env` from the current working directory with `override=False`), and `LiteLLMJudge.cache_fingerprint` strips credentials (`api_key`, tokens, `headers`, `extra_headers`) before hashing cache keys.

2. **Data written locally**
   - **Judge cache (`.kalibrag/cache/*.json`, enabled by default)**: `cache_store_prompts` defaults to `false`, so raw judge prompts are hashed (`prompt_sha256`) rather than saved verbatim. **Important**: `score_with_proof` cache entries still persist structured `proof` payloads (which can contain extracted claim statements and supporting evidence quotes from your outputs/contexts) unless caching is disabled.
   - **Historical run snapshots (`.kalibrag/runs/*.json`, opt-in `save_run: false` by default)**: Disabled unless you pass `--save-run`, `--run-id`, `save_run: true`, or `save_run=True`. When enabled, saves full per-example `input`, `output`, `reference`, `context`, `scores`, and `metadata` as plaintext JSON.
   - **Evaluation reports (`output`, e.g., `report.md` / `.json` / `.html`)**: Include per-example inputs, outputs, contexts, scores, and diagnostics.
   - **OpenInference telemetry (`telemetry_output`, opt-in `null` by default)**: When a `.jsonl` path is configured, exports spans containing `input.value`, `output.value`, optional `reference.value`, `retrieval.documents`, and scores.

3. **How to disable local persistence & telemetry**
   - **CLI single-flag isolation**: `kalibrag run --config config.yaml --isolated` (sets `cache: false` and `save_run: false`).
   - **Granular flags / YAML**: `--no-cache` (`cache: false`), `--no-save-run` (`save_run: false`), and `telemetry_output: null`.
   - **Python SDK**: `evaluate(..., no_cache=True, save_run=False, telemetry_output=None)`.

4. **How to delete stored runs and cache files**
   ```bash
   kalibrag cache clear                 # delete all cached judge entries in .kalibrag/cache
   kalibrag runs delete <run_id>        # delete a specific saved run snapshot
   # Or remove all local KalibRAG state at once:
   # macOS/Linux: rm -rf .kalibrag/
   # PowerShell:  Remove-Item -Recurse -Force .kalibrag
   ```

## Optional: Ragas-backed RAG evaluator

The built-in `rag` track uses hand-rolled LLM-judge prompts — reasonable,
fully provider-agnostic, zero extra dependencies. For research-grade metrics
instead, install the optional extra and switch tracks:

```bash
pip install kalibrag[ragas]
```

```yaml
track: ragas          # instead of: rag — or track: [rag, ragas] for both, see above
dataset: dataset.jsonl
adapter: static
metrics: [faithfulness, context_precision, answer_relevancy]
evaluator_config:
  ragas_model: gpt-4o-mini          # any OpenAI model; see provider note below
  ragas_embedding_model: text-embedding-3-small
```

Same `BaseEvaluator` contract, same config shape — `evaluator_config` passes
extra kwargs straight to the evaluator's constructor (mirrors `adapter_config`
for adapters).

**Provider note:** unlike the built-in `rag` track (fully provider-agnostic
via LiteLLM), the ragas-backed evaluator manages its own LLM/embedding calls
and defaults to OpenAI. For another provider, pass your own `ragas_client`
via `evaluator_config`, pointed at any OpenAI-compatible endpoint — see
[ragas's LLM Adapters guide](https://docs.ragas.io/en/stable/howtos/llm-adapters/).
This is the real tradeoff of using ragas's metrics instead of kalibrag's own:
less provider-agnostic, in exchange for peer-reviewed metric implementations.

**Tested RC2 dependencies** — On Windows with Python 3.12, all eight Ragas
tests passed with `ragas==0.4.4` and `langchain-community==0.3.31`.
Use the [constrained installation](#local-wheel--constrained-python-312-verification-profile) to reproduce this
combination. If an import fails, check the installed versions with
`python -m pip show ragas langchain-community` and run `python -m pip check`.

## Python SDK (`kalibrag.api`)

Run single- or multi-track evaluations and cross-framework comparisons programmatically:

```python
from kalibrag import aevaluate, compare, evaluate

rows = [
    {
        "input": "What year was the Eiffel Tower completed?",
        "context": ["The Eiffel Tower was completed in 1889."],
        "reference": "1889",
        "metadata": {"precomputed_output": "It was completed in 1889."},
    }
]

result = evaluate(
    rows,
    track=["rag", "text_similarity"],
    judge_backend="dummy",
    judge_model="dummy",
)
print(result.scores)
```

- `evaluate(...)` / `await aevaluate(...)`: accept a `.jsonl` path, list of dicts, or list of `EvalExample`s, returning an `EvaluationResult` (`.scores`, `.passed`, `.threshold_failures`, `.per_example`, `.save_report()`, `.to_dataframe()`). Also accepts `thresholds`, `evaluator_config`, `cache_dir`, `save_run`, `run_id`, and `runs_dir`.
- `compare(data, frameworks=None, ..., faithfulness_mode="strict", max_tokens=None)`: evaluates shared text-only contexts via `build_normalized_context(..., graph_evidence="none")` across `kalibrag`, built-in `zero_shot`, and installed optional frameworks (`deepeval` v2 thinking-safe, `ragas`, `trulens`, `ragchecker`). Validates framework names upfront, forwards `faithfulness_mode` and optional `max_tokens` (leaving it unset by default so `LiteLLMJudge` uses `8192 -> 16384` auto-escalation), guards non-OpenAI baselines when no OpenAI-compatible `api_base` is configured, and returns a `ComparisonResult` with `coverage`, `itt_accuracy`, `accuracy_ci_95`, `roc_auc`, `ece`, `brier_score`, `failure_counts`, and matched-completion `pairwise` agreement/correlation metrics (`pearson_r`, `spearman_rho`, `cohens_kappa`, `mcnemar_p_value`).

## Statistical Calibration, Comparison Metrics, & Pytest CI Helpers

- **Probability calibration & ARES PPI (`kalibrag.core.calibration`)**: `compute_brier_score`, `compute_ece`, `IsotonicCalibrator` (PAVA), `ConformalCalibrator` (marginal and Mondrian split conformal prediction sets), and `ppi_confidence_interval` are re-exported directly from `kalibrag`.
- **Statistical comparison primitives (`kalibrag.core.stats`)**: `roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, and `paired_bootstrap_test` are zero-dependency and re-exported directly from `kalibrag`.
- **Pytest helpers (`kalibrag.pytest_plugin`)**: import `assert_faithful` / `aassert_faithful` (`threshold=0.9`), `assert_rag_quality` / `aassert_rag_quality` (`min_faithfulness=0.9`, `min_relevancy=0.7`), and `assert_graph_grounded` / `aassert_graph_grounded` (`min_utilization=0.5`, optional `min_connectivity`) for diagnostic sync/async CI test assertions.
- **Pre-publish audit extra (`kalibrag[audit]`)**: includes `bandit`, `twine`, `check-wheel-contents`, `pip-audit`, and `ruff`; CI enforces static security scans, strict distribution metadata checks, wheel layout checks, and zero-skip tests before TestPyPI/PyPI publication.

## Extending kalibrag

Every piece is swappable the same way — a dotted path in config, pointing at
a class in *your* repo:

| Extension point | Contract | Config key |
|---|---|---|
| New track | `kalibrag.contracts.BaseEvaluator` | `track` |
| Your own system | `kalibrag.contracts.BaseAdapter` | `adapter` |
| Custom judge logic | `kalibrag.contracts.BaseJudgeBackend` | `judge_backend` |
| Custom output format | `kalibrag.contracts.BaseReporter` | `reporter` |

Each contract has exactly one required method. Implement it, reference it by
dotted path, done. Dotted paths are resolved with the config file's own
directory on `sys.path`, so an extension module can sit next to
`config.yaml` even when kalibrag is launched through its console script from
another working directory.

```python
# my_eval.py
from kalibrag.contracts.evaluator import BaseEvaluator

class SummarizationEvaluator(BaseEvaluator):
    METRIC_DESCRIPTIONS = {"length_ratio": "Output length / reference length."}  # optional, shows up in the report

    def __init__(self, judge, metrics=None):
        self.judge = judge

    def evaluate(self, example_input, output, reference, context, metadata):
        # your metrics here — length ratio, ROUGE against reference, a
        # judge call via self.judge.score(prompt), whatever the track needs
        ...
```
```yaml
track: my_eval:SummarizationEvaluator
```

### Why no plugin ecosystem (entry-points, `pip install kalibrag-*`)

On purpose. Auto-discovered third-party packages mean kalibrag ends up
implicitly responsible for other people's code breaking on a new release —
that's not sustainable for a project maintained by one person. Dotted-path
config gives you the same practical extensibility (write a class, point
config at it) without kalibrag ever importing code it doesn't own. If you
want to share an evaluator, publish it as a normal package and tell people
its dotted path.

## Contract stability

`BaseEvaluator`, `BaseAdapter`, `BaseJudgeBackend`, and `BaseReporter` each
still have one required method, but the package is **pre-1.0 and the
contracts are still evolving**. Required signatures have changed before and
may change again before 1.0. Pin the kalibrag version used by your project,
keep custom extensions small, and read the release notes when upgrading.
There is no frozen 1.x compatibility promise yet.

## Status

**`kalibrag` is in beta — published to [TestPyPI](https://test.pypi.org/project/kalibrag/) only** (production PyPI deferred until `v1.0.0`; `0.7.0` supersedes `0.4.3` and carries `0.4.4`–`0.6.0`).
`v0.7.0` refreshes all headline shadow benchmarks (`docs/v070-benchmark-results.json`, 6 frameworks on prompt `2.5.0`), adds the disjoint 24-row unseen holdout (`examples/v070_unseen_holdout.jsonl`), records the cloud `deepseek-v4p1-flash` vs. local `Qwen3.5-9B` calibration/conformal/PPI/stage-latency matrix (`docs/v070-calibration-results.json`), and regenerates all README SVGs byte-identically from committed JSON artifacts.
Prompt `2.5.0` ([`ADR-018`](docs/DECISIONS.md#adr-018)): `v0.7.0` 24-row unseen holdout cloud **`24/24`** single-pass and **`23/24`** decoupled, local **`23/24`** `Qwen3.5-9B` in both modes; earlier 8-pair Fireworks holdout **`16/16`** per mode ([JSON](docs/v041-prompt250-unseen-results.json)); local `Qwen3.5-9B` ([JSON](docs/qwen35-9b-250-results.json)) **`8/8`** both modes.
Per [`ADR-017`](docs/DECISIONS.md#adr-017), `single_pass` remains default for cost/latency and `decoupled` is recommended for small local judges (e.g. 4B) and accuracy-sensitive runs.
See [VALIDATION_PLAN.md](docs/VALIDATION_PLAN.md#release-evidence-matrix) for versioned CI/TestPyPI/smoke matrix provenance, and [MIGRATION_AND_EXTENSIONS.md](docs/MIGRATION_AND_EXTENSIONS.md) for the `0.4.x → 1.0.0` upgrade path, SemVer policy, extension cookbook, and troubleshooting table. Next phases (`v0.9.0` → `v1.0.0`) are tracked in [ROADMAP_1_0.md](docs/ROADMAP_1_0.md).

KalibRAG includes six evaluation tracks (`rag`, `graph`,
`retrieval`, `text_similarity`, `generic`, plus optional `ragas`), three
built-in adapters (`static`, `http`, `callable`), `EnsembleJudge`,
separate judge-usage metering, standalone statistical calibration/PPI,
OpenInference telemetry, and the `pytest` CI assertion plugin. The graph track
and span-offset metrics are experimental diagnostics, not release gates.

## Contributing

Issues and PRs welcome. No SLA on response time — this is maintained by one
person alongside other work.

Before proposing a feature or change, check the
[Scope & Contribution Filter](docs/GUARDRAILS.md#3-scope--contribution-filter-issues-fixes--upgrades)
for what is accepted, deferred to upcoming milestones (`v0.8.0`–`v1.0.0`), or out of scope (no servers/UI/DBs, no required heavy deps, no silent fallbacks, no unvalidated prompt patches).

When filing a bug report or trying to break `kalibrag`, please include:
1. `kalibrag --version`, Python version, judge model (`judge_model` / `api_base` host), and the output of `kalibrag validate --config <path>` (runs offline with 0 LLM calls).
2. A minimal `.jsonl` example + expected vs. actual scores or traceback (redact API keys and private prompts).

## License

MIT — see [`LICENSE`](LICENSE).
