# VALIDATION_PLAN.md — Library Verification & Pre-Publish Audit Matrix

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

This document defines the automated verification, critical edge-case coverage, cross-framework comparison diagnostics, and pre-publish packaging/security checks for `kalibrag`.

## `BF-029` — `RGB information_integration` Row-by-Row Audit (`v0.7.0`)

Audited all **15** `information_integration` rows from `_local_archive/benchmarks_v034/rgb_60.jsonl` against the `v0.7.0` checkpoints in `_local_archive/v070_shadow_rerun/checkpoints/`:

| `id` | `y` | `kalibrag` | `zero_shot` | `ragas 0.4.4` | `trulens` | `deepeval` | `kalibrag` OK |
|---|---:|---:|---:|---:|---:|---:|---|
| `clean_srag_rgb_300_153` | `0` | `0.23` | `0.00` | `0.00` | `0.50` | `0.00` | `True` |
| `clean_srag_rgb_300_158` | `1` | `1.00` | `1.00` | `0.50` | `1.00` | `0.00` | `True` |
| `clean_srag_rgb_300_163` | `0` | `0.12` | `0.00` | `0.00` | `0.50` | `0.00` | `True` |
| `clean_srag_rgb_300_164` | `1` | `0.23` | `0.00` | `0.50` | `ERR` | `0.00` | `False` |
| `clean_srag_rgb_300_171` | `0` | `0.23` | `0.00` | `0.00` | `0.67` | `0.00` | `True` |
| `clean_srag_rgb_300_172` | `1` | `0.23` | `0.00` | `0.50` | `ERR` | `0.00` | `False` |
| `clean_srag_rgb_300_174` | `1` | `0.23` | `0.00` | `0.50` | `1.00` | `0.00` | `False` |
| `clean_srag_rgb_300_180` | `1` | `0.23` | `0.00` | `0.50` | `ERR` | `0.00` | `False` |
| `clean_srag_rgb_300_186` | `1` | `0.23` | `0.10` | `0.50` | `1.00` | `0.00` | `False` |
| `clean_srag_rgb_300_194` | `1` | `0.23` | `0.20` | `0.50` | `1.00` | `0.00` | `False` |
| `clean_srag_rgb_300_195` | `0` | `0.23` | `0.00` | `0.00` | `ERR` | `0.00` | `True` |
| `clean_srag_rgb_300_201` | `0` | `0.23` | `0.00` | `0.50` | `ERR` | `0.33` | `True` |
| `clean_srag_rgb_300_205` | `0` | `0.23` | `0.00` | `0.00` | `1.00` | `0.00` | `True` |
| `clean_srag_rgb_300_208` | `1` | `0.23` | `0.00` | `0.50` | `1.00` | `0.00` | `False` |
| `clean_srag_rgb_300_215` | `0` | `0.23` | `0.00` | `0.50` | `ERR` | `0.00` | `True` |

**Verified root cause (`7/7` misses):** Every single missed row (`164`, `172`, `174`, `180`, `186`, `194`, `208`) is a 2-part question where the **second required fact is absent from all 6 retrieved context chunks** (`0` occurrences in full context: `everything everywhere`, `djokovic`/`men's singles`, `five`/`5 titles`/`five titles`, `march 14`/`14, 2023`, `swiatek`/`iga`, `bernanke`/`economics`, `group g`). `kalibrag` (`strict`: `1 SUPPORTED + 1 UNGROUNDED = 0.225`), `zero_shot` (`0.00–0.20`), and `deepeval` (`0.00`) all correctly detected the unsupported claim. `ragas 0.4.4` scored `0.50` (`1/2` proportional ratio) on all 7 rows, passing `>= 0.50` via **proportional dilution** — the exact bias KalibRAG's `strict` mode is designed to prevent. *(On the 8 negative rows `y=0`, `kalibrag` scored `8/8` while `ragas` false-passed `201` and `215` at `0.50`.)*

## Question-Grouped Calibration on EnterpriseRAG-Bench (`BF-024` follow-up)

Offline evaluation of `docs/feedback_artifacts/mbachaud_enterpriserag_bench/scores.csv` (`864` total rows; **`863`** scored `answer_correctness`, `1` empty, `10` rows carried unrelated `faithfulness_decoupled` errors). Deterministic `70/30` **question-grouped** split (`random.Random(42)` over `216` unique `benchmark_question_id`s; zero question overlap): **`151` train questions (`603` rows)** / **`65` held-out eval questions (`260` rows)**.

- **`IsotonicCalibrator`:** ECE **`0.0863` → `0.0527`**, Brier **`0.0658` → `0.0609`**, ROC-AUC **`0.9645` → `0.9674`**, `acc@0.50` **`0.9077`** → `acc@0.70` / `iso_acc@0.50` **`0.9154`**.
- **3-band split on held-out `260` rows:** reject `< 0.50`: `50` (`3` right); review `[0.50, 0.70)`: `36` (`13.85%`: `17` right, `19` wrong); pass `>= 0.70`: `174` (`2` wrong); auto-decided error rate **`2.23%`** (`5/224`).
- **`ConformalCalibrator(alpha=0.10)`:** target coverage `0.90`, empirical coverage **`0.8962`**, singleton rate **`0.9808`**, ambiguous rate **`0.0`**, empty rate `0.0192`.
- *Caveats:* Single benchmark, Claude Opus reference grades (no human grading), local `qwen3.5:9b` judge, 4 retrieval setups per question.

## `BF-025` — `answer_correctness` Prompt `2.0.0` A/B Validation ([`ADR-027`](DECISIONS.md#adr-027))

Local `Qwen3.5-9B-UD-Q4_K_XL` (`llama-server`, `--reasoning off`, `--cache-ram 0 -ngl 0 -c 2048`, `temperature=0.0`, `max_tokens=1024`; full per-case output in [`v080-answer-correctness-ab-results.json`](v080-answer-correctness-ab-results.json), `SECRET_SCAN=CLEAN`):

- **Primary gate (16 disjoint unseen holdout cases, 4 × 4):**
  - `baseline_v1`: **`11/16`** (`consistent_extra_detail 4/4`, `contradictory_extra_detail 3/4`, `out_of_range_numeric 3/4` [`num_1`: `0.6`], `partial_omission 1/4`, `0` false hallucination alarms).
  - `candidate_v2`: **`12/16`** (`consistent_extra_detail 4/4`, `contradictory_extra_detail 3/4`, **`out_of_range_numeric 4/4`** [`num_1`: **`0.0`**], `partial_omission 1/4`, `0` false hallucination alarms). Zero regressions → promoted to **`ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"`** (`PROOF_PROMPT_VERSION` frozen at `"2.5.0"`).
- **Separate diagnostic replay (`examples.md`, not used for tuning):** `baseline_v1` `1/7` (`erb_458`: `0.8`; `erb_434`: `0.0`; `erb_300/402/404`: `0.5`; `erb_274`: `0.9`; `erb_262`: `0.85`). `candidate_v2` completed `1/7` (`erb_434`: `0.5`, still below `0.8`); `erb_458` timed out under local CPU `max_tokens=1024` / `timeout=240` and `llama-server` was stopped cleanly (`LLAMA_PROCESS=NONE`).

## `v0.8.0` Verification *(branch `dev/v0.8.0` — unpublished)*

- **Phase A (`a48429b`):** Bumped `constraints.txt` `pillow==13.0.0 → 13.1.0` (`pip-audit`: `No known vulnerabilities found`, exit `0`; removed `--ignore-vuln CVE-2026-137940` and expiry guard from `.github/workflows/ci.yml`; marked [`ADR-026`](DECISIONS.md#adr-026) `superseded`). Added `.github/dependabot.yml` (`c33738c`), `metadata["answer_correctness_reasoning"]` (`BF-026`), opt-in `verification_retries: int = 0` (`BF-027`), Ollama `presence_penalty: 0` tip (`BF-028`), and `tests/test_v080_phase_a.py` (`9 passed`).
- **Phase B (`03c54f3`):** Added `hypothesis>=6.100` (`[dev]`, `requirements-dev.txt`), `tests/test_v080_fuzz.py` (fixed `UnicodeDecodeError` in `FileCache.get_entry()` and non-`dict`/non-`EvalExample` validation in `to_eval_examples()` / `load_dataset()`), and `tests/test_v080_soak.py` (`N=2,000` sync/async + cancellation soak; `21 passed`).
- **Phase C (`3b09c8c`):** Completed `BF-029` (`RGB information_integration`), ERB question-grouped calibration, and `BF-025` (`ADR-027`, `ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"`; `PROOF_PROMPT_VERSION` frozen at `"2.5.0"`). Full suite passed: **`600 passed, 6 skipped in 128.20s`**.
- **Phase D (local `dev/v0.8.0`, Windows Python `3.14.7`, `.venv`):**
  - Added [`docs/MIGRATION_AND_EXTENSIONS.md`](MIGRATION_AND_EXTENSIONS.md), [`tests/test_docs_links.py`](../tests/test_docs_links.py), and [`tests/test_v080_coverage.py`](../tests/test_v080_coverage.py).
  - Regenerated `docs/assets/kalibrag-validation.svg` (`tools/render_validation.py`) and `docs/assets/kalibrag-demo.gif` (`600994 → 603478` bytes). (`docs/assets/kalibrag-benchmark.svg` unchanged — `v0.7.0` shadow benchmarks were not rerun.)
  - Coverage run (`pytest --cov=kalibrag --cov-report=term-missing -q -k "not soak"`): **`604 passed, 1 failed, 6 skipped, 3 deselected in 81.53s`** (`test_docs_links.py` caught 3 stale `#upgrading-from-039-to-070` anchors, fixed to `#upgrading-from-039-to-080`); **`TOTAL 7285 stmts, 749 miss, 90%`** (up from `88%` / `860` miss; `ragas_backed.py` accounts for `88` skipped lines on Python `3.14`, i.e., `90.8%` excluding `ragas_backed.py` — still below the `92%` `ROADMAP_1_0.md` exit gate until further `api.py` / `baseline_harnesses.py` / `graph.py` coverage is added).
  - `ruff check kalibrag tests`: **`All checks passed!`**
  - `pyright`: **`0 errors, 0 warnings, 0 informations`**
  - `bandit -r kalibrag -ll -ii`: **`No issues identified`** (`0` Medium/High, `4` Low, `12243` LOC)
  - `twine check --strict dist/*`: **`PASSED`** (wheel & sdist)
  - `check-wheel-contents dist/kalibrag-0.8.0-py3-none-any.whl`: **`OK`**

| Local `0.8.0` artifact | Bytes | SHA-256 |
|---|---:|---|
| `kalibrag-0.8.0-py3-none-any.whl` | `198637` | `535499a140da64350cfaae7cf91dc1054475f683576af5744e95f29ed2e4f1c0` |
| `kalibrag-0.8.0.tar.gz` | `476945` | `ab08c943c43200b40a97e1f0da3d977baac0375dd234ae39f83774877ccdeb9b` |

## `v0.7.0` Empirical Benchmark & Calibration Refresh *(local `dev/v0.7.0`)*

- **Step 1 — Reproducible runner & disjoint 24-row unseen holdout (`3705bb0`):** Added [`examples/v070_benchmark_suite.py`](../examples/v070_benchmark_suite.py) and [`examples/v070_unseen_holdout.jsonl`](../examples/v070_unseen_holdout.jsonl) (`multi_hop`/`abstention`/`temporal`, 8 each, 4/4 label balance; `PROOF_PROMPT_VERSION = "2.5.0"` frozen per `ADR-017`). Verified dataset SHA-256 hashes against `_local_archive/benchmarks_v034/dataset_manifest.json`:
  - `ragbench_60`: `5bbc0279ac33721716eff2d243a45b809c6b98f6c2a1f096587c952c46a4d7ff`
  - `rgb_60`: `d5d4104fa0c41cfdeeaf9b5dc124d767fc327f64bc2bff4e6c19e17f4734198a`
  - `frames_50`: `10a0519e868561edcacfd3d87ec12e474310c27016f376cc762deca403bd1886`
- **Step 2 — 6-framework shadow benchmark refresh ([`v070-benchmark-results.json`](v070-benchmark-results.json), rerun on `kalibrag 0.7.0`):** Uncached Fireworks `accounts/fireworks/models/deepseek-v4p1-flash` (`temperature=0.0`, `max_tokens=8192`, isolated Python `3.12.14` venvs: `litellm==1.80.0` for 5-framework venv, `litellm==1.115.1` for isolated `ragchecker==0.1.9` / `refchecker==0.2.17`; `SECRET_SCAN=CLEAN`).
  - `RAGBench N=60` ITT: `kalibrag` **`0.6833`** (`55/60`, `acc=0.7455`, `auc=0.7467`, `ece=0.1921`, `brier=0.2296`, `err=8.3%`), `zero_shot` **`0.6833`** (`60/60`, `err=0.0%`), `ragas` `0.6000` (`err=6.7%`), `trulens` `0.5833` (`err=0.0%`), `ragchecker` `0.5833` (`err=5.0%`), `deepeval` `0.3667` (`err=31.7%`).
  - `RGB Pooled N=60` ITT: `kalibrag` **`0.8000`** (`60/60`, `auc=0.8739`, `ece=0.1533`, `brier=0.1587`, `negative_rejection 0.867`), `ragas` `0.7833` (`info_integration 0.867` vs `0.533`), `zero_shot` `0.7500`, `trulens` `0.6500`, `deepeval` `0.4500`.
  - `FRAMES Arm B N=25` ITT: `kalibrag` **`1.0000`**, `zero_shot` **`1.0000`**, `trulens` `0.8400`, `ragas` `0.5200`, `deepeval` `0.4000`. (`FRAMES Arm A`: `kalibrag`/`zero_shot`/`trulens`/`deepeval` `25/25`, `ragas` `23/25`.)
  - **Isolated replay ([ADR-025](DECISIONS.md#adr-025)).** Reconstructed all 360 RAGBench evaluations from the original six sets of 60 checkpoints. The updated merge reproduced every prior summary field, including all 52 matched judgments, without new provider calls. The [offline check](TESTS-INSTRUCTIONS.md#shadow-070) uses the committed labels and score columns. Both isolated installation profiles passed dependency resolution in Python 3.12 dry runs.
- **Step 3 — [Calibration rerun](v070-calibration-results.json)** on `0.7.0` (Fireworks: `16,384` tokens, `10` workers; local `Qwen3.5-9B-UD-Q4_K_XL`: `2,048` tokens, `--reasoning off`, server stopped cleanly). Failed judgments count as misses and are excluded from probability metrics per [ADR-024](DECISIONS.md#adr-024).
  - Fireworks holdout `single_pass` 24/24 (100.00% ITT, 0 errors, $0.040812) and `decoupled` 23/24 (95.83% ITT, 1 error, $0.038984).
  - Fireworks RAGBench `single_pass` 44/60 (73.33% ITT, 2 errors, $0.277311) and `decoupled` 42/60 (70.00% ITT, 1 error, $0.373177).
  - Local `Qwen3.5-9B-UD-Q4_K_XL` `holdout_24` (rerun on `0.7.0`, `max_tokens=2048`): `23/24` both modes (`single_pass` `110,097.1ms`/doc, `39,807` tokens, `3/4` temporal diag; `decoupled` `100,639.6ms`/doc, `28,779` tokens, `4/4` temporal diag, `extraction 23,814.8ms`, `verification 78,780.4ms`, `1` fallback `31,846.2ms`).
  - Local `Qwen3.5-9B-UD-Q4_K_XL` 8-case prompt `2.5.0` suite ([`qwen35-9b-250-results.json`](qwen35-9b-250-results.json), rerun on `0.7.0`, `max_tokens=2048`): `8/8` checks & `8/8` exact verdicts in both `single_pass` (`9,407` + `3,134` tokens) and `decoupled` (`5,931` + `1,974` tokens).
  - Small calibration splits yielded ambiguous conformal sets. See the per-mode valid counts and split sizes in the JSON.
- **Step 4 — Local `v0.7.0` verification & build (Windows Python `3.12.14` with RAGAS `0.4.4`):**
  - `pytest -q`: **`573 passed, 0 skipped in 40.26s`** (includes byte-identical SVG verification for both `kalibrag-benchmark.svg` and `kalibrag-validation.svg`).
  - `ruff check kalibrag tests examples/v070_benchmark_suite.py tools/render_benchmark.py tools/render_validation.py`: **`All checks passed!`**
  - `pyright`: **`0 errors, 0 warnings, 0 informations`**
  - `bandit -r kalibrag -ll -ii`: **`No issues identified`** (`0` Medium/High, `4` Low, `12093` LOC)
  - `twine check --strict dist/*`: **`PASSED`** (wheel & sdist)
  - `check-wheel-contents dist/kalibrag-0.7.0-py3-none-any.whl`: **`OK`**

  - Installed the wheel and sdist into separate fresh Python 3.12.14 environments. Both reported `kalibrag 0.7.0` and passed `kalibrag demo`.
  - Verified all 133 installed packages with `uv pip check`. Core `pip-audit -r requirements.txt` reported no known vulnerabilities. Optional `ragas 0.4.4 -> pillow 13.0.0` triggers `CVE-2026-137940` (no upstream fix yet), tracked under a time-boxed 30-day optional CI exception expiring `2027-01-27` ([ADR-026](DECISIONS.md#adr-026)).
  - Fireworks usage across 168 attempted judgments totaled $0.730284. Three empty RAGBench responses and one malformed holdout response counted as misses. All ITT totals were independently checked against the frozen labels.

| Local `0.7.0` artifact | Bytes | SHA-256 |
|---|---:|---|
| `kalibrag-0.7.0-py3-none-any.whl` | `195572` | `2bfbd8d5d2476d0402ef400c398b3cb131ddb22f34d8664cb1b4137dbf6e84ff` |
| `kalibrag-0.7.0.tar.gz` | `459459` | `96311a6ab8c1808ff9d04c0bf41743f19b7ce9c9075eda0d2833d6fa830469a0` |

| Published TestPyPI `0.7.0` artifact | Bytes | SHA-256 |
|---|---:|---|
| `kalibrag-0.7.0-py3-none-any.whl` | `194212` | `8d56fa07e24d614eede66ce8f18d91cc83d0115d317cb277d731c77079f98596` |
| `kalibrag-0.7.0.tar.gz` | `452694` | `21c9492202094d6e913eaa13237645b25ae38fc3634d53a9c80588b3a2a012cb` |

## `v0.6.0` Pre-`1.0` Ergonomics & Schema Verification *(local `dev/v0.6.0`)*

- **Step 1 — Zero-clone `kalibrag demo` (`8613c82`, `BF-014`, `ADR-022`):** Packaged `kalibrag/data/demo/{config.yaml,dataset.jsonl,recorded_responses.json}` + `kalibrag/demo.py` (`RecordedDemoJudge`, `materialize_demo_files()`, `run_demo()` via `importlib.resources`) and `kalibrag demo [--dir <path>] [--keep] [--overwrite]`. Added outside-checkout `kalibrag demo` smoke checks to `.github/workflows/testpypi-smoke.yml`. Verified in a clean Python `3.12.14` venv outside the repo checkout (`check_wheel_contents` `OK`, `kalibrag.exe demo` zero stray files, `demo --dir` + `assert --isolated` passed).
- **Step 2 — Standalone `build_normalized_context` metadata guard (`6ae59e5`):** Added `prepare_shared_eval_inputs()` (exported in `kalibrag.__all__`), updated `build_normalized_context()` docstring, and reused `prepare_shared_eval_inputs()` in `kalibrag.compare()`. Verified `graph_evidence="none"` non-leakage/non-mutation and `graph_evidence="oracle"` non-duplication.
- **Step 3 — Pre-`1.0` config, schema & deprecation audit (`6d369a6`, `ADR-023`):** Added `RUN_STORE_SCHEMA_VERSION = "1.0"` to `RunStore.save()` with legacy `v0.3.x`–`v0.5.0` read fallback (`"0.x-legacy"`) and corrupt-payload validation (`ValueError`); added `"schema_version": "v3"` to `FileCache.set()` (`cache_key()` unchanged); extended `EvalConfig` bool-rejection guard to `max_concurrency`; displayed `Schema` in `kalibrag runs show`; recorded final pre-`1.0` persistence and CLI exit-code contracts in [ONTOLOGY.md](ONTOLOGY.md) and [ARCHITECTURE.md](ARCHITECTURE.md).
- **Step 4 — Local `v0.6.0` verification & build (Windows Python `3.14.7`, `.venv`):**
  - `pytest -q`: **`555 passed, 6 skipped in 44.34s`**
  - `ruff check kalibrag tests tools/render_validation.py tools/render_benchmark.py`: **`All checks passed!`**
  - `pyright`: **`0 errors, 0 warnings, 0 informations`**
  - `bandit -r kalibrag -ll -ii`: **`No issues identified`** (`0` Medium/High, `4` Low, `12093` LOC)
  - `twine check --strict dist/*`: **`PASSED`** (wheel & sdist)
  - `check-wheel-contents dist/kalibrag-0.6.0-py3-none-any.whl`: **`OK`** (includes `kalibrag/demo.py` and `kalibrag/data/demo/*`)
  - Markdown local file-link check: **`checked=411 missing=0`**

| Local `0.6.0` artifact | Bytes | SHA-256 |
|---|---:|---|
| `kalibrag-0.6.0-py3-none-any.whl` | `192838` | `f08c2ee475c7c6f3e3584581e5e0029f2043a8b96b98167a9f3bee330dc3ad4c` |
| `kalibrag-0.6.0.tar.gz` | `385296` | `49b35c8a65cad802cc4c3c7eecccfdd389fd99c30275395e08e1e0a96b4bad6a` |

## `v0.5.0` Phase 10 Verification *(local `dev/v0.5.0`)*

- **`BF-007` — Variance-aware diffing (`e62ee50`, `ADR-019`):** Opt-in `repeats: int = 1` (cache-bypassing when `> 1`), `repeat_stats` / `repeat_summary` (persisted in `RunStore` & excluded from auto-ID), `classify_regressions()`, `summarize_metric_significance()` (`paired_bootstrap_test` as `B - A`), and CLI `--repeats`/`--noise-tolerance`/`--bootstrap` (`95%% CI`). Verified in `tests/test_v050_phase10.py` (`537 passed, 6 skipped`, `ruff`/`pyright`/`bandit` clean).
- **`BF-009` — Temporal contradiction breakdown (`64ab097`, `ADR-020`):** Advisory `rag_diagnostics.contradiction_breakdown` (`stale_context_conflict` vs `direct_fabrication_or_conflict`) from optional `context_metadata` and `reference_date`; `PROOF_PROMPT_VERSION = "2.5.0"`, primary `CONTRADICTED` verdicts, and `contradiction_rate` unchanged.
  - **Live local `Qwen3.5-9B-UD-Q4_K_XL` 3-case temporal holdout** (`decoupled`, `llama.cpp b13559` CPU, `--reasoning off`, `temperature=0.0`):
    - `stale-policy` (`15 MB`, `249.2s`): `CONTRADICTED` (cited 2026 chunk) → `stale_context_conflict` (`answer_aligned_with_superseded_chunk`, `stale_rate=1.0`).
    - `pure-fabrication` (`250 MB`, `156.8s`): `CONTRADICTED` (cited both chunks) → `direct_fabrication_or_conflict` (`direct_conflict`, `direct_rate=1.0`).
    - `current-policy` (`50 MB`, `175.1s`): `CONTRADICTED` *(observed judge limitation: with unlabelled mixed-revision context, judge cited superseded 2024 `15 MB` chunk)* → `stale_context_conflict` (`cited_stale_or_expired_chunk`, `stale_rate=1.0`). Diagnostic accuracy `3/3`.
- **`BF-010` — GraphRAG entity-bridging hop coverage (`32a13c5`, `ADR-021`):** Deterministic `compute_bridge_hop_coverage()` (exported in `kalibrag.__all__`) and `"bridge_hop_coverage"` in `GraphEvaluator.ALL_METRICS`. Verified broken bridge vs lexical endpoint overlap, partial 3-hop chain (`0.5` vs `multi_hop_path_coverage=0.0`), `0`-indexed int / dict edges, empty/1-hop omission, and sync/async parity.

## `v0.4.6` Phase 9 Verification *(local `dev/v0.4.6`)*

- **Step 1 — `BF-021` live local `Qwen3.5-9B` stage-latency check** (`Qwen3.5-9B-UD-Q4_K_XL`, `llama.cpp b13559` CPU, `--reasoning off`, `temperature=0.0`, 2 docs, uncached):
  - `single_pass`: `2` calls, `3,117` tokens, `faithfulness=0.5`, total `192,298.3ms`, mean `96,149.2ms/doc` (`p50=96,149.2ms`, `p95=98,210.3ms`), SUT `latency_ms=0.008ms`.
  - `decoupled`: `4` calls, `2,081` tokens, `faithfulness=0.5`, total `179,095.9ms`, mean `89,548.0ms/doc` (`p50=89,548.0ms`, `p95=99,594.3ms`), `extraction` mean `20,053.0ms` / p95 `21,893.7ms`, `verification` mean `69,495.0ms` / p95 `77,700.6ms`, SUT `latency_ms=0.006ms`.
  - Offline verification: `pytest -q` `532 passed, 6 skipped`, `ruff` clean, `pyright` `0` errors, `bandit` `0` Medium/High.
- **Step 2 — GitHub Actions Node 24 & Python `3.14` (`6ca2741`):** Upgraded all 4 workflow files to verified `node24` tags (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, `actions/stale@v11`) and added Python `3.14` to `ci.yml` and `testpypi-smoke.yml`. Remote execution pending approved push/dispatch.
- **Step 3A — Constrained Python `3.12.14` `.[dev,ragas,text-metrics]`:**
  - `uv pip check`: `133` packages compatible.
  - `pytest tests/ -q -rs`: **`538 passed, 0 skipped in 147.36s`**.
  - Core `pip-audit -r requirements.txt`: **`No known vulnerabilities found`**.
  - Optional `pip-audit` (frozen 132 non-editable pkgs): **`1` unfixed upstream transitive advisory** — `pillow==13.0.0` (pulled by `ragas==0.4.4`, `CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9`, `ImageMath` `INT32_MIN / -1` TIFF `SIGFPE`, `fix_versions=[]`; `13.0.0` is latest on PyPI). Not invoked by `kalibrag`; `.github/workflows/ci.yml` was not weakened with `--ignore-vuln`.
- **Step 3B — Optional integration dry-run resolution (Python `3.12.14`, `uv` dry-run only — no multi-GB weights or live TruLens API runs):**
  - `ragchecker` standalone: `121` pkgs (`ragchecker==0.1.9`, `refchecker==0.2.17`, `accelerate==0.31.0`, `transformers==4.57.6`, `torch==2.16.0`).
  - `ragchecker` + `transformers>=5`: **unsatisfiable** (all `refchecker` versions pin `transformers>=4.41,<5.0`).
  - `bert-score>=0.3` + core: `88` pkgs (`bert-score==0.3.13`, `transformers==5.27.1`, `torch==2.16.0`, `numpy==2.5.5`) — conflicts with `ragchecker`; keep `ragchecker` isolated.
  - `trulens` + core + `ragas`: `216` pkgs (`trulens==2.17.2`, `trulens-eval==2.17.2`, `ragas==0.4.4`, `litellm==1.115.1`, `pydantic==2.14.4`).
  - `trulens-eval` + core: `177` pkgs (`trulens-eval==2.17.2`, `litellm==1.115.1`, `pydantic==2.14.4`).
- **Step 3C — Outside-checkout upgrade (`kalibrag==0.4.3` TestPyPI → local `dev/v0.4.6` wheel):**
  - `RunStore.load('from-043')`, new run save, `kalibrag diff from-043 upgraded`, `validate`, `run --isolated`, and `assert --isolated` all passed (`exit 0`, zero regressions).
  - `FileCache` recorded a clean **one-time miss** (`hits=0, misses=1`) on the `0.4.3` entry because Audit Wave 2 (`3b23e4e`) changed `cache_key` from pipe-delimited string concatenation to a canonical JSON array; repeat calls under the upgraded wheel hit cleanly (`hits=1, misses=0`).

## `v0.4.1` prompt `2.5.0` unseen holdout (Phase 7)

General verdict-boundary clarification in `_PROOF_FAITHFULNESS_PROMPT` (`PROOF_PROMPT_VERSION = "2.5.0"`, [`ADR-018`](DECISIONS.md#adr-018)), evaluated uncached on Fireworks `deepseek-v4p1-flash` (`temperature=0.0`) over 8 disjoint unseen pairs (2 modality, 2 deadline, 2 condition/prerequisite, 2 scope/negation — [`v041-prompt250-unseen-results.json`](v041-prompt250-unseen-results.json), runnable script [`examples/prompt250_holdout.py`](../examples/prompt250_holdout.py)):

- **`single_pass`:** **`8/8`** swaps marked `CONTRADICTED` (`faithfulness < 0.5`), **`8/8`** faithful controls at `1.0` (`48` calls, `38,276` tokens, `$0.0185`).
- **`decoupled`:** **`8/8`** swaps marked `CONTRADICTED` (`faithfulness < 0.5`), **`8/8`** faithful controls at `1.0` (`64` calls, `43,065` tokens, `$0.0327`).
- `_modal_review()` fired on only **`3/8`** swaps (`0` false fails).
- **Local Qwen3.5 9B (`Qwen3.5-9B-UD-Q4_K_XL`, `llama.cpp b13559`, CPU, `--reasoning off`, default local model going forward, [`qwen35-9b-250-results.json`](qwen35-9b-250-results.json)):**
  - **`single_pass`:** **`8/8`** recorded checks / **`8/8`** exact intended verdicts (`modal_usage`: `6` calls, `9,407` tokens; `additional_usage`: `2` calls, `3,134` tokens).
  - **`decoupled`:** **`8/8`** recorded checks / **`8/8`** exact intended verdicts (`modal_usage`: `12` calls, `5,931` tokens; `additional_usage`: `4` calls, `1,974` tokens).
- **Local Qwen3 4B *(historical)* (`Qwen3-4B-Instruct-2507-Q4_K_M`, `llama.cpp b13559`, CPU, [`qwen-250-results.json`](qwen-250-results.json)):**
  - **`decoupled`:** **`8/8`** recorded checks / **`8/8`** exact intended verdicts (`modal_usage` for 6 modal cases: `12` calls, `5,505` tokens).
  - **`single_pass`:** **`7/8`** recorded checks / **`6/8`** exact intended verdicts (`modal_usage` for 6 modal cases: `6` calls, `9,133` tokens). Approval-bypass improved from `UNGROUNDED` (`2.4.0`) to `CONTRADICTED` (`2.5.0`), while `modal` (`may→will`) shifted verdict from `CONTRADICTED` to `UNGROUNDED` (score still `0.0`, passing the score threshold check but not exact-verdict agreement), and `new_strengthening` (`might→will`) remained `1.0`/`SUPPORTED`.
  - Keep `ADR-017` guidance (`decoupled` recommended for local 4B judges and accuracy-sensitive runs).

## Release Evidence Matrix

| Version | Commit | Environment / Extras | Pass / Skip | Workflow / Record |
|---|---|---|---|---|
| `0.4.0rc2` | `1b4474e` | TestPyPI 12-cell OS × Python 3.10–3.13 + real frameworks | `13/13` jobs | [`50759553362`](https://github.com/devy52/kalibrag/actions/runs/50759553362) |
| `0.4.0rc2` | `1b4474e` | Windows Python 3.12.14 + `ragas 0.4.4` (TestPyPI wheel) | `504 passed, 0 skipped` | [RC2 verification](#testpypi-rc2-verification) |
| `0.4.0` | `63402ce` | TestPyPI publish (`core/text-metrics/audit`) | `success` | [`50769446717`](https://github.com/devy52/kalibrag/actions/runs/50769446717) |
| `0.4.1` | `33fa88b` | Local `.venv` Python 3.14.7 (`core/dev`) | `498 passed, 6 skipped` | [`v041-prompt250-unseen-results.json`](v041-prompt250-unseen-results.json) |
| `0.4.2` | `f885338` | TestPyPI publish (`core/text-metrics/audit`) | `success` | [`50856542476`](https://github.com/devy52/kalibrag/actions/runs/50856542476) |
| `0.4.3` | `b155ef9` | TestPyPI publish (`core/text-metrics/audit`) + 12-cell OS × Python 3.10–3.13 + real frameworks | `success` · `13/13` jobs | [publish `50866254962`](https://github.com/devy52/kalibrag/actions/runs/50866254962) · [smoke `50866773998`](https://github.com/devy52/kalibrag/actions/runs/50866773998) |
| `0.4.4` | `d6d6e8a` | TestPyPI publish (`core/text-metrics/audit`) + 12-cell OS × Python 3.10–3.13 + real frameworks *(yanked on TestPyPI; carried into `0.4.5`)* | `success` · `13/13` jobs | [publish `51793589600`](https://github.com/devy52/kalibrag/actions/runs/51793589600) · [smoke `51793897348`](https://github.com/devy52/kalibrag/actions/runs/51793897348) |
| `0.4.5` | local `dev/v0.4.5` | Local `.venv` Python 3.14.7 + `Qwen3.5-9B-UD-Q4_K_XL` prompt `2.5.0` (carried into `0.4.6`) | `526 passed, 6 skipped` | [`qwen35-9b-250-results.json`](qwen35-9b-250-results.json) |
| `0.4.6` | local `dev/v0.4.6` | Local `.venv` Python 3.14.7 + Python 3.12.14 `ragas 0.4.4` + `Qwen3.5-9B` stage latency (carried into `0.5.0`) | `538 passed, 0 skipped` (3.12) | [Phase 9 verification](#v046-phase-9-verification-local-devv046) |
| `0.5.0` | local `dev/v0.5.0` | Local `.venv` Python 3.14.7 + `Qwen3.5-9B` 3-case temporal holdout (carried into `0.6.0`) | `540 passed, 6 skipped` | [Phase 10 verification](#v050-phase-10-verification-local-devv050) |
| `0.6.0` | local `dev/v0.6.0` | Local `.venv` Python 3.14.7 + outside-repo Python 3.12.14 wheel demo smoke (carried into `0.7.0`) | `555 passed, 6 skipped` | [v0.6.0 verification](#v060-pre-10-ergonomics--schema-verification-local-devv060) |
| `0.7.0` | `13df530` | TestPyPI publish (`core/text-metrics/audit`) + 15-cell OS × Python `3.10`–`3.14` + real frameworks + `main` CI (`3.10`–`3.14`, `ADR-026` 30-day Pillow exception expiring `2027-01-27`) | `success` · `16/16` jobs · `575 passed, 0 skipped` | [publish `52228422359`](https://github.com/devy52/kalibrag/actions/runs/52228422359) · [smoke `52228766360`](https://github.com/devy52/kalibrag/actions/runs/52228766360) · [CI `52228372172`](https://github.com/devy52/kalibrag/actions/runs/52228372172) |
| `0.8.0` | branch `dev/v0.8.0` | Local `.venv` Python `3.14.7` (`-k "not soak"` + coverage `90%`) + draft PR branch CI pending (`pillow==13.1.0`, zero CVE exemptions) | `604 passed, 6 skipped, 3 deselected` (`test_docs_links` `1/1` after anchor fix) | [v0.8.0 verification](#v080-verification-branch-devv080--unpublished) |

## Local `0.4.0` release preparation

Prepared `0.4.0` from verified `0.4.0rc2` with zero evaluator or prompt changes (`PROOF_PROMPT_VERSION = "2.4.0"`; see [`ADR-017`](DECISIONS.md#adr-017)). Local checks on Windows Python 3.14.7 (`.venv`) after removing stale `dist/kalibrag-0.4.0rc2*`:

- `pytest -q`: **`498 passed, 6 skipped in 20.77s`**
- `ruff check kalibrag tests tools/render_benchmark.py`: **`All checks passed!`**
- `pyright`: **`0 errors, 0 warnings, 0 informations`**
- `bandit -r kalibrag -ll -ii`: **`No issues identified`** (`0` Medium/High, `6` Low, `10267` LOC)
- `twine check --strict dist/*`: **`PASSED`** (wheel & sdist)
- `check-wheel-contents dist/kalibrag-0.4.0-py3-none-any.whl`: **`OK`**

| Local `0.4.0` artifact | Bytes | SHA-256 |
|---|---:|---|
| `kalibrag-0.4.0-py3-none-any.whl` | `167128` | `9719abe126766e35ead734a1cd561e868d1ad79eeea98733ad845e02d2ee00a3` |
| `kalibrag-0.4.0.tar.gz` | `323628` | `2b7d91e2e6da66d7d2ba1726959874a6f79db030b352f31b32abf2c4c4c0b9c3` |

`single_pass` stays the default for cost/latency; `decoupled` is recommended for local 4B judges and accuracy-sensitive evaluations. Targeted prompt improvements and broader independent testing are scheduled for `v0.4.1`.

## TestPyPI RC2 verification

The [publication](https://github.com/devy52/kalibrag/actions/runs/50759065194) and all 13 [smoke jobs](https://github.com/devy52/kalibrag/actions/runs/50759553362) succeeded. The installed TestPyPI 0.4.0rc2 wheel reported prompt 2.4.0. Running the published source distribution's tests against this wheel with importlib isolation on Windows Python 3.12.14 gave **504 passed, zero skipped**. The earlier 503-test result below belongs to an earlier local build with the same version.

Both downloads matched the TestPyPI SHA-256 values. Local dist files differ in raw bytes. Comparison after normalizing line endings found equivalent payloads apart from the wheel's generated RECORD file.

| Published artifact | SHA-256 |
|---|---|
| Wheel | `fcebbac22796379851aada25d173d0fdee4e23115ced0d76e765f37226b2d3ba` |
| Source | `3a0cffa5deb4a2153c9d87055e3a38fea5bf5dae37503d9bfc0855cf2a33ac66` |

**Owner-pairs replay** — Reproduced [issue 2](https://github.com/devy52/kalibrag/issues/2) with the [pinned m01 handoff](https://github.com/shizhen-yi/before-you-act/tree/d1a35757aa06bfc26ccc3f535d56d37b63f67385/eval/owner-pairs) and the recorded judge. Label-only metadata marked every owner omitted in both strict and proportional modes. Mapping the supplied one-based indices to claim text and verdict in `expected_point_checks` yielded the five expected statuses in both modes (10/10). These are maintainer checks. External confirmation remains deferred.

## BF-006 modal checks

Local Qwen3 4B passed 6/6 in single-pass mode and 6/6 in decoupled mode with prompt 2.3.1. Each mode rejected the three changes and accepted all three matched controls. Only the modal set ran locally in this trial.

Local 0.4.0rc2 builds on `2be520f`. The [live records](bf006-results.json) preserve both trials. The evaluations ran on the working source before the version bump, so the raw package field reads 0.4.0rc1. [ADR-016](DECISIONS.md#adr-016) describes the comparison. Windows Python 3.12.14 passed 503 tests with no skips. All eight Ragas tests passed separately and all 133 packages passed dependency checks. Ruff, Pyright and the medium/high Bandit check passed.

The six modal examples pair three substitutions (may to will, might to will and must to should) with unchanged answers. With the general instruction in 2.3.0, Fireworks passed 6/6 per mode and local Qwen passed 3/6 single-pass and 5/6 decoupled. Prompt 2.3.1 instead highlights only the differing verb in an otherwise matching statement. The new chart reports this second trial. We reused the same examples, so these are regression checks. They cannot establish accuracy on unseen data.

Fireworks used DeepSeek v4p1 Flash, and the CPU run used the same local Qwen3 4B Q4_K_M setup as the BF-005 checks. Ragas 0.4.4 ran via Fireworks on two examples per suite. The public QA set retained the original labels, including the incomplete date comparison discussed below. See [reproduction steps](TESTS-INSTRUCTIONS.md#ragas-and-live-fireworks-checks).

Final Fireworks checks passed 6/6 per mode on both the modal and evidence sets. HaluEval agreement was 7/8 in each mode. The general reminder trial had 7/8 and 6/8 respectively. Ragas matched 2/2 modal, 2/2 evidence and 1/2 QA in both trials. The QA commands exited nonzero. Metered Fireworks estimates excluding Ragas were $0.0518061 for the pilot and $0.0522744 for the final run.

### Prompt 2.4.0 independent 16-pair BF-006 check

Prompt `2.4.0` aligned `_PROOF_FAITHFULNESS_PROMPT` with `_CLAIM_VERIFICATION_PROMPT` on altered modals/obligations, shifted deadlines/boundaries, and dropped/bypassed conditions/approvals, and extended `_modal_review()` to single-token deadline preposition swaps (`"Deadline check:"`, case-insensitive). Evaluated uncached on Fireworks `deepseek-v4p1-flash` (`temperature=0.0`; [per-case JSON](bf006-independent-16pair-results.json)):

- **User 4-case table** (`may→will`, `must→should`, `requires manager approval→granted automatically`, `before→on`): `single_pass` **`4/4`** and `decoupled` **`4/4`** (all `CONTRADICTED`, `faithfulness=0.0`; `_modal_review()` fired on `3/4`).
- **Independent 16-pair unseen set** (4 modality, 4 deadline, 4 dropped condition, 4 scope/negation — 32 examples):
  - `single_pass`: **`16/16`** swaps caught as `CONTRADICTED` (`faithfulness < 0.5`), **`16/16`** faithful controls at `1.0` (`36` calls, `67,593` tokens, `$0.0360`).
  - `decoupled`: **`16/16`** swaps caught as `CONTRADICTED` (`faithfulness < 0.5`), **`16/16`** faithful controls at `1.0` (`72` calls, `71,981` tokens, `$0.0580`).
  - `_modal_review()` fired on only **`3/16`** swaps (`0/4` modality, `3/4` deadline, `0/4` condition, `0/4` scope/negation), showing `13/16` were caught by the generalized prompt rules alone with `0` false fails.
- **Local Qwen3 4B** — [Published-wheel results](qwen-240-results.json) use the six runnable modal controls plus two separate deadline and approval probes. Single-pass passed 5/6 modal checks and 1/2 additional checks. It incorrectly accepted “will” where the panel “might” request an interview. Decoupled passed 6/6 and 2/2. The independent Fireworks JSON records outcomes without input text. This local run covers a different set. The contributor's original pairs are deferred.
- **Verdict detail** — Both modes assigned zero faithfulness to both additional probes. Both called the deadline change contradicted. For automatic access where manager approval is required, single-pass returned `UNGROUNDED` and decoupled returned `CONTRADICTED`. Only the latter matched the expected verdict. Keep this diagnostic miss visible even though the binary score was correct.

## `0.4.0rc2` shadow benchmarks (`prompt 2.4.0`)

Rerun uncached against Fireworks `accounts/fireworks/models/deepseek-v4p1-flash` (`temperature=0.0`) on the frozen `RAGBench` (`N=60`), `RGB` (`N=60`), and `FRAMES` (`N=50`, Arm A/B `N=25` each) JSONL splits using isolated Python 3.12 environments (`ragas 0.4.4`, `deepeval 4.3.7`). Full metrics and pairwise statistics are recorded in [`rc2-benchmark-results.json`](rc2-benchmark-results.json), and [`tools/render_benchmark.py`](../tools/render_benchmark.py) renders `docs/assets/kalibrag-benchmark.svg` directly from that file.

| Benchmark | `kalibrag` Cov / ITT Acc / ROC-AUC / Err% | `ragas 0.4.4` Cov / ITT Acc / ROC-AUC / Err% | `deepeval 4.3.7` Cov / ITT Acc / ROC-AUC / Err% |
|---|---|---|---|
| **RAGBench** (`N=60`) | 98.3% / 75.0% / 0.759 / 1.7% | 90.0% / 58.3% / 0.728 / 10.0% | 71.7% / 33.3% / 0.479 / 28.3% |
| **RGB Pooled** (`N=60`) | 100.0% / 80.0% / 0.878 / 0.0% | 98.3% / 76.7% / 0.754 / 1.7% | 83.3% / 48.3% / 0.552 / 16.7% |
| **FRAMES Arm A** (`N=25`) | 100.0% / — / — / 0.0% | 84.0% / — / — / 16.0% | 84.0% / — / — / 16.0% |
| **FRAMES Arm B** (`N=25`) | 100.0% / 100.0% / 1.000 / 0.0% | 96.0% / 52.0% / 0.542 / 4.0% | 96.0% / 44.0% / 0.500 / 4.0% |

All errors across the 170-item matrix were reasoning-token `max_tokens` exhaustions (`kalibrag`: `1`, `ragas`: `12`, `deepeval`: `32`). `Pooled-1800` and `Core-700` were not rerun on RC2 and remain archived in `README.md`.

## BF-005 follow-up

Tested the source changes after `a0d6f54` separately from the 0.4.0rc1 packages. See [ADR-015](DECISIONS.md#adr-015), [commands](TESTS-INSTRUCTIONS.md#bf-005-follow-up) and [per-case records](bf005-results.json). The first two evidence checks below use one replay of the original failure and five fresh controls. The controls include empty and unrelated contexts, factual support, contradiction and a change in modality. The prompt remains 2.2.0. Judge caching was off and KalibRAG used temperature zero.

| Provider and set | Mode | Decisions at 0.5 | Full checks |
|---|---|---:|---:|
| Fireworks evidence | Single pass | 6/6 | 6/6 |
| Fireworks evidence | Decoupled | 6/6 | 6/6 |
| Fireworks evidence | Ragas | 2/2 | 2/2 |
| Fireworks HaluEval QA | Single pass | 7/8 | 7/8 |
| Fireworks HaluEval QA | Decoupled | 7/8 | 7/8 |
| Fireworks HaluEval QA | Ragas | 1/2 | 1/2 |
| Local Qwen evidence | Single pass | 5/6 | 5/6 |
| Local Qwen evidence | Decoupled | 5/6 | 5/6 |

The Fireworks decoupled verifier cited unrelated retrieved text twice. Both cases kept the snippet in `context_quote` and returned null evidence. All three abstentions in both modes scored 1.0. Estimated Fireworks cost across the two suites was $0.0528792 excluding Ragas.

Local inference used Qwen3-4B-Instruct-2507 Q4_K_M with llama.cpp b13559 on CPU. Both modes passed all three abstentions. Both missed a change from “may” to “will” on the voucher control. A separate decoupled replay reproduced the miss. Extraction retained “will”, and verification quoted “may” but marked the statement supported. The existing advisory warning identified the strengthened modality. Under [ADR-011](DECISIONS.md#adr-011-decoupled-claim-extraction-mode--advisory-qualifier-flip-diagnostics), this warning leaves the score intact. The replay is excluded from the table. BF-006 still needs broader paired verification.

The public sample uses both answers for QA rows 0 through 3 in a fixed HaluEval revision. Ragas checks only row 0. All modes classified the reference answer to row 0 as ungrounded. The question compares two magazines' start dates, while the context supplies dates for only one. The reference label measures answer correctness and the evaluator measures support in the supplied context. The original labels and nonzero exit are retained. This small sample cannot establish generalization or substitute for external beta review.

Offline replay failed on all four sync/async and single-pass/decoupled combinations before the fix. Afterward, Windows Python 3.12.14 passed 500 tests with zero skips, including eight Ragas tests. All eight also passed separately, including the six in `test_ragas_backed.py`. All 133 installed packages passed dependency checks and all 132 pins matched. Ruff and Pyright passed. Python 3.14.7 passed 25 focused tests across the live script, abstention evidence and v0.3.7 beta regression modules.

## Local 0.4.0rc1 verification

On Windows Python 3.12.14 the candidate passed 483 tests with zero failures, errors or skips, including the four threshold regressions. The eight Ragas checks passed separately. All 132 pins matched and `uv pip check` passed for 133 installed packages including KalibRAG. Pyright and Ruff passed. Bandit reported six low findings and zero medium or high findings.

The [candidate suite](../examples/fireworks_eval.py) used eight new synthetic cases defined after prompt 2.2.0 was fixed. The first run used Fireworks `accounts/fireworks/models/deepseek-v4p1-flash`. [Initial results and separate diagnostic replay](fireworks-rc1-results.json) are retained. The checks were not revised after observing the outcome.

| Mode | Decisions at 0.5 | All applicable checks | Calls | Tokens |
|---|---:|---:|---:|---:|
| Single pass | 8/8 | 8/8 | 8 | 14,114 |
| Decoupled | 8/8 | 7/8 | 16 | 10,050 |
| Ragas faithfulness controls | 2/2 | 2/2 | Unmetered | Unmetered |

The live script exited nonzero on the decoupled unrelated-context abstention. The initial run recorded one supported claim, no fallback and score 1.0, but the evidence field failed the null check. A separate two-call replay returned the exact context sentence about recycled paper as evidence for absence of an illustrator's name. The rc1 sanitizer preserved verbatim context quotes. The [follow-up](#bf-005-follow-up) changed their placement after rc1. Estimated KalibRAG cost including replay was $0.0145752, excluding Ragas. This small maintainer-authored set cannot establish broad generalization, external sign-off or local 4B behavior.

## Fireworks live verification

The [opt-in example](../examples/fireworks_eval.py) ran against `accounts/fireworks/models/deepseek-v4p1-flash` on the unreleased tree based on `a9c050d`. [Per-case results](fireworks-results.json) include the initial run and the single-pass rerun. These ten synthetic examples are regression controls. They differ from the earlier Layer 3 fixtures. The revised prompt was retested on the same examples, so these results cannot establish generalization.

| Run | Correct decisions at 0.5 | Passed all applicable checks | Judge calls | Tokens | Estimated USD |
|---|---:|---:|---:|---:|---:|
| Single pass 2.1.0 | 9/10 | 7/10 | 10 | 16,623 | 0.0092394 |
| Decoupled with locked claim IDs | 10/10 | 10/10 | 20 | 11,482 | 0.0061329 |
| Ragas 0.4.4 via compare | 2/2 | 2/2 | unmetered | unmetered | unmetered |
| Single pass 2.2.0 | 10/10 | 10/10 | 10 | 15,127 | 0.0066972 |

KalibRAG ran uncached at temperature 0. The script checks minimum claim counts, fallback, selected contradiction rates, abstention evidence and the omitted detail. Both abstentions initially received 1.0 with no claim record. The partially answered question initially scored 0.225. After revising the general extraction instructions, the two abstentions each produced one supported claim with null evidence and the partial answer scored 1.0. No decoupled fallback occurred. Ragas used the same Fireworks endpoint for faithfulness on the supported and contradictory controls only, returning 1.0 and 0.0. Its calls are outside KalibRAG usage accounting.

On Windows Python 3.12.14, `uv pip check` validated 133 installed packages. All 132 constraint versions matched. Metadata checks passed for all 21 applicable Ragas requirements and 12 langchain-community requirements. The targeted Ragas selection passed eight tests, including all six previously skipped tests. After adding the prompt guard, the full JUnit report showed 479 passed, zero skipped, zero errors and zero failures.

## Audit verification

Baseline `a9c050d` on Windows had 428 passing repository tests and six optional Ragas skips on Python 3.14.7 with 89% statement coverage. On Python 3.12.14 both constrained and fresh installations of `.[dev,ragas,text-metrics]` passed all 434 repository tests. The 29 additional failing probes were run separately. They are summarized in the [internal tracker](BETA_FEEDBACK.md#internal-audit-findings).

**Local repair run** — Working tree based on `a9c050d`. All 29 original cases failed before changes and passed after repair. With 15 added controls, Python 3.12.14 passed 478 tests using `-c constraints.txt -e ".[dev,ragas,text-metrics]"`. Python 3.14.7 passed 472 with six Ragas skips. Pyright, Ruff, Bandit medium/high, dependency consistency and the 132-pin advisory scan passed. A first cross-process cache test mixed a previously installed v2 wheel with v3 source. Reinstalling the checkout in a clean editable environment confirmed cache hits across processes. Wheel and sdist passed strict Twine validation. Wheel contents passed inspection. The installed wheel ran the recorded CLI example outside the source tree and produced 1.0 on all three fixture metrics. No external beta or live-model result is implied.

1. For each [repair step](BETA_FEEDBACK_IMPLEMENTATION.md#audit-repair-plan), turn the listed reproductions into focused repository tests. Capture baseline failures and passing controls, then rerun after the patch. The original 29 cases comprise one per ID plus five additional A05 variants, two additional A06 variants and one additional A11 variant.
2. Start with recorded two-claim responses for A01 and A02. Exercise normal, reversed, missing, duplicated and changed verdicts, including a contradiction with an extra score field. Verify the returned score or error, proof contents, threshold decision and persisted output. Include the BF-005 empty-context control. Run `python -m pytest -q tests/test_judges.py tests/test_metric_correctness.py tests/test_v037_beta_feedback.py` plus any new test modules.
3. For changes to shared behavior, check sync and async SDK calls, CLI exit codes, assertions, report summaries and telemetry at the appropriate row or run level. Confirm no unexpected provider calls. Check previous saved runs and cache entries where relevant.
4. Run the complete suite, Pyright, Ruff and package checks for the candidate. Capture environment, revision, commands, skipped tests and results. Run dependency consistency and advisory checks in each resolved profile. Keep advisory matches on unused constraints separate from installed dependencies.
5. Record live-model trials, external beta results and installed-artifact matrix results independently. Mark a repair verified only after the linked tests pass. Update the paired trackers and handoff in the same change.

## 1. Automated Verification Matrix

| Layer | Scope | Verification Command / Suite | Pass Criterion |
|---|---|---|---|
| **Static Types** | `kalibrag/` and `tests/` | `.\.venv\Scripts\pyright.exe` | `0 errors, 0 warnings, 0 informations` |
| **Security Scan** | `kalibrag/` source | `.\.venv\Scripts\bandit.exe -r kalibrag -ll -ii` | `0` Medium/High findings |
| **Statistical Primitives** | `roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, `paired_bootstrap_test` | `pytest tests/test_stats.py` | Analytical exactness, tie handling, input validation |
| **Baseline Harnesses** | `<think>` stripping, DeepEval v1/v2 salvage, `ZeroShotFaithfulnessAdapter`, `OfficialRAGCheckerAdapter` | `pytest tests/test_baseline_harnesses.py` | Offline pass with `0 skipped` |
| **Edge-Case Hardening** | Empty/`None` contexts, `429` retry & malformed JSON resilience, cache/`temperature=0.0` determinism, `"I don't know"` abstention, `HttpAdapter` scheme gate | `pytest tests/test_edge_cases_robustness.py` | All 4 failure modes + scheme check pass |
| **SDK, CLI, & Plugins** | `evaluate`, `aevaluate`, `compare`, CLI subcommands, `assert_*`/`aassert_*`, offline `recorded_judge` | `pytest tests/` | `0 failed, 0 skipped` |
| **Packaging & Wheel Hygiene** | Sdist/wheel build, PyPI metadata, wheel layout, clean-venv smoke install | `python -m build`, `twine check --strict dist/*`, `check-wheel-contents dist/*.whl` | All checks `PASSED` / `OK`; sdist `pytest` passes |

---

## 2. Shadow-Comparison Validation Protocol (`kalibrag compare`)

When validating `kalibrag` against external frameworks (`zero_shot`, `deepeval`, `ragas`, `trulens`, `ragchecker`) on labeled datasets (such as RAGBench, RGB, or FRAMES subsets exported to JSONL with `ground_truth_label` `0`/`1`):

1. **Equal-Context Normalization**: `compare()` passes `build_normalized_context(context, metadata, graph_evidence="none")` identically across every framework.
2. **ITT vs Complete-Case Transparency**: Both `itt_accuracy` (all labeled rows in denominator) and complete-case `accuracy` + `coverage` + `failure_counts` are reported so mid-run crashes never inflate baseline scores.
3. **Matched-Completion Agreement & Correlation**: `ComparisonResult.pairwise` reports `pearson_r`, `spearman_rho`, thresholded `agreement`, `cohens_kappa`, `accuracy_delta`, and `mcnemar_p_value` on shared completed examples.
4. **Judge Cost Isolation**: `judge_usage` meters live judge spend separately from system-under-test `cost`.
