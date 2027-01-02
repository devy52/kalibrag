# DECISIONS.md — Architecture Decision Records

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

## ADR-001: Single-Pass Claim-Proof Faithfulness & Structured JSON Salvage

- **Date**: 2026-10-17
- **Status**: `accepted`
- **Context**: Multi-sentence LLM responses containing 1–2 fabricated claims alongside 6+ supported claims score `> 0.50` under naive proportional averaging (`supported / total`), while reasoning models can truncate JSON outputs under tight token limits.
- **Options Considered**:
  1. Proportional averaging only (`supported / total`), pushing threshold tuning onto callers.
  2. Single-pass atomic claim-proof decomposition (`SUPPORTED`, `UNGROUNDED`, `CONTRADICTED`) with `strict` boundary alignment (`0.45x` ungrounded / `0.25x` contradicted) alongside `proportional` and `penalized` modes, plus structured `"claims": [...]` JSON salvage without prose guessing.
- **Trade-off Matrix**:

| Criterion | Option 1 (Proportional Only) | Option 2 (Claim-Proof + Decision Modes + JSON Salvage) |
|---|---|---|
| Standard `>= 0.5` CI Compatibility | Low (partial hallucinations pass) | High (any ungrounded/contradicted claim scores `< 0.5`) |
| Auditability | Score only | Per-claim verdicts, quotes, and character spans |
| Failure Resilience | Fails on mid-JSON truncation | Salvages complete claim objects; fails closed otherwise |

- **Decision & Rationale**: Adopt **Option 2** across `RagEvaluator` and `LiteLLMJudge`, keeping `strict` explicitly documented as a binary decision rule while standalone probability calibration lives in `kalibrag.core.calibration`.
- **Consequences**: Callers get both binary CI gating at `0.5` and raw `claim_support_ratio` / `hallucination_rate` diagnostics; future scoring changes must preserve fail-closed parsing.
- **Supersedes / Superseded-by**: None.

---

## ADR-002: Lazy Optional Evaluator Registration & Offline Text-Similarity Defaults

- **Date**: 2026-10-17
- **Status**: `accepted`
- **Context**: Eagerly importing `ragas` and downloading NLP models slowed CLI startup by ~4s and broke offline environments.
- **Options Considered**:
  1. Eager imports at package load time.
  2. Lazy `"module:Attr"` registration in `Registry` when optional dependencies exist (`ragas`, `openai`), and strictly offline defaults (`exact_match`, `f1`) in `TextSimilarityEvaluator`.
- **Trade-off Matrix**:

| Criterion | Option 1 (Eager) | Option 2 (Lazy + Offline Defaults) |
|---|---|---|
| CLI Startup Latency | ~4.0s | <0.15s |
| Minimal Install Footprint | Breaks without extras | Runs cleanly offline |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: `kalibrag` CLI and core SDK run offline with minimal dependencies while supporting `kalibrag[ragas]` and `kalibrag[text-metrics]` seamlessly when installed.
- **Supersedes / Superseded-by**: None.

---

## ADR-003: Fail-Closed Default Error Gate & Isolated `judge_usage` Accounting

- **Date**: 2026-12-11
- **Status**: `accepted`
- **Context**: Silently dropping errored examples from aggregate scores can make failing CI runs appear green, and mixing judge LLM token spend with SUT `cost` misattributes evaluation overhead.
- **Options Considered**:
  1. Continue omitting errored rows by default unless `max_error_rate` is explicitly set.
  2. Default `max_error_rate` to `0.0` (explicit opt-in tolerance) on `kalibrag run`/`assert` and track provider token/USD spend in `judge_usage` separately from SUT `cost` (flagging unknown pricing as `unpriced_calls`).
- **Trade-off Matrix**:

| Criterion | Option 1 (Permissive Default) | Option 2 (Fail-Closed + Isolated Usage) |
|---|---|---|
| CI Gate Safety | Masks failing rows | Fails loudly on any unhandled example error |
| Cost Attribution | Conflated or hidden | SUT `cost` and `judge_usage` cleanly separated |

- **Decision & Rationale**: Adopt **Option 2** in `kalibrag 0.3.1`.
- **Consequences**: Documented breaking behavior change in `CHANGELOG.md`; users needing tolerant batches configure `max_error_rate` explicitly.
- **Supersedes / Superseded-by**: None.

---

## ADR-004: Pure `pip`-Installable Python Library Scope (Rejecting Server/UI Bloat)

- **Date**: 2026-12-13
- **Status**: `accepted`
- **Context**: Earlier planning proposed adding a FastAPI REST server, SQLAlchemy database, and React/Vite web dashboard (`API-SPEC.md` / `UI-SPEC.md`), which does not match `kalibrag`'s purpose as a `pip`-installable Python library, CLI, and `pytest` plugin.
- **Options Considered**:
  1. Build and ship a FastAPI server, SQL DB, and React dashboard inside this repository.
  2. Keep `kalibrag` focused strictly as a Python library, CLI, and `pytest` plugin (relying on built-in `HTMLReporter` / `MarkdownReporter` / `JSONReporter` and local `.kalibrag/` JSON storage) per Ponytail anti-overengineering principles.
- **Trade-off Matrix**:

| Criterion | Option 1 (Web App + DB Server) | Option 2 (Pure Python Library + CLI) |
|---|---|---|
| Dependency & Maintenance Footprint | Heavy (FastAPI, SQLAlchemy, Node/React) | Minimal (`pydantic`, `pyyaml`, `litellm`, `python-dotenv`) |
| Alignment with `pip install kalibrag` | Poor | 100% focused |
| CI & Local Usability | Requires server setup | Immediate CLI, SDK, & `pytest` integration |

- **Decision & Rationale**: Adopt **Option 2** and delete `API-SPEC.md` / `UI-SPEC.md`.
- **Consequences**: Zero web server or JS runtime complexity; all engineering effort stays focused on Python library correctness, ergonomics, and PyPI packaging.
- **Supersedes / Superseded-by**: Supersedes prior web-service/UI proposals.

---

## ADR-005: `v0.3.2` Safe `compare()` Provider Routing, SDK Parity, CLI Validation, & Async `pytest` Helpers

- **Date**: 2026-12-13
- **Status**: `accepted`
- **Context**: Library audit of `v0.3.1` identified four real package gaps: (1) `kalibrag.compare()` defaulted `judge_model` to `"nvidia/nemotron-3-super-120b-a12b"` and `api_base` to `"https://integrate.api.nvidia.com/v1"`, (2) `evaluate()`/`aevaluate()`/`EvaluationResult` lacked threshold-gate, `save_run`, and `save_report()` parity with the CLI, (3) CLI lacked `--version`, offline `validate`, and `runs show|delete`, and (4) `pytest_plugin` lacked `async` `aassert_*` helpers.
- **Options Considered**:
  1. Leave `v0.3.1` unchanged and document workarounds.
  2. Fix all four gaps cleanly in `v0.3.2` while preserving full backward compatibility on existing YAML configs, CLI commands, and SDK signatures.
- **Trade-off Matrix**:

| Criterion | Option 1 (Leave `v0.3.1` As-Is) | Option 2 (`v0.3.2` Library Refinement) |
|---|---|---|
| Provider Safety in `compare()` | Sends default calls to NIM URL | Safe `"gpt-4o-mini"` + native LiteLLM routing unless `api_base` is set |
| SDK / CLI Feature Parity | Incomplete | Full parity (`passed`, `save_report`, `save_run`, `validate`, `--version`) |
| Backward Compatibility | 100% | 100% (all new args/methods additive with safe defaults) |

- **Decision & Rationale**: Adopt **Option 2** across Features 2–5 for `kalibrag 0.3.2`.
- **Consequences**: Python SDK, CLI, and `pytest` plugin support sync and async workflows cleanly, ready for PyPI Trusted Publishing.
- **Supersedes / Superseded-by**: None.

---

## ADR-006: Statistical Comparison Metrics, Thinking-Safe Baseline Harnesses, Critical Edge-Case Hardening, & Pre-Publish Packaging/Security Gates

- **Date**: 2026-12-14
- **Status**: `accepted`
- **Context**: As an installable Python library and CLI tool, `kalibrag` needs trustworthy cross-framework comparison telemetry (avoiding complete-case selection bias when external baselines fail mid-run), hardening against real-world RAG failure modes (`None`/empty context, `429` rate limits, malformed JSON, out-of-scope `"I don't know"` abstentions, `file://` SSRF schemes), and automated pre-publish security and wheel hygiene gates in CI before PyPI / TestPyPI publication.
- **Options Considered**:
  1. Leave `kalibrag.compare()` limited to basic thresholded complete-case accuracy and rely solely on manual `pytest`/`pyright` checks before publishing.
  2. Promote dependency-free comparison statistics (`roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, `paired_bootstrap_test`, `classify_baseline_error`), add hardened thinking-safe baseline harnesses (`kalibrag/evaluators/baseline_harnesses.py`) with matched-completion `ComparisonResult.pairwise` and `kalibrag compare --dataset` CLI support, harden empty-context/abstention/`HttpAdapter` edge cases, and add `kalibrag[audit]` + CI/publish gates (`bandit`, `twine check --strict`, `check-wheel-contents`, `pip-audit`, TestPyPI `workflow_dispatch`).
- **Trade-off Matrix**:

| Criterion | Option 1 (Minimal Complete-Case & Manual Release) | Option 2 (Full Comparison Stats, Edge Hardening, & CI Audits) |
|---|---|---|
| Selection-Bias & Agreement Visibility | Poor (hides crashes & ties) | High (`coverage`, `itt_accuracy`, `roc_auc`, `ece`, `brier_score`, `pairwise` stats) |
| Core Runtime Dependency Footprint | Zero new deps | Zero new core deps (pure stdlib math; audit tools isolated in `[audit]`) |
| Pre-Publish Safety & Packaging Hygiene | Manual checks only | Automated `bandit`, `twine`, `check-wheel-contents`, `pip-audit`, & TestPyPI |

- **Decision & Rationale**: Adopt **Option 2** in `kalibrag 0.3.3`. Pure-Python comparison primitives keep minimal installs dependency-light while exposing industry-standard statistical comparison, calibration, and security checks.
- **Consequences**: Callers gain built-in `zero_shot` shadow comparison, hardened v2 DeepEval handling, edge-case coverage, and automated PyPI/TestPyPI verification gates in GitHub Actions.
- **Supersedes / Superseded-by**: None.

---

## ADR-007: `v0.3.4` Input/Metric Validation, Path-Safe `RunStore`, Fail-Closed Empty Outputs, & Judge Determinism

- **Date**: 2026-12-14
- **Status**: `accepted`
- **Context**: Pre-public-review audit uncovered external-tester edge cases: (1) unsanitized `run_id` allowed relative path traversal in `RunStore`, (2) invalid `faithfulness_mode`/`ensemble_aggregation`/rate limits and typoed `metrics` names passed `kalibrag validate` and failed late or silently, (3) empty `output` could yield `claims=[] -> 1.0`, mixed refusal+claim outputs triggered abstention `1.0`, `"metadata": null` crashed dataset coercion, arbitrary `"label"` strings coerced to `0`, and `HttpAdapter`/`PythonCallableAdapter` `or`-chaining dropped explicit empty strings/lists, and (4) `LiteLLMJudge` defaulted to provider temperature rather than `0.0`, while `compare()` printed warnings to stdout and accepted unknown framework names.
- **Options Considered**:
  1. Document workarounds in `README.md` without altering validation or runtime defaults.
  2. Enforce explicit schema/path/metric/framework validation up front, fail-closed empty-output handling, `is not None` adapter key lookups, and `temperature=0.0` with automatic parameter-stripping fallback in `LiteLLMJudge`.
- **Trade-off Matrix**:

| Criterion | Option 1 (Docs Only) | Option 2 (`v0.3.4` Hardening) |
|---|---|---|
| External Tester Reliability | Fragile on malformed inputs/typos | Fails loud with actionable errors |
| Backward Compatibility | 100% | High (custom evaluators without `ALL_METRICS` remain unrestricted; `temperature` stripped if rejected) |
| Security & Stdout Cleanliness | Path traversal & stdout logs in `compare()` | Strict `run_id` allowlist & `logging` in `compare()` |

- **Decision & Rationale**: Adopt **Option 2** across `kalibrag/core/`, `kalibrag/adapters/`, `kalibrag/evaluators/`, `kalibrag/judges/`, `kalibrag/api.py`, and `kalibrag/cli.py`.
- **Addendum (2026-12-14 — Thinking-Model `max_tokens` Budget)**: Live Fireworks `deepseek-v4p1-flash` audit runs hit `thinking_truncation` (`finish_reason == "length"`, `content == None`) when `LiteLLMJudge` defaulted to `max_tokens=4096` in `compare()` (`10/60` on RAGBench) and even at `8192` on long multi-document items (`5/60` on RAGBench, `1/25` on FRAMES). Raised `LiteLLMJudge.DEFAULT_MAX_TOKENS` from `4096` to `8192`, added one-shot automatic escalation to `THINKING_ESCALATION_MAX_TOKENS = 16384` inside `_attempt_completion`/`_aattempt_completion` when `finish_reason == "length"` yields empty content (only when the caller did not set explicit `max_tokens`), added legacy fallback step-down to `COMPAT_FALLBACK_MAX_TOKENS = 4096` on max-token ceiling errors, kept `_extract_content()` strictly fail-closed (never reading `reasoning_content`) and `cache_fingerprint` unchanged, and added `max_tokens: Optional[int] = None` to `kalibrag.compare()`.
- **Consequences**: `kalibrag validate` catches metric typos and invalid config fields offline; empty answers never score `1.0` faithfulness; `RunStore` blocks traversal; `LiteLLMJudge` defaults deterministically to `temperature=0.0` and `max_tokens=8192` (auto-escalating to `16384` on `length`-truncated reasoning responses and stepping down to `4096` on legacy ceilings) without mutating `cache_fingerprint`.
- **Supersedes / Superseded-by**: None.

---

## ADR-008: `v0.3.5` Pre-Beta Hardening — Shared Context Normalization, Fail-Safe Telemetry, Opt-In `RunStore`, & Manual-Only PyPI Publishing

- **Date**: 2026-12-14
- **Status**: `accepted`
- **Context**: Pre-beta developer-preview review of `v0.3.4` identified four product/release-safety issues: (1) `HttpAdapter` and `PythonCallableAdapter` stringified structured document objects (`{"page_content": ..., "metadata": ...}`, LlamaIndex `NodeWithScore`, Haystack `Document`) instead of extracting passage text and preserving source metadata separately; (2) `format_openinference_span()` defaulted `eval.passed` to `True` whenever `faithfulness` was absent (marking zero-score `generic`/`retrieval`/`graph` rows and errored rows as `eval.passed=True`, `status_code="OK"`); (3) `EvalConfig.save_run` defaulted to `True` on CLI/YAML runs (diverging from `kalibrag.evaluate()` and silently writing per-example JSON to `.kalibrag/runs/` on internal datasets); and (4) `.github/workflows/publish.yml` triggered production PyPI publishing automatically on `release: [published]`.
- **Options Considered**:
  1. Patch `HttpAdapter` and `telemetry.py` inline while keeping `save_run=True` and `release: [published]` triggers.
  2. Extract a shared `normalize_context()` helper across `HttpAdapter`, `PythonCallableAdapter`, `EvalExample`, and `telemetry.py`; omit indeterminate `eval.passed` and mark errored spans `ERROR`; make `EvalConfig.save_run` opt-in (`False`) with CLI `--save-run`; and lock `publish.yml` to manual `workflow_dispatch`.
- **Trade-off Matrix**:

| Criterion | Option 1 (Minimal Patch) | Option 2 (`v0.3.5` Hardening) |
|---|---|---|
| Framework Integration (LangChain/LlamaIndex/Haystack) | Fixes HTTP dicts only; callable/objects still break | Uniform dict + duck-typed object extraction across HTTP, callable, dataset, and telemetry |
| Observability Accuracy | Zero-score non-RAG spans still risk confusion if not scoped | Indeterminate `eval.passed` omitted; errored rows emit `status_code="ERROR"` and `eval.passed=False` |
| Enterprise Data Privacy & Release Safety | CLI writes `.kalibrag/runs/` silently; GitHub Release auto-publishes to PyPI | Opt-in `save_run=False` across CLI + SDK; manual-only `workflow_dispatch` publishing |

- **Decision & Rationale**: Adopt **Option 2** in `kalibrag 0.3.5` ahead of public TestPyPI developer preview.
- **Consequences**: External RAG frameworks integrate cleanly without metadata leakage into judged text; OpenInference dashboards never receive fabricated `eval.passed=True` flags; CLI users opt in explicitly to `.kalibrag/runs/` persistence via `--save-run`, `--run-id`, or `save_run: true`; production PyPI cannot be triggered accidentally by a GitHub Release event.
- **Supersedes / Superseded-by**: Supersedes the `v0.3.2` CLI default `save_run=True` behavior noted in `ADR-004`.

---

## ADR-009: Threshold-Driven OpenInference Telemetry & Multi-OS TestPyPI Smoke Matrix

- **Date**: 2026-12-14
- **Status**: `accepted`
- **Context**: Post-`v0.3.5` telemetry and release-readiness review identified two remaining gaps: (1) `format_openinference_span()` inferred `eval.passed` from a fixed `faithfulness >= 0.5` cutoff even when `Runner` had user-configured `ThresholdConfig` bounds (or no thresholds at all), creating discrepancies between `EvaluationResult.passed`, configured thresholds, and exported OpenInference spans; and (2) `ci.yml` only verified source-checkout builds on Ubuntu, leaving real TestPyPI installs across Windows 11, Ubuntu, macOS × Python 3.10–3.13, outside-repo CLI invocation, and real installed LangChain/LlamaIndex/Haystack packages unverified.
- **Options Considered**:
  1. Keep fixed `0.5` faithfulness inference in `telemetry.py` and rely solely on Ubuntu source-checkout CI.
  2. Propagate `EvalConfig.thresholds` and `EvalResult.failed_thresholds()` from `Runner` / `export_openinference_jsonl()` into `format_openinference_span()` (`eval.passed`, `eval.run_passed`, `eval.threshold_failures`, omitting `eval.passed` on unthresholded runs), add dedicated integration/metric-correctness/operational-resilience test suites, and add `.github/workflows/testpypi-smoke.yml` to verify real TestPyPI installs outside the repo across Windows, Ubuntu, and macOS × Python 3.10–3.13 plus real framework packages.
- **Trade-off Matrix**:

| Criterion | Option 1 (Status Quo) | Option 2 (Threshold-Driven + Cross-OS Smoke Matrix) |
|---|---|---|
| Telemetry Fidelity | Diverges from custom thresholds (`min=0.9` or `min=0.3`) | Exact alignment between `EvaluationResult.passed`, row thresholds, and OpenInference attributes |
| Cross-OS & Real-Framework Confidence | Unverified outside Ubuntu source checkout | 12-cell OS × Python TestPyPI outside-repo matrix + real LangChain/LlamaIndex/Haystack verification |
| Local Regression Depth | Mocked unit checks only | Live `ThreadingHTTPServer`, async cancellation, anti-inflation, concurrent cache, and memory bounds |

- **Decision & Rationale**: Adopt **Option 2**.
- **Consequences**: OpenInference spans separate per-example hard bounds (`worst_case_min`, `worst_case_max` -> `eval.passed`, `eval.threshold_failures`) from aggregate gates (`min`, `max`, `tail_min`, `tail_max`, `max_failure_rate` -> `eval.run_passed`, `eval.run_threshold_failures`), report `failure_below` solely as advisory `eval.row_diagnostics`, and omit `eval.passed` when no per-example bound is configured (preserving the standalone `0.5` fallback only when `format_openinference_span(row)` is called directly without run/threshold context). Real TestPyPI installs can be validated across all target OSes, Python versions, and frameworks on demand.
- **Supersedes / Superseded-by**: Extends `ADR-008` telemetry semantics.

---

## ADR-010: `v0.3.6` RepoSage Field-Audit Ergonomics, Context/HTTP Compatibility, & Multi-Track Metric Scoping

- **Date**: 2026-12-14
- **Status**: `accepted`
- **Context**: Field evaluation of `kalibrag==0.3.5` against RepoSage (`d:/PROJS/RepoSage`, `2,311` FastAPI chunks across `70` test cases + `acl`/`injection` suites) uncovered seven practical integration frictions: (1) `normalize_context()` missed `"excerpt"`/`"snippet"` and custom text keys on FastAPI citation dicts; (2) `HttpAdapter` accepted only a single `output_key` string (failing on union endpoints returning `text` vs `reason` vs `question`) and honored corporate system proxies for `127.0.0.1` without an opt-out; (3) `RetrievalEvaluator._extract_chunk_ids()` short-circuited on `[chunk: <uuid>]` even when `relevant_chunks` used doc slugs; (4) `GraphEvaluator.REFUSAL_MARKERS` missed common production refusal phrasings; (5) `detect_regressions()` ranked raw millisecond `latency_ms` deltas ahead of `[0, 1]` quality drops, pushing quality regressions past `REGRESSION_DISPLAY_LIMIT`; (6) multi-track custom evaluators produced long dotted-path metric prefixes without a `TRACK_NAME` alias or per-track `metrics` dict scoping; and (7) `LiteLLMJudge` printed verbose help banners on fail-closed provider errors.
- **Options Considered**:
  1. Require downstream projects to write custom Python adapters/wrappers for union schemas, proxy bypass, slug extraction, and per-track filtering.
  2. Fix each ergonomics/correctness gap directly in `kalibrag` `0.3.6` while preserving backwards compatibility (`HttpAdapter.output_key`, `RESERVED_EVALUATOR_KWARGS = {"judge", "metrics"}` in `evaluator_config`, and `paired_bootstrap_test` sign convention).
- **Trade-off Matrix**:

| Criterion | Option 1 (Downstream Workarounds) | Option 2 (`kalibrag 0.3.6` Fixes) |
|---|---|---|
| Adapter Zero-Friction | Every REST service needs custom glue code | Union `output_key` sequence, `context_text_key`, `excerpt`/`snippet`, and `trust_env=False` built in |
| Multi-Track Scoping | Flat `metrics` list disables validation if any custom evaluator omits `ALL_METRICS` | `metrics: dict[str, list[str]]` validates each track independently and `TRACK_NAME` keeps prefixes concise |
| Backwards Compatibility | No risk | Preserved (`output_key` str, `evaluator_config` reserved-key guard, `paired_bootstrap_test` `a - b` sign) |

- **Decision & Rationale**: Adopt **Option 2** for `kalibrag 0.3.6`.
- **Consequences**: Union-typed HTTP endpoints, local proxy-isolated endpoints, mixed `[chunk: <uuid>]` + slug retrieval contexts, production refusal outputs, regression sorting, and multi-track custom evaluators work out of the box without breaking existing `0.3.5` contracts.
- **Supersedes / Superseded-by**: Extends `ADR-008` and `ADR-009`.

---

## ADR-011: Decoupled Claim Extraction Mode & Advisory Qualifier-Flip Diagnostics

- **Date**: 2026-12-20
- **Status**: `accepted`
- **Context**: `v0.3.6` external beta reports (`BF-002`–`BF-006`) documented two structural limits of single-pass claim extraction: (1) exposing `Context` while extracting claims lets smaller judges invent unstated context facts (`G4`, `BF-003`) or rewrite dropped conditions/modalities back to context wording (`BF-004`, `BF-006`, where 10/16 qualifier swaps scored `1.0` on local `Qwen 4B` at `temperature=0`); and (2) changing verdicts deterministically on regex heuristics risks false fails on faithful paraphrases. Meanwhile, unconditionally switching to 2-stage extraction would double judge calls, cost, and latency for every existing user and invalidate single-pass cache entries.
- **Options Considered**:
  1. Prompt-tune the single-pass faithfulness prompt only.
  2. Replace single-pass extraction unconditionally with 2-stage decoupled extraction (`extract` answer-only → `verify` against context).
  3. Add configurable `extraction_mode: "single_pass" | "decoupled"` (defaulting to `"single_pass"` in `v0.3.7` to preserve cost, latency, and cache compatibility) **plus** always-on, zero-cost deterministic `qualifier_warnings` / answer-grounding diagnostics in `metadata["faithfulness_proof"]` (advisory only; does not mutate scores or verdicts).
- **Trade-off Matrix**:

| Criterion | Option 1 (Prompt Only) | Option 2 (Always Decoupled) | Option 3 (`extraction_mode` + Advisory Checks) |
|---|---|---|---|
| Stops Context Leakage in Extraction | No (context stays visible in prompt) | Yes | Yes when `extraction_mode="decoupled"` |
| LLM Call Cost & Latency | 1× (unchanged) | 2× for all runs | 1× default; 2× opt-in |
| False-Fail Risk on Faithful Answers | Low | Low | Low (heuristics are advisory, never score-mutating) |
| A/B Calibration & Cache Safety | Cannot isolate extraction stage | Breaks baseline cost/cache parity | Preserves `single_pass` baseline; stage-scoped cache keys |

- **Decision & Rationale**: Adopt **Option 3** for `kalibrag v0.3.7`. Defaulting to `"single_pass"` avoids breaking existing users' budgets and cache baselines while `"decoupled"` enables isolated Stage 1 (answer + question coreference only, zero context) → Stage 2 (verify locked claims against context) evaluation and live A/B calibration against `v0.3.6`. Advisory `qualifier_warnings` surface `may`/`will`, `must`/`should`, `before`/`on`, and dropped-condition risks without introducing uncalibrated verdict downgrades.
- **Consequences**: `RagEvaluator` and `EvalConfig` gain `extraction_mode` (default `"single_pass"`); `FileCache` keys differentiate extraction modes/stages; `metadata["faithfulness_proof"]` may carry advisory `qualifier_warnings` and `answer_grounding_warnings`. Revisit making `"decoupled"` the default only after live calibration confirms catch-rate gains justify 2× call cost.
- **Supersedes / Superseded-by**: Extends `ADR-001` and `ADR-007`.

---

## ADR-012

**Handling incomplete locked-claim verification**

- **Status** — Accepted for [A01 and A02](BETA_FEEDBACK.md#internal-audit-findings) in the unreleased working tree.
- **Context** — ADR-011 separates extraction from verification. A verifier can omit a claim, or the parser can discard a verdict containing an extra score field. The remaining subset can earn full credit. In decoupled mode the extracted list supplies a known denominator.
- **Options** — Scoring the surviving subset hides omissions. Treating missing verdicts as unsupported claims confuses a judge failure with a factual error. Reporting an incomplete evaluation keeps these outcomes distinct.
- **Decision** — Preserve valid verdicts despite extra fields. Give locked claims stable identifiers and require exactly one valid matching verdict per claim, regardless of ordering. Accept legacy responses only when the correspondence is unambiguous. Route unresolved mismatches through the existing record-or-raise policy and error gate. Keep single-pass recovery warnings. Incomplete locked verification produces an evaluation error. Apply the same checks to cached results and individual ensemble members.
- **Compatibility** — Preserve single-pass defaults and BF-005 abstention behavior. Cache schema v3 excludes earlier results. Cold caches incur new judge calls. Validation adds no judge calls. A cached incomplete result is rejected again on replay. Use `--no-cache` to request new verdicts.
- **Acceptance evidence** — [Audit tests](../tests/test_audit_repairs.py) exercise extra fields, reordered complete verdicts, missing, changed, extra, duplicate and invalid verdicts, cache replay, ensemble members and sync/async execution.

## ADR-013

**Separate incomplete answers from unfaithful claims in the single-pass judge**

- **Status** — Accepted in the unreleased tree, prompt 2.2.0.
- **Evidence** — [Live controls](VALIDATION_PLAN.md#fireworks-live-verification) showed a false penalty on an unanswered subquestion and missing records for pure abstentions.
- **Choice** — Ask the judge to grade actual assertions, preserve the rule for explicit evasive substitutions and return a single supported record with null evidence for pure abstentions. Leave missing-topic checks in the external expected-points report. Avoid synthetic verdicts or post-hoc score overrides.
- **Consequences** — The changed prompt naturally misses older prompt cache entries. Recheck prior baselines and use independent examples before drawing broader conclusions. Decoupled verification and scoring formulas are unchanged.

## ADR-014

**Local 0.4.0rc1 compatibility boundary**

- **Status** — Accepted for local testing. Final promotion is pending.
- **Context** — The 0.3.9 artifacts predate the post-tag abstention fix and the audit changes. Reusing that version would make old and repaired installations indistinguishable.
- **Decision** — Use 0.4.0rc1 for the candidate. Retain cache v3, explicit errors on incomplete locked verification, nonempty evaluation inputs, zero credit for labeled retrieval misses and stable IDs that exclude measurements. Keep RAGChecker out of the install profiles pending dependency compatibility. Validate threshold mappings before label formatting to match configuration errors.
- **Consequences** — Follow the [upgrade checklist](../README.md#upgrading-from-039-to-070) and rerun affected baselines. Package identity, test evidence and external sign-off remain separate checks. The prompt-development rerun supplies regression evidence only.

## ADR-015

**Separate incidental context from evidence for a missing answer**

- **Status** — Accepted after the local 0.4.0rc1 build.
- **Observation** — A decoupled judge correctly abstained on an illustrator question. It cited a sentence about recycled paper. Verbatim matching alone let the unrelated sentence appear as proof.
- **Decision** — At proof postprocessing, recognize standalone English statements of missing information separately from the scoring rules. Set `evidence_quote` to null and keep a retrieved snippet in `context_quote` for inspection. Preserve the existing `answer_span` handling for echoed answers. Retain conflicting evidence for a `CONTRADICTED` refusal and keep substantive claims intact.
- **Limits** — The wording checks are conservative heuristics. They cannot establish semantic relevance for arbitrary languages or mixed answers. No changes to scores, verdicts, prompt 2.2.0 or judge cache keys. Older saved reports retain their original fields.
- **Evidence** — [Offline replay and negative controls](../tests/test_abstention_evidence.py) and [live checks](VALIDATION_PLAN.md#bf-005-follow-up).

## ADR-016

**Show a single changed modal to the verifier**

- **Evidence** — A local 4B replay preserved the answer's verb through extraction, then accepted a promise supported only by a possibility. A general prompt reminder (2.3.0) still missed all three changes in single-pass mode and one in decoupled mode.
- **Decision** — Prompt 2.3.1 compares the supplied text against the answer or one locked claim. For otherwise matching words with a single recognized modal substitution, identify both verbs and ask the judge to check whether they govern the same action. Preserve context-free extraction, the judge's returned verdict and advisory warnings. No extra inference call is needed.
- **Scope** — The comparison handles lowercase may/might to will, may to must, and must/should in either direction. It ignores multiple locked claims and separate retrieved passages. It is deliberately narrow. Paraphrases, dropped conditions and deadlines require separate validation. Only changed prompts incur new cache misses.
- **Release** — Preserve rc1 and build the follow-up locally as 0.4.0rc2. See [live checks](VALIDATION_PLAN.md#bf-006-modal-checks).

<a id="adr-017"></a>
## ADR-017: Keep `single_pass` Prompt `2.4.0` Default for `v0.4.0`; Recommend `decoupled` for Local 4B & Accuracy-Sensitive Runs

- **Date:** 2026-12-21
- **Status:** `accepted`
- **Context:** On the verified TestPyPI `0.4.0rc2` wheel (prompt `2.4.0`), Fireworks `deepseek-v4p1-flash` passed `32/32` unseen pairs and `4/4` user-supplied probes in both `single_pass` and `decoupled` modes ([`bf006-independent-16pair-results.json`](bf006-independent-16pair-results.json)). On local `Qwen3-4B-Instruct-2507-Q4_K_M` ([`qwen-240-results.json`](qwen-240-results.json)), `decoupled` passed **`8/8`** (`6/6` modal, `2/2` deadline/approval with exact expected verdicts) while `single_pass` passed **`6/8`**: (1) it accepted `"will"` for `"might"` on `new_strengthening` (`1.0` / `SUPPORTED`), and (2) on the manager-approval bypass probe it scored `0.0` but emitted `UNGROUNDED` instead of `CONTRADICTED`.
- **Options considered:**
  1. **Keep `single_pass` prompt `2.4.0` unchanged as default**; recommend `decoupled` for local 4B judges and accuracy-sensitive runs; document both limitations; defer targeted prompt work and broader independent testing to `v0.4.1`.
  2. **Re-tune `single_pass` prompt `2.4.0` immediately** against the two failing Qwen3 4B examples before releasing `v0.4.0`.
  3. **Switch default `extraction_mode` to `decoupled`** globally in `v0.4.0`.

| Criterion | Option 1: Keep `2.4.0` default + recommend `decoupled` | Option 2: Tune `single_pass` now | Option 3: Default to `decoupled` |
|---|---|---|---|
| Cost & latency | **Best** (`single_pass` = 1 call/example) | Best (if no extra call) | Higher (2 calls/example; e.g. 72 vs 36 calls on 16-pair suite) |
| Local 4B accuracy | Good via documented `decoupled` opt-in (`8/8`) | Uncertain; risks fitting to 2 probes | Best out-of-the-box (`8/8`) |
| Overfitting risk | **Low** (no tuning on observed test cases) | **High** (iterating on the same 8 probes) | Low |
| Regression / release risk | **Low** (zero evaluator diff vs tested RC2) | High (invalidates RC2 benchmarks, Qwen & 16-pair runs) | Medium (breaks baseline cost/latency expectations) |

- **Decision:** Adopt **Option 1**. Release `v0.4.0` with prompt `2.4.0` and `extraction_mode="single_pass"` unchanged from verified `0.4.0rc2`. Document `extraction_mode="decoupled"` as the recommended mode for local 4B judges and accuracy-sensitive evaluations, disclose both known `single_pass` limitations explicitly in `README.md` and `CHANGELOG.md`, and schedule targeted prompt improvements plus broader independent testing for `v0.4.1`.
- **Consequences:**
  - `v0.4.0` inherits all verified `0.4.0rc2` evidence (`docs/rc2-benchmark-results.json`, `docs/bf006-independent-16pair-results.json`, `docs/qwen-240-results.json`, TestPyPI publish `50759065194`, 13/13 smoke matrix `50759553362`) with zero invalidating evaluator changes.
  - Users running small local judges (e.g. 4B) must opt into `evaluator_config: {extraction_mode: decoupled}` and pay ~2× judge calls for higher verdict fidelity.
  - Known `single_pass` 4B misses remain visible as tracked `v0.4.1` work rather than hidden behind overfit prompt patches.

<a id="adr-018"></a>
## ADR-018: Tighten `single_pass` Prompt `2.5.0` Verdict-Boundary Wording (General Rules Only)

- **Date:** 2026-12-21
- **Status:** `accepted`
- **Context:** On TestPyPI `0.4.0rc2` / `0.4.0` (prompt `2.4.0`), local `Qwen3-4B-Instruct-2507-Q4_K_M` passed `8/8` in `decoupled` mode but `6/8` in `single_pass` mode (`docs/qwen-240-results.json`): it accepted `"will"` for `"might"` on `new_strengthening`, and emitted `UNGROUNDED` instead of `CONTRADICTED` on a manager-approval bypass probe (score was still `0.0`).
- **Decision:** Bump `PROOF_PROMPT_VERSION` from `"2.4.0"` to `"2.5.0"` with two general, non-benchmark rule clarifications inside `_PROOF_FAITHFULNESS_PROMPT` Instruction 2 (`CONTRADICTED`):
  1. Altered modals/obligations on the same action explicitly cite possibility/permission (`may`/`might`/`could`) vs certainty (`will`) and recommendation (`should`) vs obligation (`must`).
  2. When Context states a prerequisite, condition, or approval rule and the Answer states the action happens unconditionally, automatically, or without it, emit `CONTRADICTED` (not `UNGROUNDED`).
- **Verification:** Disjoint unseen 8-pair (16-example) Fireworks `deepseek-v4p1-flash` holdout (`docs/v041-prompt250-unseen-results.json`, `temperature=0.0`, uncached): `single_pass` **`16/16`** (`8/8` swaps `CONTRADICTED`, `8/8` faithful `1.0`, `48` calls, `$0.0185`) and `decoupled` **`16/16`** (`8/8` swaps `CONTRADICTED`, `8/8` faithful `1.0`, `64` calls, `$0.0327`), with `_modal_review()` firing on only `3/8` swaps.
- **Limits:** No local loopback LLM server was available on this host during `v0.4.1`, so local Qwen3 4B re-verification on prompt `2.5.0` remains explicitly pending. Keep `ADR-017` guidance (`decoupled` recommended for local 4B / accuracy-sensitive runs) until local 4B verifies `2.5.0`.
  - *Follow-up (2026-12-21, `089f33f`):* Local Qwen3 4B rerun completed ([`qwen-250-results.json`](qwen-250-results.json)): `decoupled` **`8/8`** checks / **`8/8`** exact intended verdicts; `single_pass` **`7/8`** checks / **`6/8`** exact intended verdicts (`condition` fixed to `CONTRADICTED`; `modal` shifted to `UNGROUNDED` at score `0.0`; `new_strengthening` still missed). Keep `ADR-017` guidance.

## ADR-019: Opt-In Multi-Run Variance Measurement & Noise-Band Regression Filtering (`BF-007`)

- **Date:** 2026-12-26
- **Status:** `accepted`
- **Context:** Evaluators using non-deterministic SUTs or `temperature > 0` judges can observe small score fluctuations across runs that trigger noisy regression alerts in `kalibrag diff` / `compare`. At `temperature=0.0`, beta testing confirmed `0` run-to-run variance, so forcing repeated runs by default would multiply judge token spend and latency unnecessarily.
- **Options considered:**
  1. **Always run `N=3` repeats per example:** Measures variance automatically, but triples cost and latency for every user including deterministic CI runs.
  2. **Fixed `--noise-tolerance` band only:** Cheap and simple, but cannot reflect empirical per-example instability when variance differs across metrics or datasets.
  3. **Opt-in `repeats: int = 1` + empirical pooled-std / explicit `noise_tolerance` + optional paired-bootstrap significance:** Preserves zero overhead at default `repeats=1`, measures real variance uncached when opted in, suppresses sub-noise unit deltas as `"within_noise"` while keeping error/NaN gates fail-closed, and reuses existing `paired_bootstrap_test()`.
- **Trade-off matrix:**

| Criterion | Option 1 (Always `N=3`) | Option 2 (Fixed Band Only) | Option 3 (Opt-in `repeats` + Band + Bootstrap) |
| :--- | :--- | :--- | :--- |
| Default cost & latency | 3× worse | Best (`1×`) | **Best (`1×` at default `repeats=1`)** |
| Empirical noise awareness | Good | None | **Good (pooled sample `std` + optional bootstrap CI)** |
| Fail-closed safety | Same | Risk if set too wide | **Strong (`example_error` & finite→`NaN` never suppressed)** |
| Backwards compatibility | Breaks runtime budget | Additive | **Additive (`detect_regressions()` unchanged at defaults)** |

- **Decision:** Adopt **Option 3**. Add `repeats: int = 1` (`EvalConfig`, `evaluate()`, `aevaluate()`, CLI `--repeats`) bypassing judge cache when `repeats > 1`, storing `repeat_stats` per row (`excluded` from auto-ID hashing) and `repeat_summary` on results/`RunStore`. Add `classify_regressions()` (returning `regressions` and `within_noise`) and `summarize_metric_significance()` (reusing `paired_bootstrap_test`) with `--noise-tolerance` and `--bootstrap` flags on `kalibrag diff` and `kalibrag compare`.
- **Consequences:**
  - Deterministic `repeats=1` evaluations incur zero extra calls or schema bloat.
  - Teams running stochastic pipelines or `temperature > 0` judges can distinguish real regressions from `"within_noise"` fluctuations without masking new crashes or `NaN` scores.
  - Existing `detect_regressions()` callers remain fully compatible.

## ADR-020: Advisory Temporal Contradiction Breakdown (`BF-009`)

- **Date:** 2026-12-26
- **Status:** `accepted`
- **Context:** In temporal / versioned-document RAG pipelines, a `CONTRADICTED` verdict can reflect either pure fabrication or a model quoting an older, superseded/expired chunk retrieved alongside a newer revision. Teams need to separate stale-context conflicts from direct fabrications without invalidating `PROOF_PROMPT_VERSION = "2.5.0"` caches, changing primary `CONTRADICTED` verdicts, or breaking existing `contradiction_rate` gates.
- **Options considered:**
  1. **Prompt-level verdict split (add `STALE_CONTRADICTED` verdict):** Adds prompt complexity, risks small-model verdict drift, and forces a `PROOF_PROMPT_VERSION` bump and cache invalidation.
  2. **Post-hoc deterministic breakdown from `context_metadata` + optional `reference_date`:** Zero prompt edits, zero extra judge calls, preserves `CONTRADICTED` and `contradiction_rate`, and degrades cleanly to `direct_fabrication_or_conflict` when no temporal metadata is supplied.
  3. **New top-level judge metric:** Doubles token cost for a diagnostic only relevant when temporal metadata exists.
- **Trade-off matrix:**

| Criterion | Option 1 (Prompt Split) | Option 2 (Post-hoc Metadata Diagnostic) | Option 3 (New Judge Metric) |
| :--- | :--- | :--- | :--- |
| Cache / prompt stability | Breaks (`PROOF_PROMPT_VERSION` bump) | **Preserved (`2.5.0` unchanged)** | Preserved |
| Extra judge cost | Same | **Zero** | High (`+1` call/row) |
| Small-model reliability | Risk of verdict confusion | **Deterministic (stdlib `datetime.date`)** | Moderate |
| Backwards compatibility | Breaks verdict consumers | **100% additive (`rag_diagnostics`)** | Additive |

- **Decision:** Adopt **Option 2**. Keep `PROOF_PROMPT_VERSION = "2.5.0"`, primary `CONTRADICTED` verdicts, and `contradiction_rate` unchanged. Add `classify_contradiction_claims()` in `kalibrag/evaluators/rag.py` driven by optional `context_metadata` keys (`is_superseded`, `superseded_by`, `status`, `valid_until`/`expires_at`/`effective_until`/`end_date`, `as_of`/`effective_date`/`valid_from`/`updated_at`/`published_at`/`date`) and optional `metadata["reference_date"]`/`query_date`/`as_of`. Populate `rag_diagnostics["contradiction_breakdown"]`, `stale_contradiction_rate`, and `direct_contradiction_rate`, and render a temporal breakdown summary/callout in `MarkdownReporter` only when stale conflicts occur.
- **Consequences:**
  - Pipelines without temporal metadata see zero behavior change and zero false positives.
  - Pipelines carrying temporal chunk metadata get auditable separation between superseded-context retrieval failures and direct fabrications at zero judge cost.
  - Heuristic lexical attribution (`answer_aligned_with_superseded_chunk`) is advisory diagnostic metadata, not a release gate.

## ADR-021: Deterministic GraphRAG Entity-Bridging Hop Coverage (`BF-010`)

- **Date:** 2026-12-26
- **Status:** `accepted`
- **Context:** In multi-hop GraphRAG evaluations, `multi_hop_path_coverage` reports an all-or-nothing whole-path fraction (`0.0` if any single edge is missing), while `RetrievalEvaluator` chunk recall and `entity_coverage` only measure lexical endpoint presence. Users need a separate deterministic metric measuring whether intermediate bridge entities are structurally connected on both sides inside the retrieved subgraph.
- **Options considered:**
  1. **Overload `multi_hop_path_coverage` to return partial credit:** Breaks existing whole-path semantics and tests (`test_metric_correctness.py`).
  2. **Check lexical bridge-entity mentions in answer text:** Conflates surface mention with structural subgraph connectivity.
  3. **Add dedicated deterministic `bridge_hop_coverage` metric:** Preserves `multi_hop_path_coverage`, requires zero LLM calls, checks both undirected edges `(e_{i-1}, e_i)` and `(e_i, e_{i+1})` for every intermediate bridge entity `e_1..e_{k-1}` on paths with `len >= 3`, and omits cleanly when no multi-hop paths exist.
- **Trade-off matrix:**

| Criterion | Option 1 (Overload) | Option 2 (Lexical Mention) | Option 3 (Dedicated Structural Metric) |
| :--- | :--- | :--- | :--- |
| Backwards compatibility | Breaking | Additive | **Additive (`multi_hop_path_coverage` unchanged)** |
| Structural fidelity | Partial | Weak (misses broken edges) | **High (requires both incident edges per bridge)** |
| Cost & determinism | Free | Free | **Free & deterministic** |
| Empty / 1-hop safety | Same | Risk of fake `0.0`/`1.0` | **Cleanly returns `None` (omitted)** |

- **Decision:** Adopt **Option 3**. Add `compute_bridge_hop_coverage(retrieved_edges, gold_paths)` in `kalibrag/evaluators/graph.py`, expose `"bridge_hop_coverage"` in `GraphEvaluator.ALL_METRICS`, and export `compute_bridge_hop_coverage` in `kalibrag.__all__`.
- **Consequences:**
  - Multi-hop GraphRAG runs can distinguish partial bridging failures (e.g., `bridge_hop_coverage=0.5`, `multi_hop_path_coverage=0.0`) from lexical endpoint overlap without LLM cost.
  - Datasets with only 1-hop paths or missing `gold_paths` omit `bridge_hop_coverage` instead of fabricating misleading scores.

## ADR-022: Packaged Zero-Clone `kalibrag demo` Subcommand (`BF-014`)

- **Date:** 2026-12-26
- **Status:** `accepted`
- **Context:** Installing `kalibrag` via `pip` previously left first-time users without a runnable quickstart because `examples/rag_example/` depended on `tests/fixtures/golden_judge_responses.json` inside a repository checkout (`BF-014`). Users evaluating the package needed a single offline command that exercises the real RAG claim-proof path with zero `git clone` and zero API keys.
- **Options considered:**
  1. **Keep `examples/rag_example/` repo-only:** Requires users to clone the repo or manually set `KALIBRAG_RECORDED_FIXTURE`.
  2. **Fetch demo assets over the network at runtime:** Breaks offline/air-gapped use and introduces hidden network side effects.
  3. **Bundle demo assets in wheel package data (`kalibrag/data/demo/`) + `kalibrag.demo:RecordedDemoJudge` + `kalibrag demo` CLI:** Loads assets via `importlib.resources`, runs in a temp directory by default (zero stray files), and supports `--dir`, `--keep`, and `--overwrite`.
- **Trade-off matrix:**

| Criterion | Option 1 (Repo-Only) | Option 2 (Network Fetch) | Option 3 (Wheel-Bundled Demo) |
| :--- | :--- | :--- | :--- |
| Zero-clone UX | Poor (`git clone` required) | Good when online | **Best (works everywhere offline)** |
| Wheel size overhead | Zero | Zero | **Minimal (~5 KB text assets)** |
| Privacy / offline safety | Good | Violates zero-hidden-network | **Preserved** |
| Core dependency impact | Zero | Zero | **Zero (stdlib `importlib.resources`)** |

- **Decision:** Adopt **Option 3**. Bundle `dataset.jsonl`, `recorded_responses.json`, and `config.yaml` under `kalibrag/data/demo/` via `[tool.setuptools.package-data]` and `MANIFEST.in`, add `kalibrag/demo.py` (`RecordedDemoJudge`, `materialize_demo_files`, `run_demo`), register `kalibrag demo [--dir <path>] [--keep] [--overwrite]` in `kalibrag/cli.py`, and exercise `kalibrag demo` outside the repo checkout in `.github/workflows/testpypi-smoke.yml`.
- **Consequences:**
  - `pip install kalibrag && kalibrag demo` runs the 5-row claim-proof showcase (3 faithful, 1 contradicted, 1 honest abstention) in under ~2 seconds with zero API keys and zero stray files.
  - `examples/rag_example/` and `tests/fixtures/golden_judge_responses.json` remain intact; a parity test guarantees packaged payloads match the test fixture.

## ADR-023: Pre-`1.0` Config, Persistence Schema & CLI Contract Audit

- **Date:** 2026-12-26
- **Status:** `accepted`
- **Context:** `v0.6.0` is the final minor allowed to make pre-`1.0` contract adjustments before the `v0.9.0` API freeze ([ROADMAP_1_0.md](ROADMAP_1_0.md)). Auditing `EvalConfig`, `ThresholdConfig`, `EvaluationResult`, `ComparisonResult`, CLI flags/exit codes, `FileCache` v3 entries, and `RunStore` snapshots showed clean public naming with two small gaps: `RunStore` snapshots and `FileCache` entries lacked an explicit `schema_version` field on disk, and `EvalConfig.max_concurrency` still relied on Pydantic's default `bool -> int` coercion (unlike `repeats`, fixed in `v0.5.0`).
- **Options considered:**
  1. **Leave persistence snapshots unversioned until `v2.0`:** Makes future format migrations ambiguous and prevents `runs show` or external tools from identifying snapshot schema versions.
  2. **Require `schema_version == "1.0"` and break legacy `v0.3.x`–`v0.5.0` snapshots:** Unnecessarily breaks existing `.kalibrag/runs/` history for beta users.
  3. **Additive `schema_version` fields + legacy read fallback + zero breaking renames:** Add `RUN_STORE_SCHEMA_VERSION = "1.0"` to `RunStore.save()` (defaulting older snapshots to `"0.x-legacy"` on `load()`), validate corrupt `RunStore` payloads explicitly, add `"schema_version": CACHE_SCHEMA_VERSION` (`"v3"`) to `FileCache.set()` without changing `cache_key()`, generalize the bool guard to `max_concurrency`, and keep all existing public names and CLI exit codes (`0`/`1`/`2`/`3`) frozen for `0.7.0`–`1.0.0`.
- **Trade-off matrix:**

| Criterion | Option 1 (Unversioned) | Option 2 (Breaking) | Option 3 (Additive + Fallback) |
| :--- | :--- | :--- | :--- |
| Legacy `v0.4.x` compatibility | Preserved | **Broken** | **Preserved (`"0.x-legacy"` on read)** |
| Future migration safety | Weak | Strong | **Strong (explicit `schema_version`)** |
| Cache invalidation cost | Zero | High | **Zero (`cache_key()` unchanged)** |
| Pre-`1.0` contract stability | Good | Poor | **High (zero renames)** |

- **Decision:** Adopt **Option 3**. No public SDK symbols, `EvalConfig` fields, `ThresholdConfig` fields, or CLI exit codes are renamed or removed. All persistence and CLI contracts are recorded in [ONTOLOGY.md](ONTOLOGY.md) and [ARCHITECTURE.md](ARCHITECTURE.md).
- **Consequences:**
  - All new `RunStore` snapshots declare `"schema_version": "1.0"` and new `FileCache` entries declare `"schema_version": "v3"`.
  - Pre-`0.6.0` run snapshots continue to load, inspect (`runs show`), and diff (`kalibrag diff`) cleanly without rewriting files on disk.
  - `EvalConfig` rejects boolean values for both `repeats` and `max_concurrency`.

<a id="adr-024"></a>
## ADR-024 — Failed judgments and benchmark provenance

- **Date**: 2026-12-28
- **Status**: `accepted`
- **Context**: Assigning zero to a failed judgment rewarded failures on negative examples and distorted calibration. Checkpoints indexed by example ID could reuse results after a model or input change.
- **Options Considered**:
  1. Substitute zero for every failure and reuse results by ID.
  2. Drop failures from every metric and restart each run from scratch.
  3. Count failures as misses for intent-to-treat (ITT) accuracy, calibrate on valid scores and resume only matching runs.
- **Trade-off Matrix**:

| Criterion | Zero substitution | Drop failures | Separate denominators |
|---|---|---|---|
| ITT accuracy | Can reward failures | Hides failures | Counts each failure as a miss |
| Probability metrics | Includes invented scores | Valid scores only | Valid scores only |
| Resuming runs | Risks stale results | Repeats all calls | Reuses matching checkpoints |

- **Decision**: Adopt option 3. Keep every attempted example in ITT and category totals. Compute calibration, ROC-AUC, conformal coverage and PPI on valid judgments (`n_scored`). Key checkpoints by ordered inputs, model, endpoint, temperature, token budget, mode or framework, prompt and installed versions. Separate shadow and calibration outputs and preserve each run's original runtime version.
- **Consequences**: Report error counts alongside scores. Probability metrics can use different subsets across judges. A calibration mode with no valid judgments has undefined probability metrics and fails CLI validation. Changing the configuration can require a fresh paid run.

<a id="adr-025"></a>
## ADR-025 — Reproducible isolated RAGChecker comparisons

- **Date**: 2026-12-28
- **Status**: `accepted`
- **Context**: The five-framework benchmark used LiteLLM 1.80.0. Isolated RAGChecker used 1.115.1. A global version check rejected the merge, and aggregate scores alone cannot reconstruct matched comparisons.
- **Options Considered**:
  1. Require identical dependency environments.
  2. Allow a scoped LiteLLM difference and pair labeled scores by ID.
- **Trade-off Matrix**:

| Criterion | Identical environments | Scoped merge |
|---|---|---|
| Compatibility | Rejects the recorded isolation | Preserves both LiteLLM versions |
| Evidence | Aggregate metrics only | Saves IDs, labels and two score columns |
| Review | Needs private checkpoints | Supports offline arithmetic checks |

- **Decision**: Allow the separate LiteLLM version only for an incoming RAGChecker-only RAGBench run. Verify shared settings, hashes, sample counts, IDs, labels and aggregate totals. Use the existing pairwise scorer on jointly evaluated rows.
- **Consequences**: Preserve input order from the base run. Keep failures in ITT. Aggregate-only files lack the required comparison rows. Review IDs and labels before sharing new data. [Reproduction instructions](TESTS-INSTRUCTIONS.md#shadow-070).

<a id="adr-026"></a>
## ADR-026 — Time-boxed optional CI exception for Pillow `CVE-2026-137940`

- **Date**: 2026-12-28
- **Status**: `superseded` (resolved `2027-01-02` by `pillow==13.1.0`; exception removed from `.github/workflows/ci.yml`)
- **Context**: Optional `ragas==0.4.4` requires `pillow>=10.4.0`, resolving `pillow==13.0.0` (latest release on PyPI). `pillow 13.0.0` matches `CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9` (`ImageMath` integer division/modulo exception, `CWE-190`, `MODERATE`, `last_affected: 13.0.0`, published `2026-12-22`), with no upstream fix available. `kalibrag` core does not depend on or invoke Pillow, and core `pip-audit` passes with `0` advisories.
- **Options Considered**:
  1. Block `v0.7.0` release indefinitely until Pillow publishes `>13.0.0`.
  2. Permanently suppress `CVE-2026-137940` across CI.
  3. Temporarily ignore only `CVE-2026-137940` in `optional-extras-verification` with an automated 30-day expiry (`2027-01-27`), keeping all other security checks strict.
- **Trade-off Matrix**:

| Criterion | Block indefinitely | Permanent suppression | Time-boxed exception (`30d`) |
|---|---|---|---|
| Release progress | Stalls `v0.7.0` | Unblocks | Unblocks `v0.7.0` |
| Long-term security hygiene | Strict | High drift risk | Auto-fails CI after `2027-01-27` |
| Scope | N/A | Overbroad | Single CVE in optional job only |

- **Decision**: Adopt option 3. Only `CVE-2026-137940` is ignored in `.github/workflows/ci.yml` (`optional-extras-verification`), guarded by a date check that fails CI automatically after `2027-01-27`. During `v0.8.0`, enable weekly Dependabot monitoring for a patched Pillow release. No core dependencies change.
- **Consequences**: All other security checks (`security-and-package-audit`, `bandit`, `CodeQL`, `SonarCloud`, `GitGuardian`, and every other advisory in `optional-extras-verification`) stay blocking. When Pillow `>13.0.0` ships: (1) bump the pin in `constraints.txt`, (2) remove `--ignore-vuln CVE-2026-137940` and the date guard from `.github/workflows/ci.yml`, (3) rerun all tests and audits, (4) merge only when green. If the exception expires without an upstream fix, reassess risk explicitly instead of extending automatically.

<a id="adr-027"></a>
## ADR-027 — Promote `answer_correctness` prompt `2.0.0` (`BF-025`)

- **Date**: 2027-01-02
- **Status**: `accepted`
- **Context**: In `@mbachaud`'s `n=864` EnterpriseRAG-Bench audit (`BF-025`), `answer_correctness` (`v1.0.0`) flagged extra non-contradictory details as `"hallucinated"`/`"fabricated"`/`"invented"` on `161/587` right answers and accepted out-of-range numeric values (e.g., `erb_262`: `30%` scored `0.85` against `35–50%`). Per `ADR-017`, any prompt edit requires independent unseen validation with `PROOF_PROMPT_VERSION` kept frozen at `"2.5.0"`.
- **Options Considered**:
  1. Keep `_ANSWER_CORRECTNESS_PROMPT` `v1.0.0` unchanged.
  2. Add retrieved context to `answer_correctness` (changes metric contract, token cost, and cache keys).
  3. Add two concise, general grading rules (`v2.0.0`): non-contradictory extra details are not errors; missing required parts and out-of-range numbers/units/percentiles/dates/thresholds are factual errors.
- **Trade-off Matrix**:

| Criterion | Keep `v1.0.0` | Pass context into prompt | General rules (`v2.0.0`) |
|---|---|---|---|
| Unseen holdout (`Qwen3.5-9B`, `N=16`) | `11/16` | Untested | **`12/16` (zero regressions)** |
| `out_of_range_numeric` (`N=4`) | `3/4` (`num_1`: `0.6`) | Does not address numeric bounds | **`4/4` (`num_1`: `0.0`)** |
| Token cost & API contract | Baseline | Higher token cost, breaks reference-only contract | Minimal (~60 tokens), reference-only unchanged |
| `PROOF_PROMPT_VERSION` | `"2.5.0"` | `"2.5.0"` | `"2.5.0"` (frozen) |

- **Decision**: Adopt option 3 (`ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"`). On the disjoint 16-case unseen holdout ([`v080-answer-correctness-ab-results.json`](v080-answer-correctness-ab-results.json), local `Qwen3.5-9B-UD-Q4_K_XL`, `--reasoning off`, `temperature=0.0`, `max_tokens=1024`), `v2.0.0` improved `11/16` → **`12/16`** with **zero regressions** (`consistent_extra_detail 4/4`, `contradictory_extra_detail 3/4`, `out_of_range_numeric 3/4 → 4/4`, `partial_omission 1/4`, `0` false hallucination alarms in both).
- **Consequences**: Note honest limitations: `partial_omission` (`par_1/2/4` at `0.5`) and `bad_4` (`0.5`) remain unchanged on `Qwen3.5-9B` — threshold/3-band policies (`BF-024`) and question-grouped calibration remain important. On the separate diagnostic replay (not used for tuning), `baseline_v1` scored `1/7` (`erb_458`: `0.8`); `candidate_v2` scored `erb_434` at `0.5` (up from `0.0`, still below `0.8`) and `erb_458` timed out under local CPU `max_tokens=1024` / `timeout=240`. `FileCache` keys automatically isolate `v2.0.0` because prompts are hashed verbatim.
