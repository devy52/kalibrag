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
