# GUARDRAILS.md — Library Safety & Operational Invariants

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Credential & Environment Isolation

- **No Import-Time `.env` Side Effects**: `import kalibrag` MUST NOT call `load_dotenv()`. Only the CLI (`kalibrag/cli.py:main`) loads `.env` from the current working directory (`override=False`).
- **Cache Fingerprint Scrubbing**: `LiteLLMJudge.cache_fingerprint` excludes `_SENSITIVE_FINGERPRINT_KEYS` (`api_key`, `aws_access_key_id`, `aws_secret_access_key`, `aws_session_token`, `azure_ad_token`, `authorization`, `headers`, `extra_headers`, `token`) so credentials never enter disk cache keys or JSON files.
- **No Hidden Third-Party Gateway Default**: `kalibrag.compare()` MUST default `api_base=None` (using native LiteLLM routing unless an explicit endpoint is passed or configured via `OPENAI_API_BASE` / `OPENAI_BASE_URL`), preventing accidental leakage of caller keys to unrelated endpoints.

---

## 2. Prompt Privacy, Persistence, Telemetry, & Fail-Closed Evaluation

- **Prompt Hashing Default & Proof Disclosure**: `EvalConfig.cache_store_prompts` defaults to `False`, storing `prompt_sha256` without raw prompts on disk. Cached `score_with_proof` entries still store structured `proof` claim/evidence payloads unless `--no-cache` / `cache=False` / `isolated=True` is active.
- **Opt-In Run Persistence (`save_run=False`)**: Both `EvalConfig.save_run` (CLI/YAML) and `kalibrag.evaluate()` / `aevaluate()` (Python SDK) default `save_run` to `False`. Historical snapshots in `.kalibrag/runs/` are written only when explicitly requested (`--save-run`, `--run-id`, `save_run: true`, or `save_run=True`), and `kalibrag run` rejects contradictory `--save-run` + `--no-save-run` / `--isolated` flags.
- **Fail-Safe OpenInference Telemetry (`eval.passed`)**: `Runner` and `export_openinference_jsonl()` MUST propagate configured `ThresholdConfig` outcomes (`eval.passed`, `eval.run_passed`, `eval.threshold_failures`) rather than inferring pass/fail from a fixed `0.5` faithfulness cutoff; unthresholded runs omit `eval.passed`, and errored rows emit `status_code="ERROR"`, `eval.error`, and `eval.passed=False`.
- **Manual-Only PyPI Publishing & Explicit Workflow Approval**: `.github/workflows/publish.yml` MUST NOT auto-trigger on `release: [published]`; both `testpypi` and `pypi` targets require explicit `workflow_dispatch` selection (paired with GitHub Environment Protection on `pypi`). Agents MUST NOT dispatch `publish.yml` or `testpypi-smoke.yml` automatically on a version bump — wait for explicit user approval before publishing or running release workflows, since multiple changes may land together in the same version.
- **Fail-Closed Example Errors**: `max_error_rate` defaults to `0.0` (opt-in tolerance) so failed examples fail `kalibrag run`, `kalibrag assert`, and `EvaluationResult.passed` rather than dropping silently.
- **Fail-Closed Judge Parsing**: Unparseable or non-JSON prose without explicit numeric/claim structure raises `ValueError` instead of fabricating scores.
- **Strict Numeric Validation**: `TokenBucketRateLimiter` and `hallucination_penalty` reject booleans, `NaN`, `inf`, and out-of-range values with explicit `ValueError`.
- **Run-ID Path-Traversal Blocking**: `RunStore` validates run IDs with `_SAFE_RUN_ID_RE` and resolves paths strictly within `runs_dir` on `save()`, `load()`, and `delete()`.
- **Fail-Closed Empty Scoring**: `RagEvaluator` rejects empty/whitespace outputs (`faithfulness=0.0`, `hallucination_rate=1.0`, `answer_relevancy=0.0`, zero judge calls) and empty contexts (`context_precision=0.0`, `context_recall=0.0`).
- **Comparison Framework & Provider Guards**: `kalibrag.compare()` rejects unknown framework names via `_SUPPORTED_COMPARE_FRAMEWORKS` and blocks non-OpenAI baseline execution unless an OpenAI-compatible `api_base` is configured.

---

## 3. Scope & Contribution Filter (Issues, Fixes & Upgrades)

Use this filter when triaging GitHub Issues, Discussions, and PRs (see [`PRD.md`](PRD.md) and `ADR-002`–`ADR-017`).

- **Accepted (`YES` — prioritize):**
  1. Serves the core evaluation harness (loading, running, scoring, gating, comparing, or reporting evals) or one of the 3 core problems (strict anti-dilution claim-proof scoring, open-weight/reasoning structured-output resilience, GraphRAG topology / honest-abstention handling).
  2. Keeps core installs lightweight (`pydantic`, `pyyaml`, `litellm`, `python-dotenv` only; optional integrations behind lazy-loaded extras).
  3. Preserves fail-closed, reproducible, auditable behavior and safe defaults (`max_error_rate=0.0`, `save_run=False`, `cache_store_prompts=False`, no import-time `.env` loading, no hidden gateway defaults, separate `judge_usage` vs SUT `cost`).
  4. Matches the verification bar:
     - **Bug fixes / deterministic safety invariants:** one minimal reproducible test case.
     - **Prompt, heuristic, or scoring-rule changes:** independent unseen validation (no tuning on 1–2 anecdotes; see [`ADR-017`](DECISIONS.md#adr-017)).
- **Considered / Deferred:**
  - Small-model prompt tuning & broader unseen validation.
  - External fixtures, deep audit sweeps, and beta confirmation.
  - Optional heavy-dependency conflicts (`RAGChecker` / `RefChecker` / `BERTScore` / `TruLens`).
  - Net-new metrics/taxonomies (e.g., multi-run noise bands, temporal contradiction splits, bridge-hop coverage).
- **External Reply Guardrail:**
  - Never promise or cite specific future version numbers in public replies (issues, forums, social threads); state only that the item has been logged.
- **Cross-Document Sync Rule:**
  - Whenever feedback, priorities, target versions, or phases change, update every affected tracker and handoff doc in the same change (`BETA_FEEDBACK.md`, `BETA_FEEDBACK_IMPLEMENTATION.md`, and `TASKS.md`) so no file disagrees on status or version assignment.
- **Version Bump Media & Docs Sync Rule:**
  - Every version bump MUST update `README.md`, `CHANGELOG.md`, living docs, and regenerate version-labeled media (`docs/assets/kalibrag-demo.gif`, `docs/assets/kalibrag-validation.svg`, and any other affected media) in the same commit. `docs/assets/kalibrag-benchmark.svg` is regenerated only when the underlying shadow benchmarks are rerun so provenance stays truthful.
- **Organic SemVer Versioning Rule:**
  - Use planned minor bumps (`0.5.0`, `0.6.0`, `0.7.0`, …) for scheduled feature/hardening milestones, and mint sequential patch versions (`0.4.6`, `0.4.7`, `0.5.1`, `0.5.2`, …) organically only when a milestone splits into smaller reviewable drops or requires post-release beta/bug fixes. Never skip patch numbers within a line, and never create filler `.8`/`.9` releases solely to count up to the next minor.
- **Versioned Development Branch Rule:**
  - When working on a versioned development branch (e.g., `dev/v0.4.5`) and advancing to a new target version (e.g., `0.4.6`), rename that local branch (`git branch -m dev/v0.4.5 dev/v0.4.6`) so the branch name always matches the active version.
- **Out of Scope / Rejected (`NO`):**
  - Hosted web servers, REST APIs, database backends, dashboards, or browser/frontend UIs (`ADR-004`).
  - Required heavy dependencies in core install or eager optional imports (`ADR-002`).
  - Silent error drops, silent claim skipping, prose-guessed scores, hidden network/disk side effects, or hidden third-party API routing (`ADR-003`, `ADR-005`, `ADR-012`).
  - Application-specific RAG/prompt business logic that belongs in the caller's `BaseAdapter`.
  - Unvalidated prompt patches tuned to tiny probe sets (`ADR-017`).
