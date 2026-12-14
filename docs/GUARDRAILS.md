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
- **Manual-Only PyPI Publishing**: `.github/workflows/publish.yml` MUST NOT auto-trigger on `release: [published]`; both `testpypi` and `pypi` targets require explicit `workflow_dispatch` selection (paired with GitHub Environment Protection on `pypi`).
- **Fail-Closed Example Errors**: `max_error_rate` defaults to `0.0` (opt-in tolerance) so failed examples fail `kalibrag run`, `kalibrag assert`, and `EvaluationResult.passed` rather than dropping silently.
- **Fail-Closed Judge Parsing**: Unparseable or non-JSON prose without explicit numeric/claim structure raises `ValueError` instead of fabricating scores.
- **Strict Numeric Validation**: `TokenBucketRateLimiter` and `hallucination_penalty` reject booleans, `NaN`, `inf`, and out-of-range values with explicit `ValueError`.
- **Run-ID Path-Traversal Blocking**: `RunStore` validates run IDs with `_SAFE_RUN_ID_RE` and resolves paths strictly within `runs_dir` on `save()`, `load()`, and `delete()`.
- **Fail-Closed Empty Scoring**: `RagEvaluator` rejects empty/whitespace outputs (`faithfulness=0.0`, `hallucination_rate=1.0`, `answer_relevancy=0.0`, zero judge calls) and empty contexts (`context_precision=0.0`, `context_recall=0.0`).
- **Comparison Framework & Provider Guards**: `kalibrag.compare()` rejects unknown framework names via `_SUPPORTED_COMPARE_FRAMEWORKS` and blocks non-OpenAI baseline execution unless an OpenAI-compatible `api_base` is configured.
