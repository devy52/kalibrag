# Changelog

All notable changes to `kalibrag` are documented here. The project follows
semantic versioning, with pre-1.0 behavior changes called out explicitly.

## 0.3.4 (2026-12-14)

### Fixed

- `RunStore` (`save`, `load`, `delete`): enforced `_SAFE_RUN_ID_RE` and path-containment checks to block run-ID path traversal.
- `EvalConfig`, `Runner`, and `kalibrag validate`: validated `faithfulness_mode`, `ensemble_aggregation`, and strictly positive `requests_per_minute` / `tokens_per_minute`; added offline `validate_metrics_for_tracks()` typo checking in `Runner._prepare_components()` and `kalibrag validate`; rejected conflicting `--cache` + `--no-cache` CLI flags and forwarded `--faithfulness-mode`.
- `TextSimilarityEvaluator`: added `METRIC_ALIASES = ("rouge",)` for `rouge_l` matching and removed a dead `common` loop in `_token_f1()`.
- Dataset & adapters: handled `"metadata": null` cleanly, tightened `label` coercion, fixed column-oriented scalar broadcasting, raised `FileNotFoundError` for missing dataset paths in `to_eval_examples()`, and preserved explicit empty `""` outputs and `[]` contexts in `HttpAdapter` and `PythonCallableAdapter`.
- Evaluators: failed closed on empty/whitespace answers in `RagEvaluator` (`faithfulness=0.0`, `hallucination_rate=1.0`, `claim_support_ratio=0.0`, `answer_relevancy=0.0`, 0 judge calls) and empty contexts (`context_precision=0.0`, `context_recall=0.0`); tightened `GraphEvaluator.is_refusal_response()` against mixed refusal + substantive claim outputs; avoided instantiating unclosed `AsyncOpenAI()` clients in `RagasEvaluator.__init__` when `ragas_client is None`.
- `LiteLLMJudge`: defaulted `temperature=0.0` deterministically without mutating `cache_fingerprint` (with unsupported-temperature retry fallback); raised `DEFAULT_MAX_TOKENS` to `8192` with automatic one-shot escalation to `16384` on `finish_reason="length"` empty reasoning outputs (only when callers did not pass `max_tokens`) and legacy `4096` step-down while keeping `_extract_content()` strictly fail-closed.
- `baseline_harnesses`: typed optional `DeepEvalBaseLLM` inheritance under `TYPE_CHECKING` so Pyright succeeds cleanly with or without `deepeval` installed across Python 3.10–3.13 CI matrices.

### Added / Changed

- `kalibrag.compare()`: validated framework names upfront against `_SUPPORTED_COMPARE_FRAMEWORKS`, added `faithfulness_mode` (`"strict"` / `"proportional"` / `"penalized"`) and optional `max_tokens` forwarding, guarded non-OpenAI baselines when no OpenAI-compatible `api_base` is active, and replaced `print()` calls with structured `logger` output.
- `README.md` & `docs/`: added empirical `v0.3.4` benchmark & shadow-comparison tables (`RAGBench`, `RGB`, `FRAMES`, plus archived `Pooled-1800` and `Core-700`) and recorded hardening/token-budgeting decisions in `ADR-007`.

### Verification

- Verified zero `thinking_truncation` failures (`100.0%` coverage across `RAGBench` `N=60`, `RGB` `N=60`, and `FRAMES` `N=50`) on Fireworks `deepseek-v4p1-flash`.
- `pytest tests/ -rs -q` (`386 passed`, `0` skipped/failed), `pyright` (`0` errors/warnings), `bandit -r kalibrag -ll -ii` (`0` Medium/High), `twine check --strict`, and `check-wheel-contents`.

## 0.3.3 (2026-12-14)

### Added

- Dependency-free statistical comparison primitives (`roc_auc_score`, `wilson_ci`,
  `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`,
  `paired_bootstrap_test`) exported from `kalibrag` (`kalibrag.core.stats`).
- Thinking-safe baseline harnesses (`kalibrag.evaluators.baseline_harnesses`):
  built-in `zero_shot` judge, hardened DeepEval v2 adapter (`16,384` max tokens,
  truncated JSON array salvage, `reasoning_effort` fallback), and optional
  `ragchecker` adapter wired into `kalibrag.compare()`.
- Rich shadow-comparison telemetry in `ComparisonResult` (`coverage`,
  `itt_accuracy`, `accuracy_ci_95`, `roc_auc`, `ece`, `brier_score`,
  `failure_counts`, and matched-completion `ComparisonResult.pairwise` with
  `pearson_r`, `spearman_rho`, `cohens_kappa`, and `mcnemar_p_value`) plus
  `kalibrag compare --dataset <path.jsonl>` CLI mode.
- `kalibrag[audit]` optional extra (`bandit`, `twine`, `check-wheel-contents`,
  `pip-audit`, `ruff`), automated CI `security-and-package-audit` job, and
  TestPyPI `workflow_dispatch` staging in `.github/workflows/publish.yml`.

### Fixed

- Edge-case and security hardening: natural `"I don't know"` refusal markers in
  `GraphEvaluator`, unpenalized empty-context abstention handling in
  `RagEvaluator.answer_relevancy`, and `http://`/`https://` scheme enforcement
  in `HttpAdapter`.

## 0.3.2 (2026-12-13)

### Fixed

- `kalibrag.compare()` now defaults `judge_model` to `"gpt-4o-mini"` and
  `api_base` to `None` (reading `OPENAI_API_BASE` / `OPENAI_BASE_URL` only when
  explicitly set) instead of routing default calls to a third-party gateway.

### Added

- SDK parity in `kalibrag.evaluate()`, `kalibrag.aevaluate()`, and
  `EvaluationResult`: added `thresholds`, `evaluator_config`, `cache_dir`,
  `save_run`, `run_id`, and `runs_dir` arguments, `EvaluationResult.passed`,
  `EvaluationResult.threshold_failures`, `EvaluationResult.save_report()`, and
  top-level exports for `EvalConfig` and `ThresholdConfig`.
- CLI ergonomics: `kalibrag --version` / `-V`, zero-token
  `kalibrag validate --config <path>`, and `kalibrag runs show|delete <run_id>`
  backed by `RunStore.delete()`.
- Async pytest helpers: `aassert_faithful()`, `aassert_rag_quality()`, and
  `aassert_graph_grounded()` re-exported from `kalibrag`.
- GitHub Actions PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`).

## 0.3.1 (2026-12-11)

### Behavior change: example errors fail by default

`kalibrag run` and `kalibrag assert` now fail (non-zero exit) when any example
raises an error, even if the successfully scored examples pass their
thresholds. Previously, errored examples were omitted from aggregates without
failing the run.

`max_error_rate` is now an explicit opt-in tolerance. When unset, the allowed
error rate is `0.0`. To retain the old permissive behavior, set it explicitly:

```yaml
max_error_rate: 0.05   # allow up to 5% of examples to error
```

This is a user-visible behavior change in a patch release. It is intentional:
silent example loss can make a run look healthier than it is, especially in CI.
No scoring code changed, so v0.3.0 benchmark numbers remain comparable.

### Added

- Per-example and aggregate **judge usage accounting**: live judge calls record
  provider-reported prompt/completion/total tokens and best-effort USD cost in
  `judge_usage`. Reports and the CLI expose the aggregate without conflating
  judge spend with the system-under-test `cost` metric. Unknown pricing is
  reported as unpriced rather than as zero cost.
- `constraints.txt` with the exact dependency set jointly verified by
  `pip check` for development and optional-framework installs.
- A zero-key `examples/rag_example/` quickstart that replays recorded judge
  payloads through the real RAG prompt/parse path (`recorded_judge`), so the
  example exercises claim-proof parsing without a network call.
- `tests/test_release_031.py`, covering judge-usage isolation/aggregation, cache
  hits, unpriced calls, and the error gate.

### Changed

- Config-relative dotted-path imports now also add the config file's directory
  to `sys.path`, so adapters/judges next to a config resolve from console
  scripts (not just from `python -m`).
- Documentation clarified that the `dummy` judge returns deterministic
  pseudo-scores (a prompt hash), not a quality signal.

### Packaging

- The source distribution now ships a self-contained package test suite:
  `tests/conftest.py`, `tests/fixtures/`, and the `examples/rag_example/`
  assets.
- The bundled README no longer links to repository-only docs that are absent
  from the PyPI sdist; those paths are shown explicitly as source-checkout
  artifacts.
- Verification artifacts for the release are recorded under `release/v0.3.1/`.
