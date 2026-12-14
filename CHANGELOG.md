# Changelog

All notable changes to `kalibrag` are documented here. The project follows
semantic versioning, with pre-1.0 behavior changes called out explicitly.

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
