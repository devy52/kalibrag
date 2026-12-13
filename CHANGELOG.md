# Changelog

All notable changes to `kalibrag` are documented here. The project follows
semantic versioning, with pre-1.0 behavior changes called out explicitly.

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
