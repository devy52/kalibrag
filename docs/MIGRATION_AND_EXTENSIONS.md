# Migration Guide, SemVer Policy, Extensions & Troubleshooting

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

## 1. `0.4.x` → `1.0.0` Migration Guide

| Change | Affected Versions | What Changed | Required Action |
|---|---|---|---|
| **`FileCache` v3 canonical JSON keys** | `<= 0.4.3` → `0.4.5+` | Keys switched from pipe-delimited strings to canonical JSON arrays with `"schema_version": "v3"`. | None. Expect a clean one-time cache miss on first run; old entries stay untouched on disk. |
| **`RunStore` schema version `"1.0"`** | `<= 0.5.0` → `0.6.0+` | Snapshots written by `RunStore.save()` include `"schema_version": "1.0"`. Corrupt payloads raise `ValueError`. | None. Pre-`0.6.0` snapshots load cleanly as `"0.x-legacy"` without rewriting files. |
| **Opt-in run persistence (`save_run=False`)** | `0.3.5+` | `EvalConfig.save_run`, `evaluate()`, and `aevaluate()` default to `False`. | Pass `--save-run`, `--run-id`, `save_run: true`, or `save_run=True` when persisting runs for `kalibrag diff`. |
| **Fail-closed example errors (`max_error_rate=0.0`)** | `0.3.x+` | Errored examples fail `run`, `assert`, and `EvaluationResult.passed` instead of being dropped. | Set `max_error_rate` explicitly only when partial-run tolerance is intended. |
| **`expected_point_checks` validation** | `0.4.2`–`0.4.4+` | Proof references resolve even when `excerpt` is `null`; mismatches emit `missing_proof_claim`, `ambiguous_proof_claim`, `invalid_verdict`, `verdict_conflict`, `claim_text_mismatch`, `stale_excerpt`, or `stale_proof_ref`. | Prefer `expected_point_checks` (with `claim_id` / text) over labels-only `expected_points`. |
| **`answer_correctness` prompt `2.0.0` & reasoning** | `0.8.0+` | Adds two general grading rules (`ADR-027`; `PROOF_PROMPT_VERSION` stays `"2.5.0"`) and saves judge reasoning under `metadata["answer_correctness_reasoning"]`. | Re-baseline `answer_correctness` comparisons across the upgrade; cache keys isolate automatically. |
| **Opt-in decoupled `verification_retries`** | `0.8.0+` | `RagEvaluator(..., verification_retries=0)` allows bounded retries on `"Incomplete verification:"` before failing closed (`BF-027`). | Default stays `0`; pass `evaluator_config: {extraction_mode: decoupled, verification_retries: 1}` to opt in. |
| **Zero-clone `kalibrag demo`** | `0.6.0+` | Demo files are bundled under `kalibrag/data/demo/` via `importlib.resources`. | Run `kalibrag demo` anywhere with no `git clone` or API key. |
| **Pillow `13.1.0` optional constraint** | `0.8.0+` | `constraints.txt` pins `pillow==13.1.0`, clearing `CVE-2026-137940` (`ADR-026` superseded). | Reinstall optional Python 3.12 profile with `-c constraints.txt`. |

---

## 2. SemVer Compatibility Policy

- **Pre-`1.0` (`0.4.x`–`0.8.x`):** Minor bumps (`0.x.0`) may introduce additive contracts or documented pre-`1.0` cleanups; patch bumps (`0.x.y`) contain bug fixes, diagnostics, and docs only.
- **API freeze at `v0.9.0`:** Feature freeze begins; `tests/test_public_api_contract.py` pins `__all__`, public function signatures/defaults, `EvalConfig`/`ThresholdConfig` fields, CLI flags/exit codes, and `RunStore`/`FileCache` schemas.
- **`1.x` stability guarantee:** Breaking changes to any frozen public surface require a major bump (`2.0.0`). New metrics, opt-in flags, and advisory diagnostics ship additively in `1.x` minor releases.

---

## 3. Extension Cookbook

Register extensions by dotted Python path (`module:ClassName`) in `config.yaml` — no entry-point auto-discovery is used so `kalibrag` never imports third-party packages unexpectedly.

### Custom `BaseAdapter`

```python
from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter


class MyPipelineAdapter(BaseAdapter):
    def run(
        self, example_input: str, metadata: dict | None = None
    ) -> str | AdapterResponse:
        return AdapterResponse(
            output=f"Answer to: {example_input}",
            context=["Retrieved passage text."],
            latency_ms=12.5,
        )
```

### Custom `BaseEvaluator`

```python
from kalibrag.contracts.evaluator import BaseEvaluator


class LengthEvaluator(BaseEvaluator):
    DEFAULT_METRICS = ["char_count"]
    ALL_METRICS = ("char_count",)

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: str | None = None,
        context: list[str] | None = None,
        metadata: dict | None = None,
    ) -> dict[str, float]:
        return {"char_count": float(len(output))}
```

### Custom `BaseJudgeBackend`

```python
from kalibrag.contracts.judge_backend import BaseJudgeBackend


class ConstantJudge(BaseJudgeBackend):
    def score(self, prompt: str) -> float:
        return 1.0
```

> `BaseJudgeBackend.score_with_proof()` and `ascore()`/`ascore_with_proof()` provide default wrappers around `score()`, so minimal judges work seamlessly for both scalar metrics (including `answer_correctness`) and async execution.

### Custom `BaseReporter`

```python
from pathlib import Path
from kalibrag.contracts.reporter import BaseReporter


class LineCountReporter(BaseReporter):
    def render(
        self,
        results: list[dict],
        output_path: str,
        run_info: dict | None = None,
    ) -> None:
        Path(output_path).write_text(f"rows={len(results)}\n", encoding="utf-8")
```

---

## 4. Troubleshooting

| Symptom | Likely Cause | Resolution |
|---|---|---|
| Ollama `qwen3.5:9b` gives inconsistent JSON/verdicts | Ollama ships `qwen3.5:9b` with `presence_penalty: 1.5` (`BF-028`). | Pass `presence_penalty: 0` in `judge_config` alongside `temperature: 0.0`. |
| `Judge response content was empty (reasoning tokens may have exhausted max_tokens)` | Reasoning model consumed output budget inside `<think>...</think>`. | Raise `judge_config.max_tokens` (e.g., `8192` or `16384`), or disable thinking (`--reasoning off` for local `llama-server`). |
| `Incomplete verification: expected one verdict per locked claim` | Local/small judge dropped a locked claim in decoupled Stage 2 (`BF-027`). | Set `evaluator_config: {extraction_mode: decoupled, verification_retries: 1}` to allow one guided retry before failing closed. |
| Unexpected cache misses after upgrading from `0.4.3` | `FileCache` v3 canonical JSON keys replaced pipe-delimited keys. | Normal one-time migration miss; run `kalibrag cache clear` if you want to remove old files. |
| `ragchecker` fails to install with `bert-score` / `transformers>=5` | `refchecker` pins `transformers>=4.41,<5.0` while `bert-score` pulls `transformers 5.x`. | Keep `ragchecker` in a separate isolated virtual environment (`requirements-benchmarks.txt`). |
| `kalibrag diff` warns about mismatched IDs | Examples lacked stable `id` values across runs. | Give every row a unique, stable `id` in your dataset JSONL/CSV. |
| `kalibrag run` exits `3` (error gate) | One or more examples errored and `max_error_rate` defaults to `0.0`. | Inspect row `error` fields; fix the failing judge/adapter call or opt into `max_error_rate` explicitly. |
