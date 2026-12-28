# TRD.md — Technical Requirements & Specifications

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Runtime & Dependency Constraints

- **Python**: `>= 3.10` (CI verified on `3.10`–`3.13`; local `.venv` Python `3.14.7`).
- **Core Dependencies**: `pydantic>=2.0,<3.0`, `pyyaml>=6.0,<7.0`, `litellm>=1.0,<2.0`, `python-dotenv>=1.0,<2.0`.
- **Optional Extras**:
  - `kalibrag[text-metrics]`: `sacrebleu>=2.0`, `rouge-score>=0.1` (`TextSimilarityEvaluator` defaults to offline `exact_match` + `f1`).
  - `kalibrag[bertscore]`: `bert-score>=0.3`.
  - `kalibrag[ragas]`: `ragas>=0.4,<0.5`, `langchain-community>=0.3,<0.4`.
  - `kalibrag[dev]`: `pytest>=7.0`, `pytest-cov>=5.0`, `pyright>=1.1`, `build>=1.0`.
  - `kalibrag[audit]`: `bandit>=1.7`, `twine>=5.0`, `check-wheel-contents>=0.6`, `pip-audit>=2.7`, `ruff>=0.4`.

---

## 2. Mathematical & Algorithmic Specifications

### 2.1 Faithfulness Decision-Boundary Rules (`LiteLLMJudge.compute_calibrated_score`)
Given supported claims $S$, ungrounded claims $U$, and contradicted claims $K$, with $N = S + U + K$:
- **Proportional (`proportional`)**: $f_{\text{prop}} = S / N$.
- **Penalized (`penalized`, $\alpha \in [0, 1]$)**: $f_{\text{pen}} = \max(0.0, \min(1.0, (S - \alpha(U + K)) / N))$.
- **Strict (`strict`, default)**: Binary decision rule at $\tau = 0.50$ (not posterior probability calibration; statistical calibration helpers live in `kalibrag.core.calibration`):
  - $1.0$ if $S = N$ (or $N = 0$),
  - $0.0$ if $S = 0$ and $N > 0$,
  - $(S / N) \times 0.25$ if $K > 0$, else $(S / N) \times 0.45$.

### 2.2 Rate Limiting, Caching, & Usage Accounting
- `TokenBucketRateLimiter` enforces thread-safe and `asyncio`-safe virtual-schedule RPM/TPM limits and rejects NaN, inf, boolean, or non-positive limits.
- `FileCache` (`CACHE_SCHEMA_VERSION = "v3"`) writes SHA-256-keyed JSON atomically (`threading.Lock` + sibling temp file + `os.replace()`) with `store_prompts=False` default.
- `judge_usage` sums `calls`, `responses_with_usage`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `unpriced_calls`, and `models` across live calls only (cache hits record zero extra tokens/cost).

---

## 3. Quality & Packaging Targets

- **Type Safety**: `pyright` MUST pass with `0 errors, 0 warnings, 0 informations` across `kalibrag/` and `tests/`.
- **Security & Packaging Hygiene**: `bandit -r kalibrag -ll -ii` MUST report `0` medium/high issues, `twine check --strict dist/*` MUST pass, `check-wheel-contents dist/*.whl` MUST report `OK`, and `pip-audit` runs in CI.
- **Packaging**: Isolated PEP 517 `python -m build` MUST produce clean wheel (`kalibrag/` only) and self-contained sdist (`kalibrag/`, `tests/`, `examples/rag_example/`, `constraints.txt`).

## Evaluation coverage and proof integrity

A decoupled verification must account for every locked claim exactly once. See [ADR-012](DECISIONS.md#adr-012). The runner and both human-readable reports use `core.thresholds.threshold_failures` per rule. A missing score fails a worst-case bound. Mean gates use the rows that reported the metric. Report metadata includes `metric_counts`.

With known positive labels, an empty retrieval contributes zero to precision, recall, MRR and NDCG. Without labels the ranking metrics are skipped. Graded identifiers are normalized to strings before both DCG calculations. F1 uses 2TP/(2TP+FP+FN) and remains undefined when the denominator is zero.

`bridge_hop_coverage` (`BF-010`, `ADR-021`) evaluates only multi-hop `gold_paths` of length `>= 3` (`k >= 2`), computing the fraction of intermediate bridge entities `{e_1, ..., e_{k-1}}` whose adjacent edges `(e_{i-1}, e_i)` and `(e_i, e_{i+1})` both exist in the undirected retrieved subgraph. Absent, empty, blank, or 1-hop-only paths return `None` and are omitted from scores.
