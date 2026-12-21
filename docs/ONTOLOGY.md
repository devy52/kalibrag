# ONTOLOGY.md — Data Models & Metric Directionality

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Library Objects

| Symbol | Module | Role |
|---|---|---|
| `EvalExample` | `kalibrag.core.dataset` | Single evaluation input (`id`, `input`, `reference`, `context`, `metadata`). |
| `ThresholdConfig` | `kalibrag.core.config` | CI gate (`min`, `max`, `worst_case_min/max`, `tail_min/max`, `max_failure_rate` + `failure_below`). |
| `EvalConfig` | `kalibrag.core.config` | Full run configuration (tracks, adapter, judge, rate limits, cache, run store, thresholds). |
| `AdapterResponse` | `kalibrag.contracts.adapter` | Target system response (`output`, `context`, `latency_ms`, `cost`, `metadata`). |
| `EvalResult` | `kalibrag.core.runner` | Internal run output (`aggregate()`, `error_count`, `error_rate`, `failed_thresholds()`, `judge_usage`). |
| `EvaluationResult` | `kalibrag.api` | Public SDK result (`scores`, `passed`, `threshold_failures`, `run_id`, `save_report()`, `to_dataframe()`). |
| `ComparisonResult` | `kalibrag.api` | Cross-framework `compare()` output (`metrics`, `records`, `to_markdown()`, `to_dataframe()`). |

---

## 2. Metric & Cost Directionality (`kalibrag.core.regression`)

| Category | Metrics | Direction |
|---|---|---|
| **Quality / Grounding Scores** | `faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`, `entity_coverage`, `relation_coverage`, `path_coverage`, `cypher_validity`, `precision_at_k`, `recall_at_k`, `mrr`, `ndcg_at_k`, `exact_match`, `f1`, `hallucination_span_f1` | **Higher is better** (`[0.0, 1.0]`). Track-prefixed in multi-track mode. |
| **Error / Hallucination Rates** | `hallucination_rate`, `contradiction_rate`, `ungrounded_rate` | **Lower is better** (`[0.0, 1.0]`). Increases above threshold flag regressions. |
| **Target System Latency & Cost** | `latency_ms`, `cost` | **Lower is better**. Measures the evaluated SUT only. |
| **Judge Accounting (`judge_usage`)** | `calls`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `unpriced_calls` | **Accounting metadata**. Tracked separately from SUT `cost`. |

## Audit clarifications

- `claim_id` is a string scoped to one locked list. It is independent of the dataset example ID.
- `context_metadata` is positional and must accompany replacement passages. `relevant_chunks` is ground truth and survives replacement.
- A labeled retrieval miss contributes a zero to the aggregate denominator. An unlabeled example contributes no ranking score.
- `example_error` in a regression list denotes a new execution failure. The CLI separately counts unpaired rows and lost metric values.
