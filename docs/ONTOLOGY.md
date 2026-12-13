# ONTOLOGY.md — Domain Entities, Invariants, & Metric Directionality

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Domain Entities & Relationships

| Entity | Definition | Key Invariants |
|---|---|---|
| **Project** | Isolated workspace owning datasets, credentials, runs, and cache entries. | `slug` is globally unique; cross-project resource access MUST return `403`/`404`. |
| **APIKey** | Scoped bearer token authenticating SDK/CI/UI clients to one project. | Raw key shown once on creation; DB retains only `SHA-256` hash + prefix. |
| **JudgeCredential** | Optional encrypted LLM judge key/endpoint saved on a project. | `encrypted_api_key` never decrypted in list/read endpoints; injected only in memory during runs. |
| **Dataset** | Immutable versioned collection of `EvalExample` inputs (`input`, optional `context`, `reference`, `metadata`). | `example_count == len(dataset_examples)`. |
| **EvalRun** | Execution of an `EvalConfig` against a `Dataset` (or inline examples). | Status transitions monotonically into terminal states (`completed`, `gate_failed`, `failed`, `cancelled`). |
| **EvalRunItem** | Per-example output, scores, claim-proof metadata, and isolated error record. | `error_message` non-null excludes the row from positive metric averages and increments `error_count`. |
| **JudgeCacheEntry** | Cached judge `(score, proof)` keyed by `(project_id, backend, model, fingerprint, prompt_sha256)`. | Cache hits MUST NOT record additional `judge_usage` spend. |

---

## 2. Metric & Cost Directionality Ontology (`kalibrag.core.regression`)

| Category | Metric Examples | Direction | Notes |
|---|---|---|---|
| **Quality / Grounding Scores** | `faithfulness`, `answer_relevancy`, `answer_correctness`, `context_precision`, `context_recall`, `entity_coverage`, `relation_coverage`, `path_coverage`, `cypher_validity`, `precision_at_k`, `recall_at_k`, `mrr`, `ndcg_at_k`, `exact_match`, `f1`, `hallucination_span_f1` | **Higher is better** (`[0.0, 1.0]`) | Track-prefixed in multi-track mode (e.g. `rag.faithfulness`). |
| **Error / Hallucination Rates** | `hallucination_rate`, `contradiction_rate`, `ungrounded_rate` | **Lower is better** (`[0.0, 1.0]`) | Rise above baseline triggers regression alert. |
| **System-Under-Test (SUT) Latency & Cost** | `latency_ms`, `cost` | **Lower is better** | Measures target RAG system cost/latency only; never mixed with judge cost. |
| **Judge Accounting (`judge_usage`)** | `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, `unpriced_calls` | **Accounting metadata** | Tracked separately per row (`metadata.judge_usage`) and per run (`run.judge_usage`). |
