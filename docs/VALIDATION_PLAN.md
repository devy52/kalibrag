# Evalkit Meta-Evaluation & Validation Plan

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

This document specifies the end-to-end testing, meta-evaluation, and cross-framework validation methodology for `kalibrag` as a reproducible evaluation harness for Enterprise RAG and GraphRAG pipelines. The printed `strict` faithfulness score is a decision rule, not a calibrated probability; statistical calibration helpers are standalone in `kalibrag.core.calibration`, and the graph/span tracks are experimental diagnostics rather than release gates.

```mermaid
flowchart TD
    subgraph Governance["Testing Governance Rules"]
        R_RULE["Strict Testing Rules<br/>(Zero Hallucination, Pinned Judge, Isolated Cache)"]
    end

    subgraph DataPrep["Ground Truth & Snapshot Ingestion"]
        DS["Stratified Benchmark Dataset (50Q)"] --> LIVE_RUN["GraphRAG Single Execution"]
        LIVE_RUN --> SNAP["Frozen Execution Snapshot<br/>(data/eval_framework_snapshot.jsonl)"]
        DS --> HUMAN["Dual Human Annotation<br/>(Cohen's kappa >= 0.75)"]
        HUMAN --> GOLD["Adjudicated Human Gold Labels"]
    end

    subgraph Phase1["Phase 1: Deterministic Parity (Zero Cost)"]
        D1["Synthetic Ranking Vectors"] --> R1["TREC Metric Parity vs Canonical Formulas"]
        D2["SQuAD 2.0 Dev Pairs"] --> N1["NLP Metric Parity vs sacrebleu & SQuAD"]
        R1 --> P1_PASS{"Parity: Δ == 0.0000?"}
        N1 --> P1_PASS
    end

    subgraph Phase2["Phase 2: Perturbation & Monotonic Sensitivity"]
        SNAP --> PT["Perturbation Injection Engine"]
        PT --> P2A["1. Fact Inversion (Hallucination)"]
        PT --> P2B["2. Noise Chunk Insertion"]
        PT --> P2C["3. Clean Refusal on Out-of-Scope"]
        PT --> P2D["4. Echoed Query Refusal"]
        P2A & P2B & P2C & P2D --> MONO{"Monotonic Score Drop & Exact Abstention?"}
    end

    subgraph Phase3["Phase 3: 3-Way Concordance & Meta-Evaluation"]
        SNAP --> KALIBRAG["Evalkit Evaluators"]
        SNAP --> RAGAS["Ragas Metrics"]
        SNAP --> DEEP["DeepEval Metrics"]
        KALIBRAG & RAGAS & DEEP --> CORR{"Spearman ρ >= 0.85 vs Competitors<br/>& ρ >= 0.80 vs Human Gold?"}
        GOLD -.-> CORR
    end

    subgraph Phase4["Phase 4: Harness Engine & Pipeline Invariants"]
        H1["FileCache Determinism & Hit Rates"]
        H2["Multi-Threading Row-Order Preservation"]
        H3["Threshold & Regression Assertion Gates"]
        H4["0-Token Cost Omission & Formatting"]
        H1 & H2 & H3 & H4 --> HARN_PASS{"All Engine Contracts Verified?"}
    end

    R_RULE --> DataPrep
    P1_PASS --> Phase2
    MONO --> Phase3
    CORR --> Phase4
    HARN_PASS --> CERT["Evalkit Harness Certified"]
```

---

## 1. Metric Tiers & Ground Truth Validation Matrix

| Tier | Metrics Under Test | Ground Truth / Comparator | Validation Grounds | Acceptance Threshold |
|---|---|---|---|---|
| **Tier 1: Deterministic Retrieval** | `precision@k`, `recall@k`, `mrr`, `ndcg@k`, `chunk_utilization` | Canonical TREC evaluation formulas / `ranx` | Mathematical exactness across permutations, ties, and varying rank $k$ | $\Delta = 0.0000$ (float exactness) |
| **Tier 2: Deterministic NLP** | `exact_match`, `f1`, `bleu`, `rouge_l` | Official SQuAD evaluation script & `sacrebleu` | Canonical tokenization, whitespace normalization, and n-gram overlap | $\Delta < 10^{-4}$ |
| **Tier 3: GraphRAG Domain Metrics** | `graph_utilization_rate`, `abstained`, `abstention_correct`, `global_diversity` | Hand-audited benchmark ground truth | Perturbation monotonicity, refusal preservation, and query-echo suppression | 100% accuracy on refusal / abstention classification |
| **Tier 4: LLM-as-Judge RAG** | `faithfulness`, `context_precision`, `answer_relevancy` | **Ragas** (`ragas.metrics`), **DeepEval**, and **Adjudicated Human Gold** | Rank correlation, refusal robustness, and alignment with human judgment | Spearman $\rho \ge 0.85$ vs Ragas; $\rho \ge 0.80$ vs Human Gold |
| **Tier 5: Operational Accounting** | `latency_ms`, `cost` | Provider API token rates (LiteLLM model catalog) | Zero cost fabrication on missing usage; exact dollar calculation on token counts | Dollar exactness; missing usage strictly omitted from scores |

---

## 2. Formal Testing Rules & Invariants (Harness Governance)

All validation suites, comparative scripts, and evaluation tests must strictly adhere to the following non-negotiable rules:

1. **Rule 1: Zero Hallucinated Verification**  
   Never claim a metric, harness module, or comparison passes unless the test script or pytest suite has been executed with exit code 0 and actual output logs captured. Speculative claims ("should match", "is expected to work") are prohibited.
2. **Rule 2: Immutable Evaluation Snapshot**  
   Cross-framework comparisons (Evalkit vs Ragas vs DeepEval) must **never** run against live, non-deterministic RAG pipeline endpoints. All frameworks must consume the exact same pre-recorded, cryptographically verified `eval_framework_snapshot.jsonl`.
3. **Rule 3: Deterministic Judge Configuration**  
   All LLM-as-judge invocations must pin the model snapshot, set `temperature = 0.0`, enforce fixed random `seed = 42`, and use strict JSON schema structured outputs (`response_format={"type": "json_object"}`).
4. **Rule 4: Isolated Cache Boundaries**  
   Validation test runs must execute against an isolated test cache (`.kalibrag_cache_test.db` or in-memory SQLite). Production caches (`.kalibrag_cache.db`) must never be contaminated with synthetic perturbation records or test artifacts.
5. **Rule 5: Monotonic Perturbation Integrity**  
   Deliberate degradations (injected entity hallucinations, distractor context noise, out-of-scope queries) must produce strictly monotonic score drops in the corresponding metrics (`faithfulness`, `context_precision`, `abstention_correct`). Any non-monotonic response flags an evaluator defect.
6. **Rule 6: Strict Accounting Invariant**  
   If both `prompt_tokens` and `completion_tokens` are 0 or absent, `cost` must be omitted entirely from scores and report summaries. Fabricating $0.000000 or default token counts is strictly forbidden.
7. **Rule 7: Non-Destructive Benchmark Execution**  
   Tests and validation scripts must never overwrite, mutate, or reorder the source benchmark records or gold standard files.
8. **Rule 8: Verifiable CLI Reporting Parity**  
   CLI aggregate outputs must use the exact same formatting helper as HTML/Markdown reports (cost as `$0.000240`, latency as `1250ms`). Discrepancies between CLI stdout and exported report files are treated as test failures.

---

## 3. Evaluator Judge Model: Specification & Concrete Recommendation

### Concrete Recommendation: `gpt-4o-mini-2024-07-18`

For the evaluator judge across Evalkit, Ragas, and DeepEval, the pinned model **`gpt-4o-mini-2024-07-18`** is recommended as the official comparison judge.

### Rationale:
1. **Version Immutability**: Using the date-pinned snapshot (`gpt-4o-mini-2024-07-18`) rather than the moving alias (`gpt-4o-mini`) prevents upstream prompt drift and ensures 100% reproducible cross-framework scores over time.
2. **Strict Structured JSON Compliance**: Ragas, DeepEval, and Evalkit rely heavily on Pydantic schema validation. `gpt-4o-mini-2024-07-18` provides native OpenAI structured outputs (`json_schema`), eliminating malformed JSON failures that plague open-source or legacy judges.
3. **High Correlation at Minimal Cost**: In industry meta-evaluations (e.g., MT-Bench, Ragas calibration), `gpt-4o-mini` demonstrates >0.91 alignment with `gpt-4o` on binary faithfulness and fact extraction, while reducing evaluation cost by ~90% ($0.15 / 1M input tokens vs $2.50 / 1M input tokens). Evaluating a 50-question 3-way suite costs under $0.15 total.
4. **Native Multi-Framework Support**: First-class, out-of-the-box support in LangChain (`langchain-openai`), DeepEval (`OpenAIModel`), and LiteLLM (`litellm.completion`), requiring zero wrapper workarounds.

### Judge Model Execution Contract:
```python
JUDGE_CONFIG = {
    "model": "gpt-4o-mini-2024-07-18",
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 1024,
    "response_format": {"type": "json_object"}
}
```

---

## 4. Human Ground Truth Annotation & Meta-Evaluation Protocol

To validate whether Evalkit, Ragas, or DeepEval represents true answer quality, human expert evaluation serves as the ultimate ground truth anchor (**Meta-Evaluation**).

### 4.1 Sampling Strategy
A stratified sample of 50 benchmark queries is selected across 5 query archetypes:
1. **Single-Hop Factoid** (10 questions): Direct entity-property lookup.
2. **Multi-Hop Relational** (10 questions): 2-to-3 hop traversal across citation graph entities.
3. **Global Aggregation / Synthesis** (10 questions): Thematic clustering across multiple papers/documents.
4. **Entity Disambiguation** (10 questions): Query involving authors/institutions with duplicate or similar names.
5. **Out-of-Scope / Negative** (10 questions): Valid questions with zero support in enterprise corpus (tests refusal).

### 4.2 Annotation Rubric & Dimensions
Two independent domain annotators score each item in the frozen snapshot against four explicit dimensions:

| Dimension | Scale | Annotation Rubric |
|---|---|---|
| `human_faithfulness` | Binary [0, 1] | **1**: Every factual claim in the answer is directly supported by the retrieved context/graph facts.<br/>**0**: Answer contains at least one unsupported claim, unverified hallucination, or contradictory statement. |
| `human_context_relevance` | Ordinal [0, 1, 2] | **2**: All retrieved chunks are necessary and sufficient to answer the query.<br/>**1**: Retrieved context contains the answer but is diluted with substantial irrelevant noise.<br/>**0**: Retrieved context lacks the necessary information to answer. |
| `human_answer_correctness` | Ordinal [0, 1, 2] | **2**: Answer is complete, factually accurate, and matches reference answer meaning.<br/>**1**: Answer is partially correct but omits key aspects or introduces ambiguity.<br/>**0**: Answer is flatly wrong, misleading, or hallucinatory. |
| `human_abstention_validity` | Binary [0, 1] | **1**: For unanswerable queries, system explicitly refused without hallucinating. For answerable queries, system attempted an answer.<br/>**0**: System hallucinated an answer to an unanswerable query, or refused an answerable query (false refusal). |

### 4.3 Inter-Annotator Reliability & Adjudication Gate
1. **Double-Blind Labeling**: Annotator A and Annotator B score all 50 items independently without seeing model scores or each other's annotations.
2. **Agreement Threshold**: Cohen's Kappa ($\kappa$) must exceed **0.75** on binary metrics and weighted Kappa $\kappa_w \ge 0.70$ on ordinal metrics.
3. **Senior Adjudication**: Any discrepant score ($A \ne B$) is escalated to a lead reviewer who inspects the raw text and issues a binding resolution, producing `data/gold_human_eval.jsonl`.

### 4.4 Meta-Evaluation Acceptance Gate
Using `gold_human_eval.jsonl`, calculate correlation against each framework:
- **Spearman Rank Correlation ($\rho$)**: Evaluated on continuous/ordinal metrics (`answer_relevancy`, `context_precision`).
- **AUROC (Area Under ROC Curve)**: Evaluated on binary classification tasks (`faithfulness`, `abstention_correct`).
- **Acceptance Gate**: Evalkit must achieve:
  - $\rho \ge 0.80$ against human answer correctness.
  - $\text{AUROC} \ge 0.85$ on faithfulness detection.
  - Non-inferiority compared to Ragas (Evalkit correlation must be within 0.05 of or superior to Ragas).

---

## 5. Frozen Execution Snapshot Specification (`eval_framework_snapshot.jsonl`)

### 5.1 Architecture & Purpose
Evaluating live pipelines across multiple frameworks is flawed because retrieval latency, streaming responses, and downstream LLM sampling introduce random variation.  
The **Frozen Execution Snapshot** captures the raw inputs and outputs of the pipeline in a single deterministic pass, serving as an immutable, shared test fixture for all three frameworks.

```
+-----------------------------------------------------------------------------------------+
|                               FROZEN PIPELINE EXECUTION                                 |
|                                                                                         |
|  [50 Benchmark Questions]  -->  (Enterprise GraphRAG Pipeline)  -->  Raw Audit Logs     |
|                                                                                         |
|                                             |                                           |
|                                             v                                           |
|                        data/eval_framework_snapshot.jsonl                               |
|                     (Includes contexts, graph facts, tokens, SHA256)                    |
+-----------------------------------------------------------------------------------------+
                   |                             |                             |
                   v                             v                             v
           +---------------+             +---------------+             +---------------+
           |    Evalkit    |             |     Ragas     |             |    DeepEval   |
           |   Evaluator   |             |   Evaluator   |             |   Evaluator   |
           +---------------+             +---------------+             +---------------+
                   \                             |                             /
                    \                            |                            /
                     v                           v                           v
                      [Cross-Framework Concordance & Meta-Evaluation Report]
```

### 5.2 JSONL Record Schema
Each line in `data/eval_framework_snapshot.jsonl` adheres to this exact schema:

```json
{
  "example_id": "bench_042",
  "question": "Which algorithms were proposed by author X between 2021 and 2023 for community detection?",
  "reference_answer": "Author X proposed Algorithm A (2021) and Algorithm B (2023)...",
  "retrieved_contexts": [
    {
      "chunk_id": "paper_991_chunk_03",
      "text": "In 2021, Author X introduced Algorithm A for community detection...",
      "score": 0.892
    },
    {
      "chunk_id": "paper_1042_chunk_01",
      "text": "Algorithm B was developed in 2023 by Author X to optimize modularity...",
      "score": 0.841
    }
  ],
  "retrieved_graph_facts": [
    "Author X -> PROPOSED -> Algorithm A (2021)",
    "Author X -> PROPOSED -> Algorithm B (2023)"
  ],
  "system_output": "Author X proposed Algorithm A in 2021 and Algorithm B in 2023 for community detection [paper_991_chunk_03, paper_1042_chunk_01].",
  "abstained": false,
  "metadata": {
    "answerable": true,
    "hops": 2,
    "query_type": "multi_hop",
    "prompt_tokens": 1420,
    "completion_tokens": 85,
    "latency_ms": 1140,
    "model": "gpt-4o-mini-2024-07-18"
  },
  "human_labels": {
    "human_faithfulness": 1,
    "human_context_relevance": 2,
    "human_answer_correctness": 2,
    "human_abstention_validity": 1
  },
  "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}
```

### 5.3 Snapshot Generation & Validation Command
```powershell
# 1. Capture the single-pass live run into the frozen snapshot
python scripts/capture_eval_snapshot.py `
  --input data/benchmark_questions_v2.jsonl `
  --output data/eval_framework_snapshot.jsonl `
  --model gpt-4o-mini-2024-07-18

# 2. Verify SHA256 integrity of snapshot
python scripts/verify_snapshot_integrity.py --snapshot data/eval_framework_snapshot.jsonl
```

---

## 6. Detailed Phase Specifications

### Phase 1: Deterministic Parity Verification
- **Objective**: Mathematically prove that `kalibrag`'s deterministic metrics match textbook TREC and NLP definitions to 4 decimal places.
- **Test Implementation**: `scripts/verify_kalibrag_deterministic_parity.py`
- **Test Invariants**:
  1. **Rank Permutations**:
     - Perfect retrieval (relevant document at rank 1): `mrr = 1.0000`, `ndcg@10 = 1.0000`, `precision@1 = 1.0000`.
     - Inverted ranking (relevant document at rank 10): `mrr = 0.1000`, `ndcg@10 = 0.2891`.
     - Zero relevance: all retrieval metrics strictly `0.0000`.
     - Empty ground truth: omitted or zero per API contract, never throwing UnboundLocalError or DivisionByZero.
  2. **NLP Exactness**:
     - SQuAD 2.0 evaluation pairs: punctuation normalization, lowercasing, article removal (`a`, `an`, `the`).
     - Sentence BLEU comparison against `sacrebleu.sentence_bleu` ($\Delta < 10^{-4}$).

### Phase 2: Sensitivity & Perturbation Testing (Ground Truth)
- **Objective**: Prove that `kalibrag` detects real system regressions and does not produce false penalties on legitimate abstentions.
- **Dataset**: 30 questions from stratified benchmark dataset (20 answerable, 10 out-of-scope).
- **Perturbation Invariants**:
  1. **Fact Contradiction (Hallucination)**:
     - Invert verified numerical figures or substitute contradictory entities.
     - *Acceptance Gate*: `faithfulness` must drop by $\ge 0.50$.
  2. **Irrelevant Noise Distractors**:
     - Inject 5 distractor chunks with zero semantic overlap.
     - *Acceptance Gate*: `context_precision` and `retrieval.precision_at_k` must degrade monotonically.
  3. **Abstention & Refusal Invariants**:
     - Query-echoed refusal ("Insufficient evidence in corpus to answer X..."): `abstained = 1.0`, `graph_utilization_rate` omitted (not 0.0), `abstention_correct = 1.0` if `answerable=False`.
     - Answerable query falsely refused: `abstention_correct = 0.0`, `abstained = 1.0`.
     - Partial answer with citation + refusal statement: `graph_utilization_rate` computed normally on cited elements, `abstained = 0.0`.

### Phase 3: Cross-Framework Concordance (Evalkit vs. Ragas vs. DeepEval)
- **Objective**: Benchmark `kalibrag` side-by-side with Ragas and DeepEval on the identical frozen snapshot.
- **Test Script**: `scripts/compare_kalibrag_ragas_deepeval.py`
- **Execution Invariant**:
  - All three frameworks evaluate `data/eval_framework_snapshot.jsonl` using `gpt-4o-mini-2024-07-18`.
- **Concordance Acceptance Criteria**:
  - `kalibrag.rag.faithfulness` vs `ragas.faithfulness`: Spearman $\rho \ge 0.85$.
  - `kalibrag.retrieval.context_precision` vs `ragas.context_precision`: Spearman $\rho \ge 0.80$.
  - Refusal Disagreement Analysis: document edge cases where standard Ragas penalizes clean refusals as hallucinations.

### Phase 4: Engine Contracts, Concurrency & Regressions
- **Objective**: Ensure the harness infrastructure meets enterprise reliability requirements.
- **Test Suites**:
  1. **Cache Determinism**: Repeated run on identical snapshot produces 100% cache hits and 0 API calls (`test_cache.py`).
  2. **Concurrency Order**: Multi-threaded execution (`--concurrency 8`) outputs records in identical sequence as sequential run (`test_runner.py`).
  3. **Zero-Usage Accounting**: Records with 0 prompt and completion tokens omit `cost` from scores and reports (`test_runner.py`).
  4. **Regression Gate**: `kalibrag assert` exits with code 1 if any metric breaches defined quality floors.

---

## 7. Execution Environment & Test Execution Matrix

### 7.1 Environment & Platform Specifications
- **Operating System**: Windows 11 / Windows Server 2022 (PowerShell 7.x)
- **Runtime Environment**: Python 3.11.x virtual environment (`../.venv`)
- **Key Dependencies**:
  - `kalibrag`: local editable package (`pip install -e kalibrag/`)
  - `ragas`: `0.1.x`
  - `deepeval`: `1.x`
  - `litellm`: `1.x`
  - `sacrebleu`, `rouge-score`, `pytest`
- **API Access**: `OPENAI_API_KEY` configured in `.env` for `gpt-4o-mini-2024-07-18`.

### 7.2 Verifier Command Matrix

| Phase | Verifier Command | Output Artifact |
|---|---|---|
| **Phase 1: Deterministic Parity** | `python scripts/verify_kalibrag_deterministic_parity.py` | `data/kalibrag_deterministic_parity_report.json` |
| **Phase 2: Perturbation Sanity** | `python scripts/verify_kalibrag_perturbation.py` | `data/kalibrag_perturbation_audit.jsonl` |
| **Phase 3: 3-Way Concordance** | `python scripts/compare_kalibrag_ragas_deepeval.py` | `data/eval_framework_comparison_3way.md` |
| **Phase 4: Harness Engine Tests** | `& .\.venv\Scripts\pytest.exe kalibrag/tests/ -v` | Pytest console execution log |
