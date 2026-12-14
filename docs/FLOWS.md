# FLOWS.md — Evaluation & Verification Flows

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Evaluation & Disk Caching Pipeline (`Runner`)

```mermaid
sequenceDiagram
    autonumber
    participant Caller as "Python SDK / kalibrag CLI"
    participant Runner as "Runner (run / arun)"
    participant Adapter as "BaseAdapter (static / http / callable)"
    participant Eval as "BaseEvaluator (rag / graph / retrieval)"
    participant Cache as "CachingJudgeBackend (FileCache v2)"
    participant Limiter as "TokenBucketRateLimiter"
    participant Judge as "LiteLLMJudge / EnsembleJudge"

    Caller->>Runner: "run() or await arun()"
    loop "For each EvalExample (bounded by max_concurrency)"
        Runner->>Adapter: "run() or await agenerate()"
        Adapter-->>Runner: "AdapterResponse(output, context, latency_ms)"
        Runner->>Eval: "evaluate() or await aevaluate()"
        Eval->>Cache: "Lookup (backend, model, prompt_sha256)"
        alt "Cache Hit"
            Cache-->>Eval: "(score, proof) [0 extra judge tokens]"
        else "Cache Miss"
            Cache->>Limiter: "acquire() / await aacquire()"
            Limiter-->>Cache: "Permitted"
            Cache->>Judge: "score_with_proof() / await ascore_with_proof()"
            Judge-->>Cache: "(score, proof, judge_usage)"
            Cache->>Cache: "Atomic JSON write to .kalibrag/cache/"
            Cache-->>Eval: "(score, proof, judge_usage)"
        end
        Eval-->>Runner: "scores + diagnostics + hallucination_spans"
    end
    Runner-->>Caller: "EvalResult (aggregate, per_example, error_rate, judge_usage)"
```

---

## 2. Structured Claim-Proof Salvage & Decision-Mode Flow (`LiteLLMJudge`)

```mermaid
flowchart TD
    Raw["Raw LLM Assistant Content"] --> Strip["Strip think blocks and markdown fences"]
    Strip --> Tier1{"Valid Strict JSON?"}
    Tier1 -- "Yes" --> Extract["Extract claims array (SUPPORTED, CONTRADICTED, UNGROUNDED)"]
    Tier1 -- "No" --> Tier2{"Truncated JSON with >= 1 Complete Claim Object?"}
    Tier2 -- "Yes" --> Salvage["Salvage complete claim objects (_salvage_truncated_claims)"]
    Salvage --> Extract
    Tier2 -- "No" --> Tier3{"Explicit Numeric Score JSON or Labeled Scalar?"}
    Tier3 -- "Yes" --> ScalarFallback["Parse scalar score (_parse_score)"]
    Tier3 -- "No" --> RaiseErr["Fail closed (ValueError; never guess from prose)"]
    Extract --> Abstention["Check CONTRADICTED first; filter non-hedged meta-abstentions"]
    Abstention --> Mode{"faithfulness_mode"}
    Mode -- "strict" --> Strict["Strict Rule (0.45x ungrounded, 0.25x contradicted)"]
    Mode -- "penalized" --> Penalized["Linear Penalty max(0, (S - alpha*(U+K))/N)"]
    Mode -- "proportional" --> Prop["Proportional Ratio (S / N)"]
    Strict --> Spans["resolve_hallucination_spans() -> char offsets"]
    Penalized --> Spans
    Prop --> Spans
```

---

## 3. Zero-Token Config Validation (`kalibrag validate`)

```mermaid
flowchart LR
    CLI["kalibrag validate --config config.yaml"] --> LoadYAML["EvalConfig.from_yaml + relative path check"]
    LoadYAML --> ValidatePydantic["EvalConfig.model_validate()"]
    ValidatePydantic --> LoadDS["load_dataset(config.dataset)"]
    LoadDS --> ResolvePlugins["Resolve adapter, tracks, judge_backend, reporter"]
    ResolvePlugins -- "All valid" --> Exit0["Print summary & exit 0 (0 LLM calls)"]
    ResolvePlugins -- "Invalid config / missing file" --> Exit2["Print Config error & exit 2"]
```

---

## 4. Threshold Gate & Offline Regression Diff (`kalibrag assert` / `kalibrag diff`)

```mermaid
sequenceDiagram
    autonumber
    participant CI as "Developer / CI Script"
    participant CLI as "kalibrag assert / diff"
    participant Store as "RunStore (.kalibrag/runs)"
    participant Regr as "detect_regressions()"

    CI->>CLI: "kalibrag diff baseline candidate"
    CLI->>Store: "load('baseline') & load('candidate')"
    Store-->>CLI: "aggregate scores + per_example rows"
    CLI->>Regr: "Compare with direction-aware rules"
    Regr-->>CLI: "Regressions list (unit error rates/latency/cost lower-is-better)"
    CLI-->>CI: "Metric delta table + regressions summary"
```

---

## 5. Cross-Framework Shadow Comparison Flow (`kalibrag compare --dataset`)

```mermaid
flowchart LR
    DS["Dataset (.jsonl with outputs + optional ground_truth_label)"] --> Norm["build_normalized_context(graph_evidence='none')"]
    Norm --> Frameworks["kalibrag + zero_shot + optional deepeval v2 / ragas / trulens / ragchecker"]
    Frameworks --> Stats["_compute_framework_stats() (Coverage, ITT Acc, Complete Acc, ROC-AUC, ECE, Brier, failures)"]
    Frameworks --> Pairwise["_compute_pairwise_comparisons() (Matched Pearson r, Spearman rho, Agreement, Kappa, McNemar p)"]
    Stats & Pairwise --> Out["ComparisonResult (to_markdown / to_dict / to_dataframe / --output)"]
```
