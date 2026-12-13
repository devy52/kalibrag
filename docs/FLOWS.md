# FLOWS.md — End-to-End Execution & Service Flows

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Core Evaluation & Caching Pipeline (`Runner`)

```mermaid
sequenceDiagram
    autonumber
    participant Caller as "CLI / SDK / ServiceJobRunner"
    participant Runner as "Runner (run / arun)"
    participant Adapter as "BaseAdapter (static / http / callable)"
    participant Eval as "BaseEvaluator (rag / graph / retrieval)"
    participant Cache as "FileCache / DatabaseJudgeCache"
    participant Limiter as "TokenBucketRateLimiter"
    participant Judge as "LiteLLMJudge / EnsembleJudge"

    Caller->>Runner: "run() or await arun()"
    loop "For each EvalExample (bounded by max_concurrency)"
        Runner->>Adapter: "agenerate(input, metadata)"
        Adapter-->>Runner: "AdapterResponse(output, context, latency_ms)"
        Runner->>Eval: "aevaluate(input, output, ref, context, metadata)"
        Eval->>Cache: "Lookup (backend, model, prompt_sha256)"
        alt "Cache Hit"
            Cache-->>Eval: "(score, proof) [0 new judge tokens]"
        else "Cache Miss"
            Cache->>Limiter: "await aacquire(tokens)"
            Limiter-->>Cache: "Permitted"
            Cache->>Judge: "await ascore_with_proof(prompt)"
            Judge-->>Cache: "(score, proof, judge_usage)"
            Cache->>Cache: "Persist score & proof"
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

## 3. Service Async Evaluation Lifecycle (`POST /api/v1/runs`)

```mermaid
stateDiagram-v2
    [*] --> queued: "POST /api/v1/runs (mode=async)"
    queued --> running: "Worker acquires semaphore"
    queued --> cancelled: "POST /runs/{id}/cancel"
    running --> completed: "error_rate <= max_error_rate AND all thresholds pass"
    running --> gate_failed: "error_rate > max_error_rate OR threshold check fails"
    running --> failed: "Unhandled error OR server restart recovery"
    running --> cancelled: "Task cancelled via API"
    completed --> [*]
    gate_failed --> [*]
    failed --> [*]
    cancelled --> [*]
```

---

## 4. BYOK Judge Credential Resolution & Redaction

```mermaid
flowchart LR
    Req["POST /api/v1/runs + Headers"] --> Hdr{"X-Judge-Api-Key present?"}
    Hdr -- "Yes" --> MemKey["Use per-request key (memory only)"]
    Hdr -- "No" --> CredId{"credential_id specified?"}
    CredId -- "Yes" --> DecDB["Decrypt project judge_credentials row via KALIBRAG_SECRET_KEY"]
    CredId -- "No" --> EnvFallback["Fallback to server env (OPENAI_API_KEY, etc.)"]
    MemKey --> Redact["Strip sensitive keys before saving eval_runs.config_json"]
    DecDB --> Redact
    EnvFallback --> Redact
    Redact --> Exec["Inject ephemeral key into in-memory EvalConfig.judge_config copy"]
    Exec --> Runner["Runner.arun() -> LiteLLMJudge"]
```

---

## 5. CI/CD Regression Diff & Threshold Gate (`POST /api/v1/runs/diff`)

```mermaid
sequenceDiagram
    autonumber
    participant CI as "CI Pipeline / UI"
    participant API as "FastAPI /api/v1/runs/diff"
    participant DB as "SQLAlchemy Store"
    participant Reg as "kalibrag.core.regression.detect_regressions"

    CI->>API: "POST {baseline_run_id, candidate_run_id, regression_threshold}"
    API->>DB: "Load both eval_runs (verify project ownership)"
    DB-->>API: "baseline.aggregate_scores, candidate.aggregate_scores"
    API->>Reg: "detect_regressions(baseline_scores, candidate_scores, threshold)"
    Reg-->>API: "Direction-aware deltas (unit rates/latency/cost lower-is-better)"
    API-->>CI: "200 OK {passed, regressions, improvements, per_metric_deltas}"
```
