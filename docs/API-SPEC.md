# API-SPEC.md — KalibRAG REST Service Contract (`/api/v1`)

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Conventions, Auth, & Headers

- **Base Path**: `/api/v1`
- **Authentication**: `Authorization: Bearer krg_<prefix>_<secret>` (or `KALIBRAG_BOOTSTRAP_API_KEY` for initial project/key creation when `api_keys` is empty or bootstrap is enabled).
- **Optional Per-Request BYOK Headers**:
  - `X-Judge-Api-Key`: Ephemeral LLM provider key used only in memory for that evaluation request.
  - `X-Judge-Api-Base`: Optional OpenAI-compatible/LiteLLM endpoint override.
- **Standard Error Envelope**:
  ```json
  {
    "error": {
      "code": "VALIDATION_ERROR",
      "message": "Human-readable explanation",
      "details": {}
    }
  }
  ```

---

## 2. Endpoint Inventory

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/health` | Public | Liveness & DB connectivity (`{"status": "ok", "version": "0.3.1", "database": "ok"}`). |
| `GET` | `/api/v1/meta/tracks` | Bearer | List available built-in tracks, adapters, judge backends, and scoring modes. |
| `POST` | `/api/v1/projects` | Bootstrap / Bearer | Create a project and return its initial `project_id`. |
| `GET` | `/api/v1/projects` | Bearer | List projects accessible to the caller's token. |
| `POST` | `/api/v1/projects/{project_id}/api-keys` | Bearer | Mint a new `krg_...` API key (raw secret returned once). |
| `GET` | `/api/v1/projects/{project_id}/api-keys` | Bearer | List API keys (`id`, `name`, `key_prefix`, `created_at`, `revoked_at`). |
| `DELETE` | `/api/v1/projects/{project_id}/api-keys/{key_id}` | Bearer | Revoke an API key. |
| `POST` | `/api/v1/projects/{project_id}/credentials` | Bearer | Store an encrypted BYOK judge credential (`label`, `provider`, `api_base`, `api_key`). |
| `GET` | `/api/v1/projects/{project_id}/credentials` | Bearer | List saved credentials (masked key status only, never plaintext). |
| `DELETE` | `/api/v1/projects/{project_id}/credentials/{cred_id}` | Bearer | Delete a stored credential. |
| `POST` | `/api/v1/datasets` | Bearer | Create a dataset from JSON `examples` array or multipart `.jsonl`/`.json` upload. |
| `GET` | `/api/v1/datasets` | Bearer | List project datasets (paginated). |
| `GET` | `/api/v1/datasets/{dataset_id}` | Bearer | Fetch dataset metadata and preview examples (`limit`, `offset`). |
| `DELETE` | `/api/v1/datasets/{dataset_id}` | Bearer | Delete dataset (fails `409` if referenced unless `?force=true`). |
| `POST` | `/api/v1/runs` | Bearer | Launch evaluation (`mode: "async" | "sync"`); supports `dataset_id` or inline `examples`. |
| `GET` | `/api/v1/runs` | Bearer | List evaluation runs (`status`, `track`, `dataset_id`, `limit`, `offset`). |
| `GET` | `/api/v1/runs/{run_id}` | Bearer | Get run summary, `aggregate_scores`, `threshold_results`, `judge_usage`, error counts. |
| `GET` | `/api/v1/runs/{run_id}/items` | Bearer | Paginated per-example rows (`scores`, `metadata`, `claims`, `hallucination_spans`, `error`). |
| `POST` | `/api/v1/runs/{run_id}/cancel` | Bearer | Cancel a `queued` or `running` evaluation job. |
| `POST` | `/api/v1/runs/diff` | Bearer | Direction-aware regression comparison between `baseline_run_id` and `candidate_run_id`. |

---

## 3. Core Request & Response Contracts

### 3.1 Launch Evaluation (`POST /api/v1/runs`)
```json
{
  "project_id": "proj-uuid",
  "dataset_id": "ds-uuid",
  "mode": "async",
  "track": ["rag", "retrieval"],
  "metrics": [],
  "adapter": "static",
  "adapter_config": {},
  "judge_backend": "litellm",
  "judge_model": "gpt-4o-mini",
  "credential_id": null,
  "faithfulness_mode": "strict",
  "hallucination_penalty": 0.5,
  "max_concurrency": 4,
  "requests_per_minute": 60,
  "max_error_rate": 0.0,
  "use_db_cache": true,
  "thresholds": [
    { "metric": "rag.faithfulness", "min": 0.80, "worst_case_min": 0.40 }
  ],
  "webhook_url": null
}
```
- **Response (`202 Accepted` for `async`, `200 OK` for `sync`)**:
  ```json
  {
    "run_id": "run-uuid",
    "project_id": "proj-uuid",
    "status": "queued",
    "total_examples": 25,
    "completed_examples": 0,
    "error_count": 0,
    "error_rate": 0.0,
    "aggregate_scores": {},
    "threshold_results": [],
    "judge_usage": null,
    "created_at": "2026-12-13T16:30:00Z"
  }
  ```

### 3.2 Regression Diff (`POST /api/v1/runs/diff`)
```json
{
  "project_id": "proj-uuid",
  "baseline_run_id": "run-base-uuid",
  "candidate_run_id": "run-cand-uuid",
  "regression_threshold": 0.05
}
```
- **Response (`200 OK`)**:
  ```json
  {
    "passed": true,
    "baseline_run_id": "run-base-uuid",
    "candidate_run_id": "run-cand-uuid",
    "regression_threshold": 0.05,
    "regressions": [],
    "deltas": {
      "rag.faithfulness": {
        "baseline": 0.84,
        "candidate": 0.89,
        "delta": 0.05,
        "direction": "higher_is_better",
        "regressed": false
      }
    }
  }
  ```
