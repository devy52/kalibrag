# GUARDRAILS.md — Service Security & Operational Guardrails

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Remote Code Execution (RCE) Prevention

- **Rule**: HTTP API requests (`POST /api/v1/runs`) MUST reject `adapter: "callable"` and arbitrary dotted `module:Class` strings in `adapter`, `track`, or `judge_backend` by default (`KALIBRAG_ALLOW_DYNAMIC_IMPORTS=false`).
- **Allowed Built-ins over HTTP**:
  - `adapter`: `"static"`, `"http"`
  - `track`: `"rag"`, `"graph"`, `"retrieval"`, `"text_similarity"`, `"generic"`, `"ragas"`
  - `judge_backend`: `"litellm"`, `"dummy"`, `"ensemble"`
- Arbitrary Python callable/custom plugin loading remains supported in the trusted local CLI/Python SDK (`kalibrag run`, `kalibrag.evaluate()`).

---

## 2. Server-Side Request Forgery (SSRF) Guard on `HttpAdapter`

- **Rule**: Before executing an `http` adapter over the service API (or firing a `webhook_url`), `ssrf.validate_external_url(url)` MUST:
  1. Require `http://` or `https://` scheme.
  2. Resolve DNS hostnames (`socket.getaddrinfo`) and inspect every resolved IP address.
  3. Reject loopback (`127.0.0.0/8`, `::1`), link-local / cloud metadata (`169.254.0.0/16`, `fe80::/10`), private RFC1918/ULA (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `fc00::/7`), and unspecified/multicast ranges.
- **Local Dev Override**: Setting `KALIBRAG_ALLOW_PRIVATE_ADAPTER_URLS=true` permits `localhost` / LAN RAG endpoints during local development (`kalibrag serve`), defaulting to `false` for multi-tenant deployments.

---

## 3. Secret & Credential Hygiene

- **Zero Plaintext Persistence**: `api_key`, `authorization`, `headers`, `extra_headers`, and `token` MUST be scrubbed from `eval_runs.config_json`, exception messages, and server logs.
- **Fail-Closed Encryption**: Saving project BYOK keys (`POST /api/v1/projects/{id}/credentials`) requires `KALIBRAG_SECRET_KEY`; if missing, return `503 SERVICE_UNAVAILABLE` rather than storing plaintext.
- **Prompt Privacy**: `cache_store_prompts` MUST default to `False` (`SHA-256` key only) in `DatabaseJudgeCache` and `FileCache`.

---

## 4. Resource & Reliability Fences

- **Fail-Closed Error Rate**: Service runs inherit `max_error_rate: 0.0` when omitted; any example failure marks the run `gate_failed`.
- **Bounded Workload**:
  - `KALIBRAG_MAX_UPLOAD_BYTES` default `10 MB` (`5,000` examples max per dataset).
  - `KALIBRAG_MAX_CONCURRENT_RUNS` default `4`; per-run `max_concurrency` clamped to `1..32`.
  - Sync mode (`mode: "sync"`) bounded to `<= 100` examples; larger datasets require `mode: "async"`.
