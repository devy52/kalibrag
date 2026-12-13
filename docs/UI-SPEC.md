# UI-SPEC.md — KalibRAG Dashboard Specification (`web/`)

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [API-SPEC](API-SPEC.md) | [UI-SPEC](UI-SPEC.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

## 1. Tech Stack & Layout Shell

- **Stack**: React 19 + TypeScript + Vite + Tailwind CSS + Lucide icons (`web/`).
- **Authentication State**: On first load (or `401`), display a clean API-Key connection modal accepting a `krg_...` (or bootstrap) token stored only in browser `sessionStorage` (never persisted in source code or `localStorage` plaintext if cleared on tab close).
- **Navigation Shell**: Left sidebar (`Overview`, `Runs`, `Compare / Diff`, `Datasets`, `Playground`, `Settings`) + top bar showing active Project selector, API health badge, and quick `New Evaluation` button.

---

## 2. Views & Interactive Contracts

### 2.1 Overview Dashboard (`/`)
- **KPI Cards**: Total Runs, Gate Pass Rate (`%`), Mean Faithfulness, Aggregate Judge Token Spend (`total_tokens` + `cost_usd` + `unpriced_calls` badge).
- **Recent Runs & Failed Gates Table**: Clickable rows opening Run Detail; color-coded status pills (`queued`, `running`, `completed`, `gate_failed`, `failed`, `cancelled`).

### 2.2 Runs Explorer (`/runs`)
- Filters: status, track, dataset, judge model.
- Auto-polls every `2s` while any visible run is `queued` or `running`, displaying `completed_examples / total_examples` progress bars and a `Cancel` action.

### 2.3 Run Detail & Claim-Proof Inspector (`/runs/:runId`)
- **Run Header**: Status badge, error rate gate indicator (`error_count / total_examples` vs. `max_error_rate`), threshold gate pills (`PASS` / `FAIL` with actual vs. bound), and `judge_usage` summary.
- **Per-Example Table**: Searchable/filterable by `All | Failed | Errored | Hallucinated`.
- **Expandable Example Inspector Drawer**:
  - **Retrieved Context**: Numbered collapsible context chunks.
  - **Generated Output with Highlighted Spans**: Inline highlighting of `metadata.predicted_spans` / `hallucination_spans` (`[start, end]` character offsets).
  - **Claim-Proof Table**: Each atomic claim with badge (`SUPPORTED` green, `UNGROUNDED` amber, `CONTRADICTED` red), verbatim `evidence_quote`, and judge reasoning.
  - **Diagnostics & Row Usage**: Failure-mode classification (`healthy`, `intrinsic_hallucination`, `extrinsic_hallucination`, `retrieval_failure`), row latency (`latency_ms`), and row `judge_usage`.

### 2.4 Compare / Regression Diff (`/compare`)
- Select `Baseline Run` and `Candidate Run` + `regression_threshold` (`0.05` default).
- Displays overall gate verdict (`PASS` / `REGRESSED`), per-metric delta cards respecting directionality (e.g., `+latency_ms` or `+hallucination_rate` turns red; `+faithfulness` turns green), and a filterable table of regressed examples.

### 2.5 Datasets & Run Playground (`/datasets`, `/playground`)
- **Datasets**: Drag-and-drop `.jsonl` / `.json` uploader, inline JSON editor, row count + schema validation preview.
- **Playground**: Pick dataset (or paste 1–5 ad-hoc examples), select track(s), adapter (`static` or `http` URL), judge model, `faithfulness_mode`, thresholds, and optional one-time BYOK `X-Judge-Api-Key` (never saved), then run `sync` or `async` and jump straight to the Run Detail view.

### 2.6 Project Settings (`/settings`)
- **Service API Keys**: Create new `krg_...` key (one-time copy modal), view active prefixes, revoke keys.
- **Project BYOK Judge Credentials**: Add/delete saved provider credentials (`label`, `provider`, `api_base`, `api_key` masked after save).
