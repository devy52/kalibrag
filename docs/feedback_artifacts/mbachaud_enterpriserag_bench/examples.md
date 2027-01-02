# Example cases from the KalibRAG 0.7.0 run

Metric: `answer_correctness`. Judge: `qwen3.5:9b` in Ollama, thinking off, temperature 0. Answers by Claude Sonnet, our grades by Claude Opus with the benchmark's rules. No human graded these.

The questions and references come from [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), Copyright (c) 2026 DanswerAI, Inc., [MIT License](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/blob/main/LICENSE). Its company, people and tickets are made up.

## Right answer scored 0

### erb_434 (setup 1, benchmark id `qst_0435`)

KalibRAG: **0.0**. Our grade: **right**. The dates and the count match the reference. The judge objects to one week being Yellow, which the reference does not mention.

**Question**

> How many weekly status updates for Project Orion marked the project as 'At Risk'?

**Reference**

> Three weekly status updates for Project Orion marked the project as "At Risk" (2026-01-16, 2026-01-23, and 2026-02-06).

**Answer**

> **Three** of the six weekly updates in these search results marked Project Orion as "At Risk":
>
> | Date | RAG |
> |---|---|
> | 2026-01-16 | Red |
> | 2026-01-23 | Red |
> | 2026-02-06 | Yellow |
>
> The other three (2026-01-09, 01-30 and 02-13) were "On Track" (Green).
>
> The count covers only the updates from 2026-01-09 to 2026-02-13. The documents don't show whether there are earlier or later ones.

**Judge's reasoning**

> The generated answer contains a factual contradiction with the ground truth. While it correctly identifies the count (3) and the dates for the 'At Risk' updates, it incorrectly labels the status for 2026-02-06 as 'Yellow' in the table, whereas the ground truth and the context of 'At Risk' implies a negative status (Red). Furthermore, the generated answer claims the other three updates were 'On Track' (Green), which is consistent, but the specific error in the table row for the 'At Risk' date makes the data representation inaccurate compared to the reference.

**Our grader's reason**

> The candidate gives the same count of three At Risk updates with the same dates as the gold answer, and its extra context does not conflict.

### erb_458 (setup 2, benchmark id `qst_0459`)

KalibRAG: **0.0**. Our grade: **right**. The deadline matches. The judge says March 5, 2026 is a Friday, but it is a Thursday, as the answer says.

**Question**

> What was the deadline and time zone for paying into the office fantasy football playoff pickem?

**Reference**

> The payment deadline was set for 2026-03-05 at 17:00 UTC.

**Answer**

> The payment deadline was **2026-03-05 at 17:00 UTC**, as set by DeployBot in the #sports thread.
>
> Ava Chen's final checklist in the same thread says "pay by Fri 5pm", with no time zone. These don't quite match, because March 5, 2026 is a Thursday.

**Judge's reasoning**

> The generated answer contains a factual error regarding the day of the week. It states that March 5, 2026, is a Thursday, but March 5, 2026, is actually a Friday. This contradicts the ground truth's implied timeline and introduces a hallucination about the calendar date, making the answer factually incorrect despite matching the specific time and date numbers.

**Our grader's reason**

> The candidate states the same deadline and time zone (2026-03-05 at 17:00 UTC) as the gold answer, and its note about a conflicting checklist message is added context that does not change the answer.

## Half answers that pass a 0.5 cut

### erb_300 (setup 1, benchmark id `qst_0301`)

KalibRAG: **0.5**. Our grade: **wrong**. One of two parts answered. The two thresholds are missing.

**Question**

> During the 2025-02-10 capacity incident, what two thresholds should trigger noisy-tenant detection in the runbook update, and how long were SLA targets breached?

**Reference**

> The runbook should flag a noisy tenant when eviction_rate exceeds 0.5% and 99.9th-percentile latency rises to more than 2× baseline. SLA targets were breached for about 45 minutes.

**Answer**

> **SLA breach duration:** production SLA targets were breached for **about 45 minutes** during the 2025-02-10 incident (ENG-847213, "Reservation governor rationalization and noisy-tenant surge remediation").
>
> **Detection thresholds:** the documents provided don't give them. The visible part of ENG-847213 has an action to update runbooks with noisy-neighbor detection and soft-quarantine steps (owner: SRE), but it states no thresholds. Parts of the ticket are cut off, so the full ticket or the updated runbook is the place to check.

**Judge's reasoning**

> The generated answer correctly identifies the SLA breach duration (45 minutes), matching the ground truth. However, it fails to provide the specific detection thresholds (eviction_rate > 0.5% and 99.9th-percentile latency > 2× baseline), instead claiming the information is missing. Since the ground truth explicitly states these thresholds, the answer is partially correct but incomplete regarding the second part of the question.

**Our grader's reason**

> The candidate correctly gives the ~45 minute SLA breach but fails to provide the two noisy-tenant detection thresholds, a core part of the query.

### erb_402 (setup 1, benchmark id `qst_0403`)

KalibRAG: **0.5**. Our grade: **wrong**. One of two parts answered. The cadence and TTL are missing.

**Question**

> In the March 2026 fix for Hosted API issues where SSE streams were truncated/partial behind corporate proxies (e.g., NGINX/Envoy idle timeouts), what resume identifier format did we choose for Last-Event-ID-style reconnects, and per our 2026 partial-result checkpointing/resume standard what are the default checkpoint emission cadence and checkpoint TTL?

**Reference**

> We chose a Last-Event-ID resume identifier that is a base64-encoded string of the form v1:{stream_id}:{flush_offset}:{crc8}. The 2026 checkpointing/resume standard defaults to emitting checkpoints every 512 tokens or 10 seconds (whichever comes first) and a checkpoint TTL of 86400 seconds (24 hours).

**Answer**

> **Resume identifier format (ENG-4829, "Graceful SSE resume and partial-output handling for Hosted API disconnects"):** `v1:{stream_id}:{flush_offset}:{crc8}`, base64-encoded to keep headers compact. It's attached to each SSE event as `resume_id`, and the endpoint accepts it via `Last-Event-ID`.
>
> **Default checkpoint cadence and TTL under the 2026 standard: not found.** None of the documents is, or quotes, a partial-result checkpointing/resume standard. Two 2026 tickets give their own values, both marked In Progress, and they conflict, so don't treat either as the standard:
>
> | Ticket | Cadence | TTL |
> |---|---|---|
> | ENG-827193 (Feb–Mar 2026, SSE interrupt detection) | Soft-checkpoint every 8s for streams over 3s of generation | 48h (per-session Redis hash) |
> | ENG-32785 (Mar 2026, heartbeat session reconciliation) | Not shown in the excerpt (the 25s figure is the heartbeat interval) | 120s by default |
>
> To settle the defaults, you'd need the standard itself.

**Judge's reasoning**

> The generated answer correctly identifies the resume identifier format (`v1:{stream_id}:{flush_offset}:{crc8}`) matching the ground truth. However, it fails to provide the correct default checkpoint cadence and TTL, instead claiming the information is 'not found' and citing conflicting, non-standard ticket values. Since the prompt asks for specific default values which are explicitly defined in the reference, the answer is partially correct but ultimately fails the second part of the query.

**Our grader's reason**

> The candidate gives the correct resume identifier format but says the standard's default checkpoint cadence and TTL were not found, omitting the core values of 512 tokens/10 seconds and 86400 seconds.

### erb_404 (setup 3, benchmark id `qst_0405`)

KalibRAG: **0.5**. Our grade: **wrong**. One of two parts answered. The required fields are missing.

**Question**

> For the hosted API rollout in late June 2026 that introduced the Cost-Fallback policy engine and Telemetry Normalization v1, what HTTP response header was added for downstream billing/webhook consumers to understand the fallback reason, and which fields are required in the standardized per-fallback telemetry event envelope used for cost reconciliation?

**Reference**

> The added HTTP response header was x-redwood-fallback-reason. The required fields in the standardized per-fallback telemetry event envelope are request_id, tenant_id, route_id, original_variant, fallback_variant, reason_code, prefetch_hit, tokens_consumed_estimate, kv_cache_eviction_flag, and timestamp.

**Answer**

> **Header:** `x-redwood-fallback-reason` (Hosted Inference: Cost-Fallback & Telemetry Normalization 1.2 release notes, 2026-06-30).
>
> - Customers using legacy billing callbacks should update their webhook consumers to accept it.
> - The migration steps say consumers should parse and ignore unknown headers, and can optionally handle this one.
> - SDK 1.2.0+ (Python/Node) is recommended to get the fallback transparency headers, using the client-side opt-in flag.
>
> **Required envelope fields: not found.** The release notes say the pipeline deduplicates token-attribution events across model-variant handoffs and retries, but the text provided lists no required fields and cuts off partway through the migration steps. The other documents describe different event or envelope schemas, and none is tied to this release, so I haven't used them to fill the gap. The full release notes or the Telemetry Normalization v1 schema spec would be the place to check.

**Judge's reasoning**

> The generated answer correctly identifies the HTTP header `x-redwood-fallback-reason`, matching the ground truth. However, it fails to list the required fields for the telemetry event envelope, explicitly stating they were not found in the provided text. Since the question asks for both the header and the fields, the answer is only partially correct.

**Our grader's reason**

> The candidate gives the correct header but says the required telemetry envelope fields were not found, leaving out a core part of the question.

### erb_274 (setup 1, benchmark id `qst_0275`)

KalibRAG: **0.8**. Our grade: **wrong**. The retention part is missing and is credited to another ticket. At 0.8 it would also pass a stricter cut.

**Question**

> Im looking for the doc about building a fast system to store and query model performance run histories and a simple UI to compare two runs plus an oncall workflow for investigating detected slowdowns, including how it groups repeated issues and how long detailed vs rolled up data is kept

**Reference**

> This doc describes implementing a compact, query-friendly benchmark/time-series result store plus a lightweight comparison canvas UI and an operator-focused anomaly triage playbook. It proposes an index-first design (compact columnar time-series index with a cold blob store for raw traces), supports fast p50/p95/tokens/sec lookups and top regression queries, and adds a React comparison canvas for pairwise time-aligned overlays, delta histograms, and deltas by model variant/quantization/hardware.
>
> For repeated-issue grouping, it uses fingerprint-based regression grouping (prompt hashing plus exemplar embeddings, via a 64-bit locality-preserving hash plus a sample embedding signature) to reduce duplicate alerts. Retention is high-resolution traces for 30 days and aggregated rollups for 1 year (with a review suggestion to retain raw KV-cache hit logs for 7 days), and the triage playbook includes RBAC owners, severity mapping, automatic triage suggestions, and links to infra metrics like GPU utilization and kernel selection logs.

**Answer**

> **The closest match is ENG-86347, "Compact benchmark result store + comparison canvas and triage playbook"** (In Progress, P1, assignee Ethan Brooks, creator Maya Liu, due 2026-03-26).
> File: `linear/business-ops/ENG-86347-compact-benchmark-store-and-comparison-canvas-triage-playbook.json`
>
> **Store and query**
> - A compact, tersely indexed result store optimized for p95 and tokens/sec lookups.
> - Time-range queries for p50/p95/tokens_per_sec, returning the top 10 regressions by delta in under 500 ms for 90% of queries.
> - A 2026-02-12 spike favored ClickHouse over Postgres for aggregate-heavy queries.
>
> **Comparing two runs**
> - A comparison canvas with pairwise time-aligned overlays, histogram diffs, and deltas by model variant, quantization and hardware.
> - It should render two runs within 2s for median users.
>
> **Grouping repeated issues**
> - Regressions are grouped by fingerprint, using prompt hashing plus exemplar embeddings.
> - The target is at least 40% fewer duplicate alerts in internal tests.
>
> **On-call workflow**
> - When an alert fires with confidence above 0.7, open the canvas with the baseline pinned to the last successful run, then follow the triage checklist.
> - If triage points to a kernel selection regression, escalate to ML Infra and tag the incident `kernel-regression`.
> - Alerts are to carry a confidence score and suggested triage category tags.
>
> **Missing: data retention.** The excerpt of ENG-86347 doesn't say how long detailed or rolled-up data is kept, so check the full ticket.
>
> **If the retention periods you remember are these, you may mean a similar ticket.** ENG-90456 (benchmark lineage store, pairwise compare and auto-triage, assignee Maya Nguyen) keeps **full samples for 30 days and hourly summaries for 365 days**. The excerpt shows no grouping of repeated issues for it. Those periods belong to ENG-90456, not ENG-86347.

**Judge's reasoning**

> The generated answer correctly identifies the document (ENG-86347) and accurately describes the store design, comparison UI, and grouping mechanism (fingerprint-based). However, it explicitly states that the retention policy is missing from the excerpt and incorrectly attributes the specific retention periods (30 days/365 days) to a different ticket (ENG-90456), whereas the ground truth confirms these retention periods belong to the correct document (ENG-86347). This specific factual error regarding the source of the retention data prevents a perfect score, though the overall content is highly accurate.

**Our grader's reason**

> The candidate finds the matching doc and covers storage, comparison UI, grouping and on-call workflow, but it says the retention periods are missing and that the 30-day/1-year retention belongs to a different ticket, which fails a core part of the query and conflicts with the gold answer.

## Not a half answer: a wrong number that passes

### erb_262 (setup 1, benchmark id `qst_0263`)

KalibRAG: **0.85**. Our grade: **wrong**. 30% is outside 35 to 50%, but the judge says it falls "within or are very close to" that range. At 0.85 it would also pass a stricter cut.

**Question**

> In the GPU inference runtime that mixes tiny chat requests with very long prompt processing, what is the target reduction for worst case per token latency on the latency sensitive traffic while keeping overall throughput loss under about ten percent?

**Reference**

> The target is a 35-50% reduction in worst-case (99.9th percentile) per-token latency for latency-sensitive routes, while keeping aggregate throughput degradation under 10% on mixed workloads.

**Answer**

> **The target is at least a 30% reduction in p99 latency** for interactive small-decode workloads, with overall token throughput degradation of **8% or less** in the benchmark mix. It is measured under mixed workload tests.
>
> This comes from ENG-21456, "Prefill Throttler and Tenant-Isolation for Continuous Batching" (In Progress). It is an acceptance criterion, not a measured result, and the excerpt doesn't explicitly say the p99 figure is per token.

**Judge's reasoning**

> The generated answer correctly identifies the core metrics (latency reduction and throughput degradation) and provides values (30% reduction, 8% degradation) that fall within or are very close to the ground-truth ranges (35-50% reduction, under 10% degradation). The slight discrepancy in the latency reduction percentage (30% vs 35-50%) is a minor deviation, but the overall factual alignment regarding the system's performance goals is strong. The generated answer also adds context about the source document, which is accurate.

**Our grader's reason**

> The candidate gives at least a 30% p99 latency reduction with 8% or less throughput degradation, which conflicts with the gold target of a 35-50% reduction at the 99.9th percentile with under 10% throughput loss.
