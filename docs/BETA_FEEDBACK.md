# BETA_FEEDBACK.md — Weekly Beta Tester Issue Tracker

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md) | [BETA_FEEDBACK](BETA_FEEDBACK.md) | [BETA_FEEDBACK_IMPLEMENTATION](BETA_FEEDBACK_IMPLEMENTATION.md) | [ROADMAP_1_0](ROADMAP_1_0.md)

## Triage Summary

Living tracker paired with [BETA_FEEDBACK_IMPLEMENTATION.md](BETA_FEEDBACK_IMPLEMENTATION.md). Update both files in the same change when items are triaged, implemented, verified, or deferred.

Issues and feature requests collected from `v0.3.6` beta outreach threads for weekly review and prioritization.

| ID | Status | Priority | Target Version | Source | Summary | Target Area |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ~~`BF-001`~~ | ~~`fixed-local`~~ | ~~`P1`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@John6666`)~~ | ~~Surface `salvaged_from_truncated_json` + claim count in `report.md` and run summary~~ | ~~`kalibrag/core/report.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-002`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@John6666`)~~ | ~~Tighten `CONTRADICTED` vs `UNGROUNDED` distinction for explicit conflicts/version mismatches~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-003`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@John6666`)~~ | ~~Prevent claim extraction from inventing claims answered by context but omitted from candidate answer (`G4`)~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-004`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@John6666`)~~ | ~~Preserve conditional assumptions in claim extraction/grading (MEMERAG `query_id 439`)~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-005`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@John6666`)~~ | ~~Keep `evidence_quote: null` (or separate answer span) on abstentions with empty/unrelated context~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-006`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~r/LangChain (`@nickzoomer`, `@Subject_Drummer_4961`)~~ | ~~Decouple claim extraction from context + deterministic modality/deadline checks (`2.4.0`) + independent 16-pair live validation ([JSON](bf006-independent-16pair-results.json))~~ *(Phase 7/8 open: `single_pass` 4B misses & external 16-pair fixture)* | ~~`kalibrag/evaluators/rag.py`, `tests/test_v037_beta_feedback.py`, `tests/test_prompt_integrity.py`~~ |
| ~~`BF-007`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.5.0` (Phase 10)~~ | ~~r/LangChain (`@nickzoomer`, `@Subject_Drummer_4961`)~~ | ~~Support multi-run judge variance / "within noise" band in `kalibrag diff` / `compare`~~ | ~~`kalibrag/core/regression.py`, `kalibrag/cli.py`~~ |
| ~~`BF-008`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.3.9`~~ | ~~r/Rag (`@Ok-Interaction9674`)~~ | ~~Record effective `temperature` / `judge_config` in `RunStore` run header alongside proofs~~ | ~~`kalibrag/core/run_store.py`, `tests/test_run_store.py`~~ |
| ~~`BF-009`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.5.0` (Phase 10)~~ | ~~r/Rag (`@Ok-Interaction9674`)~~ | ~~Split `contradiction_rate` between pure fabrication vs. stale/superseded context (temporal RAG)~~ | ~~`kalibrag/evaluators/rag.py`~~ |
| ~~`BF-010`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.5.0` (Phase 10)~~ | ~~r/Rag (`@Ok-Interaction9674`)~~ | ~~Track entity-bridging hop coverage separately from direct lexical chunk recall~~ | ~~`kalibrag/evaluators/graph.py`~~ |
| ~~`BF-011`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.8`~~ | ~~HF Discuss (`@BeeRosaDavis`)~~ | ~~Optional expected-points checklist in dataset `metadata` (outside judge prompt) to flag `1.0` scores missing key points~~ | ~~`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`~~ |
| ~~`BF-012`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.7`~~ | ~~HF Discuss (`@nootxlm`)~~ | ~~Add 4-shape report/regression test matrix separating omitted point, judge-dropped claim, wrong verdict, and hallucinated extra claim (`G4`)~~ *(Phase 8 open: external `test_omission.py`)* | ~~`kalibrag/core/report.py`, `tests/test_v037_beta_feedback.py`~~ |
| ~~`BF-013`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.3.8`~~ | ~~GitHub Issue [#2](https://github.com/devy52/kalibrag/issues/2) (`@shizhen-yi`)~~ | ~~Render optional per-point coverage table in `report.md` from `metadata.expected_points` + separate answer-excerpt/claim mapping (outside judge prompt)~~ *(Phase 8 open: external confirmation)* | ~~`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`~~ |
| ~~`BF-014`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.4.4`~~ | ~~Email (`@adamdotenv`)~~ | ~~Zero-key demo requires repo files (`examples/rag_example/config.yaml`) with no `git clone` step or bundled `kalibrag demo` command for pip-only users (`git clone` line in `v0.4.4`; CLI `kalibrag demo` optional later)~~ | ~~`README.md`, `kalibrag/cli.py`~~ |
| ~~`BF-015`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.4.5`~~ | ~~Email (`@adamdotenv`)~~ | ~~Zero-key demo has 3 all-correct trivia rows (`1.000` across); add 1 fabricated/unsupported answer and 1 abstention so first run shows a flagged claim~~ | ~~`examples/rag_example/`, `tests/fixtures/`~~ |
| ~~`BF-016`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~Email (`@adamdotenv`)~~ | ~~Add short `callable` adapter recipes in README for a LangChain LCEL chain and a LlamaIndex query engine returning `(answer, contexts)`~~ | ~~`README.md`~~ |
| ~~`BF-017`~~ | ~~`fixed-local`~~ | ~~`P1`~~ | ~~`v0.4.4`~~ | ~~HF Discuss ([`#194336/2`](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/2) `@BeeRosaDavis`, [`#194336/3`](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/3) `@nootxlm`)~~ | ~~Cross-check `expected_point_checks` claim text, excerpt (must exist in answer), proof ID binding, and proof verdict inheritance (extends `A23`/`A24`)~~ | ~~`kalibrag/core/report.py`, `tests/test_v038_expected_points.py`~~ |
| ~~`BF-018`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.4.4`~~ | ~~HF Discuss ([`#193807/12`](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/12) `@nootxlm`)~~ | ~~Warn or document clearly that labels-only `expected_points` uses token matching (`6/15` short-ID / `5/15` sentence mismatches) and is unreliable without `expected_point_checks`~~ | ~~`kalibrag/core/report.py`, `README.md`~~ |
| ~~`BF-019`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~LinkedIn (`Ashwin Sharan`)~~ | ~~Add multi-hop claim regression test where each half comes from a different chunk so no single chunk proves the full sentence~~ | ~~`tests/test_metric_correctness.py`~~ |
| ~~`BF-020`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.4`~~ | ~~Reddit `r/Rag` ([`1yqpgyc`](https://www.reddit.com/r/Rag/comments/1yqpgyc/comment/19uhr9k2zn2ed/) `u/MasterShallotBig`)~~ | ~~Document exact judge model, `temperature`, and default framework settings used for `ragas` and `deepeval` in shadow benchmark table~~ | ~~`README.md`~~ |
| ~~`BF-021`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.6`~~ | ~~HF Discuss ([`#194336/6`](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/6) `@TatevAI`)~~ | ~~Measure and report per-document judge evaluation wall-clock latency (Stage 1 extraction vs Stage 2 verification) alongside accuracy across document lengths~~ | ~~`kalibrag/core/judge_usage.py`, `kalibrag/core/report.py`~~ |
| ~~`BF-022`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~Reddit `r/Rag` ([`1yqpgyc`](https://www.reddit.com/r/Rag/comments/1yqpgyc/comment/19uk8hd8001cw/) `u/Last_Session7499`)~~ | ~~Break down `salvaged_from_truncated_json` recovered-row counts per bucket/slice (not just one aggregate count)~~ | ~~`kalibrag/core/report.py`~~ |
| ~~`BF-023`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.4.5`~~ | ~~HF Discuss ([`#193807/13`](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/13) `@osholive`)~~ | ~~Add bidirectional English ↔ Hindi cross-language paraphrase fixture verifying coverage reflects retrieved passage grounding, not surface similarity~~ | ~~`tests/test_metric_correctness.py`~~ |
| ~~`BF-024`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~GH Discussion [`#1`](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`)~~ | ~~Document `answer_correctness` cutoff guidance (half-answers scored `0.5–0.8`; `72/276` wrong passed at `0.5`; illustrative 3-band review-routing example added to `README.md`)~~ | ~~`README.md`~~ |
| ~~`BF-025`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~GH Discussion [`#1`](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`)~~ | ~~Promote `answer_correctness` prompt `2.0.0` (`ADR-027`): `12/16` vs `11/16` unseen `Qwen3.5-9B` holdout (`out_of_range_numeric 4/4`, zero regressions)~~ | ~~`kalibrag/evaluators/rag.py`, `docs/v080-answer-correctness-ab-results.json`~~ |
| ~~`BF-026`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~GH Discussion [`#1`](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`)~~ | ~~Persist `answer_correctness` judge reasoning under `metadata["answer_correctness_reasoning"]` (sync & async) instead of dropping it in `score()`~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v080_phase_a.py`~~ |
| ~~`BF-027`~~ | ~~`fixed-local`~~ | ~~`P2`~~ | ~~`v0.8.0`~~ | ~~GH Discussion [`#1`](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`)~~ | ~~Add opt-in `verification_retries` (default `0`) on incomplete decoupled verification with validation feedback before failing closed~~ | ~~`kalibrag/evaluators/rag.py`, `tests/test_v080_phase_a.py`~~ |
| ~~`BF-028`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.8.0`~~ | ~~GH Discussion [`#1`](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`)~~ | ~~Document Ollama `qwen3.5:9b` `presence_penalty=0` override tip (ships with `1.5`) for local judging~~ | ~~`README.md`~~ |
| ~~`BF-029`~~ | ~~`fixed-local`~~ | ~~`P3`~~ | ~~`v0.8.0`~~ | ~~LinkedIn (`Dean Magliocca`)~~ | ~~Row-by-row audit of the 7 `RGB information_integration` misses vs `ragas 0.4.4`: all 7 missing 2nd fact from all 6 context chunks (`ragas` passed via `0.50` dilution)~~ | ~~`docs/VALIDATION_PLAN.md`~~ |

> **Deferred / open items tracked as next phases:** See [Next Phases (`v0.4.4` → `v0.5.0+`)](BETA_FEEDBACK_IMPLEMENTATION.md#next-phases-v044--v050) and [ROADMAP_1_0.md](ROADMAP_1_0.md) for `v0.4.4` (correctness & doc warnings: `A23`–`A25`, `BF-017`, `BF-018`, `BF-014` `git clone` line, `BF-020`), `v0.4.5` (first-run DX & regression fixtures: `BF-015`, `BF-016`, `BF-019`, `BF-022`, `BF-023`), `v0.4.6` (Phase 9 deps/integrations, Node 24 Actions, `BF-021`), and `v0.5.0`–`v1.0.0` (Phase 10: `BF-007`, `BF-009`, `BF-010`, API freeze, and production PyPI launch).

---

## Fireworks follow-up

Maintainer verification of BF-003 and BF-005 on the unreleased tree found a single-pass omission penalty and two missing abstention records. [Prompt 2.2.0 passed the rerun](VALIDATION_PLAN.md#fireworks-live-verification). Decoupled mode passed all ten controls. External tester sign-off remains open.

## Candidate evidence follow-up

**BF-005 · fixed locally after rc1** — [Fresh 0.4.0rc1 controls](VALIDATION_PLAN.md#local-040rc1-verification) surfaced an unrelated but verbatim context quotation on a pure abstention. [ADR-015](DECISIONS.md#adr-015) separates the incidental snippet into `context_quote` while preserving evidence for false refusals. [Follow-up results](VALIDATION_PLAN.md#bf-005-follow-up) cover the original failure and new examples. External confirmation is pending.

## Release candidate review

~~**A22 · fixed-local in 0.4.0rc1** — A report rule with `max_failure_rate=0.1` and `failure_below=None` raised a formatting TypeError. Missing partners could instead raise KeyError or escape validation. The summary now validates first and formats normalized values. Four regressions in [test_report.py](../tests/test_report.py) cover both missing partners, explicit null and numeric strings. See [candidate preparation](BETA_FEEDBACK_IMPLEMENTATION.md#local-release-candidate).~~

## Internal audit findings

The review of `a9c050d` reproduced 29 failing cases across 21 findings. These are internal observations. Tester reports retain their `BF-*` IDs. The [repair tests](../tests/test_audit_repairs.py) now pass locally on the working tree based on `a9c050d`. The file includes 15 additional controls. See the [implementation plan](BETA_FEEDBACK_IMPLEMENTATION.md#audit-repair-plan) for dependency and release work still open. Each row lists its principal test without the `test_` prefix.

| ID | Priority | Reproduction at the audit baseline | Repair status |
|---|---|---|---|
| ~~A01~~ | ~~P1~~ | ~~Extract two claims and verify only the true one in decoupled mode. Faithfulness is 1.0.~~ | ~~fixed-local · `decoupled_dropped_claim`~~ |
| ~~A02~~ | ~~P1~~ | ~~Add a score field to the contradicted claim beside a supported claim. The parser drops the contradiction and returns 1.0.~~ | ~~fixed-local · `extra_score_field_does_not_erase_contradiction`~~ |
| ~~A03~~ | ~~P1~~ | ~~Replace document text through the adapter without replacement metadata. The old gold document ID still earns recall 1.0.~~ | ~~fixed-local · `replaced_context_drops_stale_ids`~~ |
| ~~A04~~ | ~~P1~~ | ~~With gold positives and default K, one perfect retrieval plus one empty retrieval passes a 0.9 NDCG minimum.~~ | ~~fixed-local · `empty_retrieval_does_not_disappear`~~ |
| ~~A05~~ | ~~P1~~ | ~~HTML and Markdown show Pass for a failed earlier rule on the same metric, a missing worst-case score or a p0 bound rendered as p5. Six cases.~~ | ~~fixed-local · `report_agrees_with_gate`~~ |
| ~~A06~~ | ~~P1~~ | ~~A NaN minimum or failure rate budget of 2 permits a zero score. A percentile of 200 crashes on two rows. Three cases.~~ | ~~fixed-local · `invalid_gate_rejected`~~ |
| ~~A07~~ | ~~P1~~ | ~~A custom judge returning NaN passes assert_faithful.~~ | ~~fixed-local · `nan_does_not_pass_pytest_helper`~~ |
| ~~A08~~ | ~~P1~~ | ~~Replace a scored row with a judge timeout. The diff is empty.~~ | ~~fixed-local · `failure_does_not_vanish_from_diff`~~ |
| ~~A09~~ | ~~P1~~ | ~~A passing duplicate ID overwrites the earlier failing candidate.~~ | ~~fixed-local · `duplicate_ids_do_not_hide_drops`~~ |
| ~~A10~~ | ~~P1~~ | ~~Changing only metadata.cost from 0.01 to 0.02 breaks automatic pairing.~~ | ~~fixed-local · `cost_change_does_not_break_pairing`~~ |
| ~~A11~~ | ~~P2~~ | ~~An empty list passes without thresholds. An empty track list yields only latency. Two cases.~~ | ~~fixed-local · `empty_run_cannot_pass`~~ |
| ~~A12~~ | ~~P2~~ | ~~One output followed by two input rows in column format silently loses row two.~~ | ~~fixed-local · `unequal_columns_rejected`~~ |
| ~~A13~~ | ~~P2~~ | ~~Inline JSONL containing an HTTPS URL raises FileNotFoundError.~~ | ~~fixed-local · `raw_jsonl_with_url`~~ |
| ~~A14~~ | ~~P2~~ | ~~A perfect document match for integer key 42 with grade 3 earns NDCG 1/7.~~ | ~~fixed-local · `numeric_graded_ids`~~ |
| ~~A15~~ | ~~P2~~ | ~~A whitespace-only path earns full graph coverage without edges.~~ | ~~fixed-local · `blank_path_is_not_covered`~~ |
| ~~A16~~ | ~~P2~~ | ~~Inverting both binary labels produces undefined F1 despite a positive denominator.~~ | ~~fixed-local · `f1_when_all_predictions_wrong`~~ |
| ~~A17~~ | ~~P2~~ | ~~Nested ground_truth_label set to faithful reaches integer conversion as a string.~~ | ~~fixed-local · `nested_label_is_normalized_like_top_level`~~ |
| ~~A18~~ | ~~P2~~ | ~~Requesting only a missing comparison framework returns an empty metrics map.~~ | ~~fixed-local · `missing_only_framework_explicit`~~ |
| ~~A19~~ | ~~P2~~ | ~~An implicit ensemble saves the default LiteLLM backend and model in RunStore.~~ | ~~fixed-local · `saved_ensemble_backend`~~ |
| ~~A20~~ | ~~P2~~ | ~~CLI validate accepts an extraction mode that Runner rejects.~~ | ~~fixed-local · `config_validate_rejects_invalid_extraction`~~ |
| ~~A21~~ | ~~P2~~ | ~~Pytest helpers reject extraction_mode with a supplied judge. This is an API parity request.~~ | ~~fixed-local · `extraction_mode_forwarded_to_pytest_evaluator`~~ |
| ~~A23~~ | ~~P1~~ | ~~`expected_point_checks` with `excerpt=None, claim="Ghost"` and empty proof returns `hallucinated_in_proof` instead of `missing_proof_claim` (`kalibrag/core/report.py:191`).~~ | ~~`fixed-local` · `v0.4.4`~~ |
| ~~A24~~ | ~~P1~~ | ~~`expected_point_checks` explicit `verdict="SUPPORTED"` pointing uniquely to a `CONTRADICTED` proof claim returns `covered` instead of surfacing conflict (`kalibrag/core/report.py:217`).~~ | ~~`fixed-local` · `v0.4.4`~~ |
| ~~A25~~ | ~~P2~~ | ~~`examples/prompt250_holdout.py` returns exit `0` when live checks record `passed: false`, and is missing from `MANIFEST.in`.~~ | ~~`fixed-local` · `v0.4.4`~~ |

## Detailed Issue Log

### ~~`BF-001` — Surface `salvaged_from_truncated_json` in `report.md` & Run Summary~~ *(completed locally in `v0.3.7`)*
- **Source:** [HF Discuss #193807/2](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/2) (`@John6666`, 2026-12-15)
- **Observed Behavior:** When a judge response is truncated mid-second-claim (`max_tokens=64` on a 2-claim answer), `_parse_proof_payload` salvages the first `SUPPORTED` claim, sets `salvaged_from_truncated_json: true` in `metadata.faithfulness_proof`, and scores `1.0` (`Pass` / `healthy`). `report.md` does not display the recovery flag, making truncated partial proofs indistinguishable from complete judgments.
- **Requested Change:**
  - Display `"Recovered from incomplete JSON"` and `"N claim(s) available for inspection"` (without an implied denominator) next to affected rows in `report.md`.
  - Show the count of recovered rows in the aggregate run summary.
  - Add a pinned two-cut-point offline regression test (one cut before the second verdict, one cut after the second verdict, plus full response).

### ~~`BF-002` — `CONTRADICTED` vs. `UNGROUNDED` Verdict Drift on Explicit Conflicts~~ *(completed locally in `v0.3.7`)*
- **Source:** [HF Discuss #193807/2](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/2) (`@John6666`, 2026-12-15)
- **Observed Behavior:** Using `Qwen3-4B-Instruct-2507` GGUF, direct contradictions (e.g., `"A receipt is not required"` vs. `"A receipt is required"`, `"Go 1.22.0"` vs. `"Go 1.23.0"`) were described as contradictions in `reasoning` but emitted as `UNGROUNDED` with `evidence_quote: null`, shifting `strict` faithfulness from `0.125` to `0.225` and omitting them from contradiction-filtered diagnostics.
- **Requested Change:** Tighten prompt/examples for `CONTRADICTED` vs. `UNGROUNDED` while keeping missing-evidence controls (`G3`) as `UNGROUNDED`.

### ~~`BF-003` — Claim Extraction Attributing Unstated Context Claims to the Answer (`G4`)~~ *(completed locally in `v0.3.7`)*
- **Source:** [HF Discuss #193807/2](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/2) (`@John6666`, 2026-12-15)
- **Observed Behavior:** On a partial answer (`"It removes every entry."`) to a two-part question, the judge extracted two claims—including `"sync.Map.Clear was introduced in Go 1.23.0"` from the context/question—and scored `1.0`.
- **Requested Change:** Ensure claim extraction only extracts assertions actually made by the candidate answer (using the question only for coreference resolution), and add `G4`-style regression cases.

### ~~`BF-004` — Dropped Hypothetical / Conditional Qualifiers Graded as `SUPPORTED` (MEMERAG `439`)~~ *(completed locally in `v0.3.7`)*
- **Source:** [HF Discuss #193807/2](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/2) (`@John6666`, 2026-12-15)
- **Observed Behavior:** On MEMERAG English `query_id 439`, the answer stated `2.4 AU` without carrying over the passage's hypothetical greenhouse-gas assumption. Human label was `Not Supported` (`Wrong reasoning`), while the judge scored `1.0` (`SUPPORTED`) and restored the condition in its reasoning.
- **Requested Change:** Add paired conditional vs. unqualified answer fixtures to test extraction/verdict sensitivity to dropped conditions.

### ~~`BF-005` — Abstention `evidence_quote` Quoting Candidate Answer on Empty/Unrelated Context~~ *(completed locally in `v0.3.7` / `0.4.0rc2`)*
- **Source:** [HF Discuss #193807/2](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/2) (`@John6666`, 2026-12-15)
- **Observed Behavior:** When the candidate abstained (`"I cannot determine this from the supplied context."`) against empty or unrelated context, the judge put the candidate's abstention sentence in `evidence_quote`.
- **Requested Change:** Keep `evidence_quote: null` for abstentions when no retrieved passage is cited (or separate answer span from context quote) so whitespace quote-matching checks remain clean.

### ~~`BF-006` — Qualifier-Swap Regression Fixtures & Context Leakage in Claim Extraction~~ *(shipped locally in `v0.3.7`/`v0.4.0`; Phase 7/8 open: `single_pass` 4B misses & external 16-pair file)*
- **TestPyPI prompt 2.4.0** — [Local Qwen checks](qwen-240-results.json) include a remaining verdict discrepancy on an approval requirement. Both modes rejected automatic access. Single-pass called it ungrounded, while decoupled identified the contradiction.
- **RC2** — [ADR-016](DECISIONS.md#adr-016) adds a comparison of the actual changed verbs at verification time. [Paired controls](VALIDATION_PLAN.md#bf-006-modal-checks) cover both judgments of changed answers and acceptance of unchanged answers. Broader qualifier validation remains open.
- **Local follow-up after rc1** — Qwen3-4B accepted a promise of a voucher where the source allowed only a possibility. A separate decoupled replay preserved “will” in the locked claim, quoted “may” and still emitted `SUPPORTED`. The verifier made the error. The advisory `modality_shift` warning fired as designed. [Evidence and scope](VALIDATION_PLAN.md#bf-005-follow-up). The external 16-pair set remains outstanding.
- **Source:** [r/LangChain `1yl1z9c`](https://www.reddit.com/r/LangChain/comments/1yl1z9c/looking_for_early_adopters_to_stresstest_kalibrag/) (`@nickzoomer`, `@Subject_Drummer_4961`, 2026-12-15 & 2026-12-16)
- **Observed Behavior:**
  - Follow-up test (2026-12-16): `@nickzoomer` ran **16 single-qualifier swap pairs × 3 runs** on local `Qwen 4B` at `temperature=0`.
  - Numbers, hard negation, and `"in Q3"` vs. `"by Q3"` were caught every time (no false fails on faithful answers).
  - **10 of 16 qualifier swaps scored `1.0` on all 3 runs**: `before`/`on` deadlines, `may` → `will`, `must` → `should`, and all 4 deleted-condition cases (e.g., removing `"if the manager approves"` still scored `1.0`).
  - **Root cause in proofs:** During extraction, the judge rewrites the candidate's claim back into the context's wording (restoring deleted conditions/modalities) before grading it—so the grader evaluates a sentence the answer never actually said.
- **Requested Change:**
  - Pin `@nickzoomer`'s 16-pair fixture file (offered in thread) as regression tests.
  - Evaluate decoupling claim extraction (answer-only, no context visible) from claim verification (against context).
  - Add lightweight deterministic modality/qualifier-flip diagnostics (`may`/`will`, `must`/`should`, `before`/`on`).

### `BF-007` — Multi-Run Judge Variance & "Within Noise" Band in `detect_regressions`
- **Source:** [r/LangChain `1yl1z9c`](https://www.reddit.com/r/LangChain/comments/1yl1z9c/looking_for_early_adopters_to_stresstest_kalibrag/) (`@nickzoomer`, `@Subject_Drummer_4961`, 2026-12-15 & 2026-12-16)
- **Observed Behavior:** `detect_regressions()` compares single-run scores against a fixed `threshold` (default `0.1`), which cannot distinguish small sampling/judge noise (e.g. `0.03`) from real regressions on LLM-judged metrics. *(Update 2026-12-16: `@nickzoomer` noted 0 run-to-run variance across 3 runs at `temperature=0` on local `Qwen 4B`, confirming `BF-006` misses are deterministic rather than sampling noise.)*
- **Requested Change:** Evaluate optional multi-run repeats, mean/variance reporting, and a "within noise" band for LLM-judged regression diffs.

### ~~`BF-008` — Record Effective `temperature` / `judge_config` in `RunStore` Header~~ *(completed locally in `v0.3.9`)*
- **Source:** [r/Rag `1ykoows`](https://www.reddit.com/r/Rag/comments/1ykoows/looking_for_early_adopters_to_stresstest_kalibrag/) (`@Ok-Interaction9674`, 2026-12-14)
- **Observed Behavior:** `RunStore.save()` persists `per_example` (including `faithfulness_proof` claims/verdicts) and `judge_usage`, but does not explicitly include `judge_config` (such as `temperature`) in the top-level run snapshot header.
- **Requested Change:** Include `judge_config` (with sensitive keys redacted) in `RunStore.save()` payloads.

### `BF-009` — Split `contradiction_rate` into Pure Fabrication vs. Stale/Superseded Context
- **Source:** [r/Rag `1ykoows`](https://www.reddit.com/r/Rag/comments/1ykoows/looking_for_early_adopters_to_stresstest_kalibrag/) (`@Ok-Interaction9674`, 2026-12-14)
- **Observed Behavior:** Temporal RAG systems can cite superseded chunks/edges that a context-local faithfulness judge scores `1.0` or lumps into generic `CONTRADICTED`.
- **Requested Change:** Explore optional temporal/superseded-context contradiction breakdown for temporal RAG evaluations.

### `BF-010` — Separate Entity-Bridging Hop Coverage from Direct Lexical Chunk Recall
- **Source:** [r/Rag `1ykoows`](https://www.reddit.com/r/Rag/comments/1ykoows/looking_for_early_adopters_to_stresstest_kalibrag/) (`@Ok-Interaction9674`, 2026-12-14)
- **Observed Behavior:** In GraphRAG, missing bridge edges can be masked by healthy direct lexical chunk recall.
- **Requested Change:** Explore separate bridge-hop vs. direct-chunk retrieval coverage diagnostics in `GraphEvaluator`.

### ~~`BF-011` — Optional Expected-Points Checklist Outside the Faithfulness Judge Prompt~~ *(completed locally in `v0.3.8`)*
- **Source:** [HF Discuss #193807/4](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/4) (`@BeeRosaDavis`, 2026-12-18)
- **Observed Behavior:** Because faithfulness grades only claims extracted from the candidate answer, silent omissions (or truncated-JSON drops as in `BF-001`) can still score `1.0`.
- **Requested Change:** Add an optional expected-points checklist in dataset `metadata` (e.g., `["return window", "receipt requirement"]`), kept outside the faithfulness judge's prompt, and report which items were addressed vs. checked so users can filter for `1.0` scores with unchecked items.

### ~~`BF-012` — 4-Shape Failure-Separation Test Matrix (`BF-001` / `BF-003` / `BF-011`)~~ *(completed locally in `v0.3.7`; Phase 8 open: external `test_omission.py`)*
- **Source:** [HF Discuss #193807/6](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/6) & [#193807/7](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/7) (`@nootxlm`, 2026-12-19 & 2026-12-20)
- **Observed Behavior:**
  - `@nootxlm` ran the 3-row test (`test_omission.py`) against `kalibrag 0.3.6` using a 5-point returns policy + fixed judge replies via the LiteLLM seam (5-point checklist kept in `metadata`, confirmed absent from every judge prompt):
    - **Row 1 (answer omits refund point):** `strict=1.000`, `proportional=1.000`.
    - **Row 2 (answer states all 5, judge drops sale-items claim):** `strict=1.000`, `proportional=1.000` (4 claims in proof). **Identical to Row 1 in every score** in `report.md`; only lining the proof up against the external checklist separates them.
    - **Row 3 (answer states all 5, judge marks refund `CONTRADICTED`):** `strict=0.200`, `proportional=0.800`, `contradiction_rate=0.200` (separates cleanly in the report on its own).
  - Shared runnable script: [`test_omission.py`](https://huggingface.co/datasets/nootxlm/kalibrag-omission-test/blob/main/test_omission.py) (`14,881 bytes`, SHA-256 `1b4c153436fcf4c32b22e38dd91dcfcb8539189a71552dd78014df79eea4263a`, HF Discuss [#193807/9](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/9), 2026-12-21). Covers 3 of 4 shapes (omitted, stated-but-dropped, scored-wrong); does not yet include the 4th reverse-direction row (`G4` / claim in proof absent from answer). Offered to re-run against `0.4.0`.
  - **Maintainer replay on `kalibrag 0.4.0` (2026-12-21, offline scripted judge, exit `0`):** Row A (`strict=1.0000`, `proportional=1.0000`, `claims_in_proof=4`), Row B (`strict=1.0000`, `proportional=1.0000`, `claims_in_proof=4`), Row C (`strict=0.2000`, `proportional=0.8000`, `contradiction_rate=0.2000`, `claims_in_proof=5`). `Judge prompts recorded: 6; checklist terms in prompts: none`. External checklist layer separated all 3 rows as expected (`omitted from the answer`, `stated but not scored`, `scored wrong — CONTRADICTED`).
  - **External replay by `@nootxlm` on `kalibrag 0.4.0` (HF Discuss [#193807/10](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/10), 2026-12-21):** Confirmed identical headline scores as `0.3.6` (Rows A & B both `1.0000`; Row C `0.2000` strict / `0.8000` proportional / `0.2000` contradiction rate; `0` checklist terms in 6 judge prompts; external checklist separated all 3 rows). Noted `0.4.0`'s fix may target a different surface (`MarkdownReporter` `expected_points` / `expected_point_checks` table in `report.md`, not headline floats) and offered to target a row at that surface.
- **Requested Change:** Build a 4-row offline fixture (Rows 1–3 + `G4` reverse-direction control) verifying that `report.md` renders distinct row statuses/labels rather than pooling Rows 1 & 2 into identical `1.000` entries.

### ~~`BF-013` — Per-Point Coverage Table in `report.md` (`expected_points` + Annotated Excerpt/Claim Map)~~ *(completed locally in `v0.3.8`; Phase 8 open: external confirmation)*
- **TestPyPI 0.4.0rc2** — [Maintainer replay](VALIDATION_PLAN.md#testpypi-rc2-verification) distinguished all five owner-pair statuses in both scoring modes with explicit text mappings. A label alone missed the named owner. External confirmation and the separate BF-012 contributor script are deferred until supplied.
- **Source:** [GitHub Issue #2](https://github.com/devy52/kalibrag/issues/2) (`@shizhen-yi`, 2026-12-19) — directly references [HF Discuss #193807/5](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/5) (reply to `@BeeRosaDavis`).
- **Observed Behavior:** Tested `0.3.6` (`02a06e59`) on Python 3.13.15 / macOS arm64 with static adapter + recorded judge + 5-row synthetic owner/destination fixture (`metadata.expected_points = ["destination", "owner"]`). 4 of 5 rows scored `1.0` (`healthy`) including: answer omitted owner + proof absent, answer named owner + proof absent, and answer omitted owner + proof claimed supported owner (G4-like). `expected_points` survived in metadata but rendered no coverage section in `report.md`.
- **Requested Change:** Add an optional per-point coverage table in `report.md` using `metadata.expected_points` and an optional separate mapping (`{"owner": {"excerpt": "...", "claim": null}}`) kept outside the judge prompt and faithfulness score. Includes a full offline repro snippet and linked fixture (`shizhen-yi/before-you-act`).

### ~~`BF-014` — Pip-Only Zero-Key Demo Path (`git clone` Note or `kalibrag demo`)~~ *(completed locally in `v0.4.4`)*
- **Source:** Email (`Adam`, `https://x.com/adamdotenv`, 2026-12-22, `devy522003@gmail.com`)
- **Observed Behavior:** `README.md` tells pip/TestPyPI users to run `kalibrag run --config examples/rag_example/config.yaml --isolated`, but those files live in the repo and aren't shipped in the wheel, so pip-only users hit a missing-file error without cloning first.
- **Requested Change:** Add a clear `git clone` step before the example command in `README.md`, or bundle the demo inside the wheel as `kalibrag demo`.

### ~~`BF-015` — Zero-Key Demo Should Show a Flagged Claim & Abstention~~ *(completed locally in `v0.4.5`)*
- **Source:** Email (`Adam`, `https://x.com/adamdotenv`, 2026-12-22, `devy522003@gmail.com`)
- **Observed Behavior:** `examples/rag_example/dataset.jsonl` contains 3 all-correct trivia rows, so the first run prints `1.000` across every score and never demonstrates catching an unsupported claim.
- **Requested Change:** Add one answer with a made-up/unsupported detail and one abstention to the zero-key recorded demo so the first `report.md` shows an `UNSUPPORTED`/`UNGROUNDED` verdict.

### ~~`BF-016` — LangChain LCEL & LlamaIndex `callable` Adapter Recipes in README~~ *(completed locally in `v0.4.5`)*
- **Source:** Email (`Adam`, `https://x.com/adamdotenv`, 2026-12-22, `devy522003@gmail.com`)
- **Observed Behavior:** Outreach asks about adapter friction with LangChain and LlamaIndex, but `README.md` only shows generic `static`, `http`, and `callable` adapter descriptions without framework recipes.
- **Requested Change:** Add short `callable` adapter snippets in `README.md` for a LangChain LCEL chain and a LlamaIndex query engine returning `(answer, contexts)`.

### ~~`BF-017` — Cross-Check `expected_point_checks` Text, Excerpt & Verdict Against Proof (`A23`/`A24` Confirmations)~~ *(completed locally in `v0.4.4`)*
- **Source:** [HF Discuss #194336/2](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/2) (`@BeeRosaDavis`, 2026-12-22) & [#194336/3](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/3) (`@nootxlm`, 2026-12-23)
- **Observed Behavior:** Tested `b155ef94` (`0.4.3`) offline across both modes (`84` case-mode comparisons, [evidence ZIP](https://drive.google.com/file/d/1mDHbD7tH3ReGLVLbyCuF1Q-DHoMfwlap/view?usp=drive_link), SHA-256 `d1bddaecee23111c0f2c03911867acdeb7d769f402f9197f1e92a10aa040ee6e`). `@nootxlm` independently reproduced the first 3 shapes:
  1. Reused `claim_id` with conflicting claim text → marked `covered`, displaying stale checklist text even though proof dropped the receipt claim.
  2. `SUPPORTED` annotation pointing to `CONTRADICTED` claim → marked `covered` at `0.000` (confirms `A24`).
  3. Stale excerpt absent from answer → marked `covered` at `1.000`.
  4. No excerpt + nonexistent proof ref → marked `hallucinated_in_proof` (confirms `A23`).
- **Requested Change:** Bind checklist IDs to a specific proof, verify supplied `claim` text matches the proof and `excerpt` exists in the answer, report annotation conflicts separately, and always inherit the proof's actual verdict.

### ~~`BF-018` — Labels-Only `expected_points` Token-Matching Caveat~~ *(completed locally in `v0.4.4`)*
- **Source:** [HF Discuss #193807/12](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/12) (`@nootxlm`, 2026-12-23)
- **Observed Behavior:** On `0.4.3`, `expected_point_checks` hit **`15/15` exact**. Labels-only token matching misclassified **`6/15`** (short IDs like `return-window`) and **`5/15`** (full sentences, e.g. `shipping-cost` missing `"paid by the customer"`).
- **Requested Change:** Label/warn clearly in `report.md` and `README.md` that labels-only matching is heuristic and unreliable without `expected_point_checks`.

### ~~`BF-019` — Multi-Hop Cross-Chunk Claim Test Case~~ *(completed locally in `v0.4.5`)*
- **Source:** LinkedIn ([post](https://www.linkedin.com/feed/update/urn:li:activity:7540976260999557120/), `Ashwin Sharan`, 2026-12-22)
- **Requested Change:** Add a regression test case for multi-hop claims where each half comes from a different retrieved chunk (so no single chunk proves the full sentence).

### ~~`BF-020` — Clarify Judge Model & Settings for Shadow Benchmark Baselines~~ *(completed locally in `v0.4.4`)*
- **Source:** Reddit `r/Rag` ([`1yqpgyc`](https://www.reddit.com/r/Rag/comments/1yqpgyc/comment/19uhr9k2zn2ed/), `u/MasterShallotBig`, 2026-12-22)
- **Requested Change:** State clearly alongside the shadow benchmark summary that `ragas 0.4.4` and `deepeval 4.3.7` ran on the same `deepseek-v4p1-flash` (`temperature=0.0`) with their framework defaults (and note any truncation/error-rate contribution to the `75.0%` vs `33.3%` gap).

### `BF-021` — Report Per-Document Judge Latency (Extraction vs Verification)
- **Source:** [HF Discuss #194336/6](https://discuss.huggingface.co/t/kalibrag-v0-4-3-beta-on-testpypi-prompt-2-5-0-decoupled-extraction-expected-points-fixes-from-v0-3-6-testing/194336/6) (`@TatevAI`, 2026-12-23)
- **Observed Behavior:** KalibRAG reports adapter `latency_ms` and judge token/USD usage (`judge_usage`), but does not break out total per-document judge evaluation wall-clock time across Stage 1 (extraction) vs Stage 2 (verification).
- **Requested Change:** Track/report per-example judge wall-clock latency by stage so private RAG deployments can compare `decoupled` (`8/8`) vs `single_pass` (`6/8` exact) accuracy gains against latency as document length grows.

### ~~`BF-022` — Per-Bucket Breakdown of `salvaged_from_truncated_json` Rows~~ *(completed locally in `v0.4.5`)*
- **Source:** Reddit `r/Rag` ([`1yqpgyc`](https://www.reddit.com/r/Rag/comments/1yqpgyc/comment/19uk8hd8001cw/), `u/Last_Session7499`, 2026-12-23)
- **Observed Behavior:** `report.md` flags recovered rows individually and prints one aggregate recovered-row count in the summary, but does not break that count down per bucket/slice (e.g., pass vs fail or per benchmark arm).
- **Requested Change:** Show how many `salvaged_from_truncated_json` rows fell into each bucket/slice so small arms (like `FRAMES N=25`) aren't quietly skewed by 1–2 salvaged rows.

### ~~`BF-023` — Bidirectional Cross-Language Paraphrase Grounding Fixture (English ↔ Hindi)~~ *(completed locally in `v0.4.5`)*
- **Source:** [HF Discuss #193807/13](https://discuss.huggingface.co/t/beta-testers-wanted-kalibrag-v0-3-6-testpypi-claim-level-rag-graphrag-evaluation-cross-framework-comparison/193807/13) (`@osholive`, 2026-12-25)
- **Observed Behavior:** Labels-only `expected_points` token matching fails when the expected point is in English and the retrieved evidence is in Hindi (or vice versa), and cross-language grounding relies on the judge model rather than lexical overlap.
- **Requested Change:** Add a bidirectional English ↔ Hindi paraphrase regression fixture verifying that coverage reporting reflects actual passage grounding, not surface similarity.

### `BF-024`–`BF-028` — `v0.7.0` EnterpriseRAG-Bench Field Audit (`qwen3.5:9b`, `n=864`)
- **Source:** [GH Discussion #1](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20824261) (`@mbachaud`, 2026-12-28)
- **Setup:** `kalibrag 0.7.0` (TestPyPI), Python `3.12`, `litellm 1.80.0`, Ollama `qwen3.5:9b (Q4_K_M)`, thinking off, `temperature=0`, `presence_penalty=0`, 32k context, Windows, RTX 3080 Ti. `864` Claude Sonnet answers over `216` EnterpriseRAG-Bench questions graded by Claude Opus.
- **Observed Results:**
  - `answer_correctness` (`n=863`): **`90.8%` agree, `κ=0.78`, `AUC=0.97`** (~`1.4s`/answer).
  - `faithfulness` decoupled (`n=206`): `75.7%` agree, `κ=0.19`, `AUC=0.57` (wrong answers were incomplete/wrong-doc, not unsupported).
  - Example miss (`erb_434`): 3 weekly "At Risk" updates matching reference dates scored `0.0` (listed one week as Yellow).
- **Items Logged (target `v0.8.0`):**
  - ~~**`BF-024` (`P2`):** Document `answer_correctness` cutoff guidance — `72/276` wrong half-answers scored `0.5–0.8` (only `7/587` right failed).~~ *(Fixed locally on `dev/v0.8.0`: added illustrative 3-band `<0.50` / `0.50–0.70` / `≥0.70` review-routing example with caveats & question-grouped calibration guidance in `README.md`; no default or `ThresholdConfig` change.)*
  - **`BF-025` (`P2`):** Review `answer_correctness` prompt — reasoning called real context details `"hallucinated"`/`"fabricated"`/`"invented"` on `161/587` right answers (avg `0.81`) because only `reference` is shown.
  - **`BF-026` (`P2`):** Persist `answer_correctness` reasoning alongside scores (like `faithfulness_proof`) instead of dropping it in `score()`.
  - **`BF-027` (`P2`):** Consider 1 retry on incomplete decoupled verification (`10/216` failed; `6/10` were `"Incomplete verification: expected one verdict per locked claim"`) before failing closed.
  - **`BF-028` (`P3`):** Document Ollama `qwen3.5:9b` `presence_penalty=0` override tip (default ships as `1.5`).
- **Follow-up artifacts (`2026-12-29`, [comment](https://github.com/devy52/kalibrag/discussions/1#discussioncomment-20847632)):**
  - Stored under `docs/feedback_artifacts/mbachaud_enterpriserag_bench/`: [`scores.csv`](https://github.com/user-attachments/files/36942537/scores.csv) (all `864` answers across 4 retrieval setups + decoupled faithfulness on `216`) and [`examples.md`](https://github.com/user-attachments/files/36942536/examples.md) (`7` cases: `erb_434`, `erb_458`, `erb_300`, `erb_402`, `erb_404`, `erb_274`, `erb_262`).
  - **Correction:** Not all `72` false passes are half-answers — some are wrong numeric values (e.g., `erb_262`: `30%` scored `0.85` against a `35–50%` range).
  - **Cutoff tradeoff:** Raising the cut from `0.5` to `0.7` catches `54/72` false passes, but fails `43` right answers instead of `7`.
  - **Calibration split note:** Split by question (not row) when fitting `IsotonicCalibrator`, since the 4 retrieval setups share the same `216` questions.

### `BF-029` — Row-by-Row Audit of `RGB information_integration` Misses vs. Ragas
- **Source:** LinkedIn ([post](https://www.linkedin.com/feed/update/urn:li:share:7543190896427794432/), `Dean Magliocca`, 2026-12-31)
- **Observed Behavior:** On `RGB information_integration` (`N=15`), `kalibrag` (`53.3%`) and `zero_shot` (`53.3%`) trailed `ragas 0.4.4` (`86.7%`). Only aggregate-level hypotheses exist so far.
- **Requested Change:** Inspect the 7 missed rows in `docs/v070-benchmark-results.json` vs `ragas` and document any shared failure pattern.
