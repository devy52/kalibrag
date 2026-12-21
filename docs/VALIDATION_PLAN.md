# VALIDATION_PLAN.md — Library Verification & Pre-Publish Audit Matrix

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

This document defines the automated verification, critical edge-case coverage, cross-framework comparison diagnostics, and pre-publish packaging/security checks for `kalibrag`.

## Local 0.4.0rc1 verification

On Windows Python 3.12.14 the candidate passed 483 tests with zero failures, errors or skips, including the four threshold regressions. The eight Ragas checks passed separately. All 132 pins matched and `uv pip check` passed for 133 installed packages including KalibRAG. Pyright and Ruff passed. Bandit reported six low findings and zero medium or high findings.

The [candidate suite](../examples/fireworks_eval.py) used eight new synthetic cases defined after prompt 2.2.0 was fixed. The first run used Fireworks `accounts/fireworks/models/deepseek-v4p1-flash`. [Initial results and separate diagnostic replay](fireworks-rc1-results.json) are retained. The checks were not revised after observing the outcome.

| Mode | Decisions at 0.5 | All applicable checks | Calls | Tokens |
|---|---:|---:|---:|---:|
| Single pass | 8/8 | 8/8 | 8 | 14,114 |
| Decoupled | 8/8 | 7/8 | 16 | 10,050 |
| Ragas faithfulness controls | 2/2 | 2/2 | Unmetered | Unmetered |

The live script exited nonzero on the decoupled unrelated-context abstention. The initial run recorded one supported claim, no fallback and score 1.0, but the evidence field failed the null check. A separate two-call replay returned the exact context sentence about recycled paper as evidence for absence of an illustrator's name. The current sanitizer preserves verbatim context quotes. This remains an open proof-quality issue for final review. Estimated KalibRAG cost including replay was $0.0145752, excluding Ragas. This small maintainer-authored set cannot establish broad generalization, external sign-off or local 4B behavior.

## Fireworks live verification

The [opt-in example](../examples/fireworks_eval.py) ran against `accounts/fireworks/models/deepseek-v4p1-flash` on the unreleased tree based on `a9c050d`. [Per-case results](fireworks-results.json) include the initial run and the single-pass rerun. These ten synthetic examples are regression controls. They differ from the earlier Layer 3 fixtures. The revised prompt was retested on the same examples, so these results cannot establish generalization.

| Run | Correct decisions at 0.5 | Passed all applicable checks | Judge calls | Tokens | Estimated USD |
|---|---:|---:|---:|---:|---:|
| Single pass 2.1.0 | 9/10 | 7/10 | 10 | 16,623 | 0.0092394 |
| Decoupled with locked claim IDs | 10/10 | 10/10 | 20 | 11,482 | 0.0061329 |
| Ragas 0.4.4 via compare | 2/2 | 2/2 | unmetered | unmetered | unmetered |
| Single pass 2.2.0 | 10/10 | 10/10 | 10 | 15,127 | 0.0066972 |

KalibRAG ran uncached at temperature 0. The script checks minimum claim counts, fallback, selected contradiction rates, abstention evidence and the omitted detail. Both abstentions initially received 1.0 with no claim record. The partially answered question initially scored 0.225. After revising the general extraction instructions, the two abstentions each produced one supported claim with null evidence and the partial answer scored 1.0. No decoupled fallback occurred. Ragas used the same Fireworks endpoint for faithfulness on the supported and contradictory controls only, returning 1.0 and 0.0. Its calls are outside KalibRAG usage accounting.

On Windows Python 3.12.14, `uv pip check` validated 133 installed packages. All 132 constraint versions matched. Metadata checks passed for all 21 applicable Ragas requirements and 12 langchain-community requirements. The targeted Ragas selection passed eight tests, including all six previously skipped tests. After adding the prompt guard, the full JUnit report showed 479 passed, zero skipped, zero errors and zero failures.

## Audit verification

Baseline `a9c050d` on Windows had 428 passing repository tests and six optional Ragas skips on Python 3.14.7 with 89% statement coverage. On Python 3.12.14 both constrained and fresh installations of `.[dev,ragas,text-metrics]` passed all 434 repository tests. The 29 additional failing probes were run separately. They are summarized in the [internal tracker](BETA_FEEDBACK.md#internal-audit-findings).

**Local repair run** — Working tree based on `a9c050d`. All 29 original cases failed before changes and passed after repair. With 15 added controls, Python 3.12.14 passed 478 tests using `-c constraints.txt -e ".[dev,ragas,text-metrics]"`. Python 3.14.7 passed 472 with six Ragas skips. Pyright, Ruff, Bandit medium/high, dependency consistency and the 132-pin advisory scan passed. A first cross-process cache test mixed a previously installed v2 wheel with v3 source. Reinstalling the checkout in a clean editable environment confirmed cache hits across processes. Wheel and sdist passed strict Twine validation. Wheel contents passed inspection. The installed wheel ran the recorded CLI example outside the source tree and produced 1.0 on all three fixture metrics. No external beta or live-model result is implied.

1. For each [repair step](BETA_FEEDBACK_IMPLEMENTATION.md#audit-repair-plan), turn the listed reproductions into focused repository tests. Capture baseline failures and passing controls, then rerun after the patch. The original 29 cases comprise one per ID plus five additional A05 variants, two additional A06 variants and one additional A11 variant.
2. Start with recorded two-claim responses for A01 and A02. Exercise normal, reversed, missing, duplicated and changed verdicts, including a contradiction with an extra score field. Verify the returned score or error, proof contents, threshold decision and persisted output. Include the BF-005 empty-context control. Run `python -m pytest -q tests/test_judges.py tests/test_metric_correctness.py tests/test_v037_beta_feedback.py` plus any new test modules.
3. For changes to shared behavior, check sync and async SDK calls, CLI exit codes, assertions, report summaries and telemetry at the appropriate row or run level. Confirm no unexpected provider calls. Check previous saved runs and cache entries where relevant.
4. Run the complete suite, Pyright, Ruff and package checks for the candidate. Capture environment, revision, commands, skipped tests and results. Run dependency consistency and advisory checks in each resolved profile. Keep advisory matches on unused constraints separate from installed dependencies.
5. Record live-model trials, external beta results and installed-artifact matrix results independently. Mark a repair verified only after the linked tests pass. Update the paired trackers and handoff in the same change.

## 1. Automated Verification Matrix

| Layer | Scope | Verification Command / Suite | Pass Criterion |
|---|---|---|---|
| **Static Types** | `kalibrag/` and `tests/` | `.\.venv\Scripts\pyright.exe` | `0 errors, 0 warnings, 0 informations` |
| **Security Scan** | `kalibrag/` source | `.\.venv\Scripts\bandit.exe -r kalibrag -ll -ii` | `0` Medium/High findings |
| **Statistical Primitives** | `roc_auc_score`, `wilson_ci`, `mcnemar_test`, `cohens_kappa`, `pearson_r`, `spearman_rho`, `paired_bootstrap_test` | `pytest tests/test_stats.py` | Analytical exactness, tie handling, input validation |
| **Baseline Harnesses** | `<think>` stripping, DeepEval v1/v2 salvage, `ZeroShotFaithfulnessAdapter`, `OfficialRAGCheckerAdapter` | `pytest tests/test_baseline_harnesses.py` | Offline pass with `0 skipped` |
| **Edge-Case Hardening** | Empty/`None` contexts, `429` retry & malformed JSON resilience, cache/`temperature=0.0` determinism, `"I don't know"` abstention, `HttpAdapter` scheme gate | `pytest tests/test_edge_cases_robustness.py` | All 4 failure modes + scheme check pass |
| **SDK, CLI, & Plugins** | `evaluate`, `aevaluate`, `compare`, CLI subcommands, `assert_*`/`aassert_*`, offline `recorded_judge` | `pytest tests/` | `0 failed, 0 skipped` |
| **Packaging & Wheel Hygiene** | Sdist/wheel build, PyPI metadata, wheel layout, clean-venv smoke install | `python -m build`, `twine check --strict dist/*`, `check-wheel-contents dist/*.whl` | All checks `PASSED` / `OK`; sdist `pytest` passes |

---

## 2. Shadow-Comparison Validation Protocol (`kalibrag compare`)

When validating `kalibrag` against external frameworks (`zero_shot`, `deepeval`, `ragas`, `trulens`, `ragchecker`) on labeled datasets (such as RAGBench, RGB, or FRAMES subsets exported to JSONL with `ground_truth_label` `0`/`1`):

1. **Equal-Context Normalization**: `compare()` passes `build_normalized_context(context, metadata, graph_evidence="none")` identically across every framework.
2. **ITT vs Complete-Case Transparency**: Both `itt_accuracy` (all labeled rows in denominator) and complete-case `accuracy` + `coverage` + `failure_counts` are reported so mid-run crashes never inflate baseline scores.
3. **Matched-Completion Agreement & Correlation**: `ComparisonResult.pairwise` reports `pearson_r`, `spearman_rho`, thresholded `agreement`, `cohens_kappa`, `accuracy_delta`, and `mcnemar_p_value` on shared completed examples.
4. **Judge Cost Isolation**: `judge_usage` meters live judge spend separately from system-under-test `cost`.
