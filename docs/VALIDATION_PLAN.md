# VALIDATION_PLAN.md — Library Verification & Pre-Publish Audit Matrix

> **Canonical Navigation**: [Root README](../README.md) | [Docs Hub](README.md) | [PRD](PRD.md) | [TRD](TRD.md) | [ARCHITECTURE](ARCHITECTURE.md) | [DESIGN](DESIGN.md) | [FLOWS](FLOWS.md) | [ONTOLOGY](ONTOLOGY.md) | [GUARDRAILS](GUARDRAILS.md) | [CODEBASE_MAP](CODEBASE_MAP.md) | [DECISIONS](DECISIONS.md) | [TASKS](TASKS.md) | [TESTS-INSTRUCTIONS](TESTS-INSTRUCTIONS.md) | [VALIDATION_PLAN](VALIDATION_PLAN.md)

---

This document defines the automated verification, critical edge-case coverage, cross-framework comparison diagnostics, and pre-publish packaging/security checks for `kalibrag`.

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
