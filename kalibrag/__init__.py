"""Top-level public API and built-in registry bootstrap for ``kalibrag``.

Purpose:
    Exposes programmatic evaluation entrypoints, adapters, evaluators, judges,
    calibration primitives, and registers built-in components on import.
Inputs / Outputs:
    Re-exports symbols from ``kalibrag.api``, ``core``, ``adapters``, ``evaluators``, and ``judges``.
Architecture Fit:
    Package facade imported by library callers, the CLI, and the pytest plugin.
"""

import importlib.util as _importlib_util

from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.adapters.static import StaticAdapter
from kalibrag.api import ComparisonResult, EvaluationResult, aevaluate, compare, evaluate
from kalibrag.core.calibration import (
    ConformalCalibrator,
    IsotonicCalibrator,
    compute_brier_score,
    compute_ece,
    ppi_confidence_interval,
)
from kalibrag.core.config import EvalConfig, ThresholdConfig
from kalibrag.core.dataset import EvalExample, load_dataset, to_eval_examples
from kalibrag.core.registry import registry
from kalibrag.core.report import HTMLReporter, JSONReporter, MarkdownReporter
from kalibrag.core.stats import (
    cohens_kappa,
    mcnemar_test,
    paired_bootstrap_test,
    pearson_r,
    roc_auc_score,
    spearman_rho,
    wilson_ci,
)
from kalibrag.core.telemetry import export_openinference_jsonl, format_openinference_span
from kalibrag.evaluators.generic import GenericEvaluator
from kalibrag.evaluators.graph import (
    GraphEvaluator,
    compute_bridge_hop_coverage,
    compute_cypher_validity,
    compute_entity_coverage,
    compute_multi_hop_path_coverage,
    compute_subgraph_connectivity,
)
from kalibrag.evaluators.rag import (
    RagEvaluator,
    build_normalized_context,
    prepare_shared_eval_inputs,
    classify_rag_failure_mode,
    compute_normalized_context_sha256,
)
from kalibrag.evaluators.retrieval import RetrievalEvaluator
from kalibrag.evaluators.text_similarity import TextSimilarityEvaluator
from kalibrag.judges.dummy_judge import DummyJudgeBackend
from kalibrag.judges.ensemble_judge import EnsembleJudge
from kalibrag.judges.litellm_judge import LiteLLMJudge
from kalibrag.pytest_plugin import (
    aassert_faithful,
    aassert_graph_grounded,
    aassert_rag_quality,
    assert_faithful,
    assert_graph_grounded,
    assert_rag_quality,
)

registry.register_evaluator("rag", RagEvaluator)
registry.register_evaluator("generic", GenericEvaluator)
registry.register_evaluator("text_similarity", TextSimilarityEvaluator)
registry.register_evaluator("retrieval", RetrievalEvaluator)
registry.register_evaluator("graph", GraphEvaluator)

if (
    _importlib_util.find_spec("ragas") is not None
    and _importlib_util.find_spec("openai") is not None
):
    registry.register_evaluator("ragas", "kalibrag.evaluators.ragas_backed:RagasEvaluator")

registry.register_judge_backend("litellm", LiteLLMJudge)
registry.register_judge_backend("dummy", DummyJudgeBackend)
registry.register_judge_backend("ensemble", EnsembleJudge)

registry.register_adapter("static", StaticAdapter)
registry.register_adapter("http", HttpAdapter)
registry.register_adapter("callable", PythonCallableAdapter)

registry.register_reporter("json", JSONReporter)
registry.register_reporter("html", HTMLReporter)
registry.register_reporter("markdown", MarkdownReporter)

__all__ = [
    "registry",
    "evaluate",
    "aevaluate",
    "compare",
    "load_dataset",
    "to_eval_examples",
    "EvalConfig",
    "ThresholdConfig",
    "EvalExample",
    "EvaluationResult",
    "ComparisonResult",
    "HttpAdapter",
    "PythonCallableAdapter",
    "StaticAdapter",
    "compute_brier_score",
    "compute_ece",
    "IsotonicCalibrator",
    "ConformalCalibrator",
    "ppi_confidence_interval",
    "roc_auc_score",
    "wilson_ci",
    "mcnemar_test",
    "cohens_kappa",
    "pearson_r",
    "spearman_rho",
    "paired_bootstrap_test",
    "classify_rag_failure_mode",
    "build_normalized_context",
    "prepare_shared_eval_inputs",
    "compute_normalized_context_sha256",
    "compute_entity_coverage",
    "compute_subgraph_connectivity",
    "compute_multi_hop_path_coverage",
    "compute_bridge_hop_coverage",
    "compute_cypher_validity",
    "format_openinference_span",
    "export_openinference_jsonl",
    "assert_faithful",
    "assert_rag_quality",
    "assert_graph_grounded",
    "aassert_faithful",
    "aassert_rag_quality",
    "aassert_graph_grounded",
]
__version__ = "0.7.0"
