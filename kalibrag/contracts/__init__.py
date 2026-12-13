"""Public contract exports defining extension interfaces for KalibRAG plugins.

Purpose:
    Re-exports abstract base classes and adapter response containers for evaluators, adapters, judges, and reporters.
Inputs / Outputs:
    Exposes ``BaseEvaluator``, ``BaseAdapter``, ``AdapterResponse``, ``BaseJudgeBackend``, and ``BaseReporter``.
Architecture Fit:
    Stable interface layer decoupled from concrete built-in and third-party implementations.
"""

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.adapter import BaseAdapter, AdapterResponse
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.contracts.reporter import BaseReporter

__all__ = ["BaseEvaluator", "BaseAdapter", "AdapterResponse", "BaseJudgeBackend", "BaseReporter"]

