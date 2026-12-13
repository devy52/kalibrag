"""Abstract evaluator contract for evaluation tracks and metric plugins.

Purpose:
    Defines ``BaseEvaluator`` with synchronous ``evaluate`` and default asynchronous ``aevaluate`` hooks.
Inputs / Outputs:
    Evaluates input, output, reference, context, and metadata; returns metric-name to float-score mappings.
Architecture Fit:
    Track extension boundary implemented by built-in evaluators and custom ``module:Class`` evaluators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseEvaluator(ABC):
    """Contract for an evaluator module (one per track: RAG, codegen,
    summarization, agentic, or your own custom track).

    Implement exactly one method. The runner instantiates your evaluator as
    ``YourEvaluator(judge=<judge_backend>, metrics=<list[str] | None>)`` —
    keep your constructor accepting those two keyword arguments (or **kwargs)
    so it works from config alone.

    The contract is still evolving before 1.0. Keep custom evaluators small
    and pin the kalibrag version used by your project; changes are documented
    in the release notes.
    """

    #: Optional: {metric_name: human-readable description of how it's
    #: computed}. Purely additive — leave empty and reports just won't
    #: show a methodology blurb for your metrics. Not required.
    METRIC_DESCRIPTIONS: dict[str, str] = {}

    @abstractmethod
    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        """Score one example.

        Args:
            example_input: the input given to the system under test.
            output: what the system under test produced.
            reference: an optional ground-truth answer, if the dataset has one.
            context: optional retrieved passages (e.g. for RAG).
            metadata: any extra per-example fields from the dataset.

        Returns:
            A dict of ``{metric_name: score}`` for whichever metrics this
            evaluator computes. Only include metrics you actually scored.
        """
        raise NotImplementedError
