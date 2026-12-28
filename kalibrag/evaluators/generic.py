"""Generic LLM-judge evaluator for quality and fluency scoring.

Purpose:
    Scores general-purpose responses without requiring retrieved context chunks.
Inputs / Outputs:
    Evaluates input, output, and optional reference via a judge backend; returns ``quality`` and ``fluency`` scores.
Architecture Fit:
    Built-in ``generic`` track evaluator registered at package import time.
"""

from __future__ import annotations

from typing import Any, Optional

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend

_QUALITY_PROMPT = """Rate the quality of this response to the given input on a 0.0-1.0 scale, \
considering correctness, clarity, and completeness.{reference_block}

Input:
{input}

Response:
{output}"""

_FLUENCY_PROMPT = """Rate how natural, grammatical, and readable this text is on a 0.0-1.0 scale, \
independent of whether its content is correct.

Text:
{output}"""


class GenericEvaluator(BaseEvaluator):
    """Fallback LLM-judge evaluator for tracks without a specialized module
    yet (chatbots, generic completions, anything not RAG). Judges against a
    reference answer when the dataset provides one, otherwise on the
    response's own merits.
    """

    ALL_METRICS = ("quality", "fluency")

    METRIC_DESCRIPTIONS = {
        "quality": (
            "LLM judge scores 0.0-1.0 for overall response quality (correctness, "
            "clarity, completeness), comparing against a reference answer when one is provided."
        ),
        "fluency": (
            "LLM judge scores 0.0-1.0 for how natural and grammatical the text reads, "
            "independent of whether it's correct."
        ),
    }

    def __init__(self, judge: BaseJudgeBackend, metrics: Optional[list[str]] = None) -> None:
        self.judge = judge
        self.metrics = metrics or list(self.ALL_METRICS)

    def _build_prompts(self, example_input: str, output: str, reference: Optional[str]) -> list[tuple[str, str]]:
        """Build ordered (metric_name, prompt) pairs requested by `self.metrics`."""
        tasks: list[tuple[str, str]] = []
        if "quality" in self.metrics:
            reference_block = f"\n\nReference answer:\n{reference}" if reference else ""
            tasks.append(
                (
                    "quality",
                    _QUALITY_PROMPT.format(
                        reference_block=reference_block, input=example_input, output=output
                    ),
                )
            )
        if "fluency" in self.metrics:
            tasks.append(("fluency", _FLUENCY_PROMPT.format(output=output)))
        return tasks

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        """Synchronously evaluate generic quality and fluency metrics."""
        if not output or not output.strip():
            return {m: 0.0 for m in self.metrics if m in self.ALL_METRICS}
        scores: dict[str, float] = {}
        for metric_name, prompt in self._build_prompts(example_input, output, reference):
            scores[metric_name] = self.judge.score(prompt)
        return scores

    async def aevaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        """Asynchronously evaluate generic quality and fluency metrics via `judge.ascore`."""
        import asyncio

        if not output or not output.strip():
            return {m: 0.0 for m in self.metrics if m in self.ALL_METRICS}
        tasks = self._build_prompts(example_input, output, reference)
        if not tasks:
            return {}
        results = await asyncio.gather(*(self.judge.ascore(prompt) for _, prompt in tasks))
        return {metric_name: score for (metric_name, _), score in zip(tasks, results)}
