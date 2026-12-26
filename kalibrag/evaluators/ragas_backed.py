"""Optional Ragas v0.4.3-backed RAG evaluator adapter.

Purpose:
    Wraps Ragas faithfulness, answer relevancy, context precision, and context recall behind ``BaseEvaluator``.
Inputs / Outputs:
    Delegates per-example scoring to Ragas OpenAI/embedding clients; returns standard float metric dicts.
Architecture Fit:
    Lazy-loaded ``ragas`` track registered when the optional ``ragas`` extra is installed.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
from typing import Any, Optional

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend

try:
    from ragas.embeddings.base import embedding_factory  # pyright: ignore[reportMissingImports]
    from ragas.llms import llm_factory  # pyright: ignore[reportMissingImports]
    from ragas.metrics.collections import (  # pyright: ignore[reportMissingImports]
        AnswerRelevancy,
        ContextPrecision,
        ContextUtilization,
        Faithfulness,
    )

    _RAGAS_AVAILABLE = True
except ImportError:
    _RAGAS_AVAILABLE = False


def _validate_ragas_score(val: Any, metric_name: str) -> float:
    """Validate that a Ragas metric returned a finite float."""
    score = float(val)
    if not math.isfinite(score):
        raise RuntimeError(f"Ragas metric {metric_name!r} returned non-finite score: {val!r}")
    return score


class RagasEvaluator(BaseEvaluator):
    """RAG evaluator backed by ragas's own peer-reviewed metric implementations.

    Requires the optional extra: ``pip install kalibrag[ragas]``. Same
    ``BaseEvaluator`` contract as the built-in ``RagEvaluator`` — swap
    ``track: rag`` for ``track: ragas`` in config, no other changes needed.

    Provider note — the actual tradeoff of using ragas's metrics: unlike
    the built-in RagEvaluator (fully provider-agnostic via kalibrag's
    LiteLLM-based judge_backend), ragas manages its own LLM and embedding
    calls. This defaults to OpenAI (reads OPENAI_API_KEY the normal way).
    For another provider, pass your own ``ragas_client`` via
    ``evaluator_config`` in your YAML config, pointed at any
    OpenAI-compatible endpoint (e.g. a local ``litellm --model <provider/model>``
    proxy) — see ragas's own LLM Adapters guide for provider-specific setup.

    context_precision uses ContextUtilization (reference-free) when the
    example has no `reference`, and the more accurate ContextPrecision
    (reference-based) when it does — matching kalibrag's reference-free
    default without discarding a reference answer if one is available.
    """

    ALL_METRICS = ("faithfulness", "context_precision", "answer_relevancy", "hallucination_rate")

    METRIC_DESCRIPTIONS = {
        "faithfulness": (
            "Computed by ragas's Faithfulness metric: LLM-judged, 0.0-1.0, verifies "
            "each claim in the response against the retrieved context."
        ),
        "context_precision": (
            "Computed by ragas: ContextUtilization (reference-free) if the dataset "
            "has no reference answer, otherwise the more accurate reference-based ContextPrecision."
        ),
        "answer_relevancy": (
            "Computed by ragas's AnswerRelevancy metric: embedding-similarity based, "
            "scores how relevant the answer is to the original question."
        ),
        "hallucination_rate": (
            "1.0 - faithfulness, reusing ragas's Faithfulness computation (no extra cost)."
        ),
    }

    def __init__(
        self,
        judge: Optional[BaseJudgeBackend] = None,  # unused — ragas manages its own LLM calls;
        # kept so the runner can construct this the same way as any other evaluator.
        metrics: Optional[list[str]] = None,
        ragas_model: str = "gpt-4o-mini",
        ragas_embedding_model: str = "text-embedding-3-small",
        ragas_client: Any = None,
    ) -> None:
        if not _RAGAS_AVAILABLE:
            raise ImportError(
                "RagasEvaluator requires the 'ragas' extra: pip install kalibrag[ragas]"
            )
        self.metrics = metrics or list(self.ALL_METRICS)
        self.ragas_model = ragas_model
        self.ragas_embedding_model = ragas_embedding_model
        self._custom_client = ragas_client

        # Pre-instantiate metric objects only when an explicit custom client is injected;
        # otherwise per-call ephemeral AsyncOpenAI clients are created and closed inside _ascore().
        self._init_client = None
        if ragas_client is not None:
            (
                self._faithfulness,
                self._context_precision_ref,
                self._context_utilization,
                self._answer_relevancy,
            ) = self._build_metrics(ragas_client)
        else:
            self._faithfulness = None
            self._context_precision_ref = None
            self._context_utilization = None
            self._answer_relevancy = None

    def _build_metrics(self, client: Any) -> tuple[Any, Any, Any, Any]:
        needs_faithfulness = "faithfulness" in self.metrics or "hallucination_rate" in self.metrics
        llm = llm_factory(self.ragas_model, client=client)
        faith = Faithfulness(llm=llm) if needs_faithfulness else None
        if "context_precision" in self.metrics:
            cp_ref = ContextPrecision(llm=llm)
            cu = ContextUtilization(llm=llm)
        else:
            cp_ref = None
            cu = None
        if "answer_relevancy" in self.metrics:
            embeddings: Any = embedding_factory("openai", model=self.ragas_embedding_model, client=client)
            ar = AnswerRelevancy(llm=llm, embeddings=embeddings)
        else:
            ar = None
        return faith, cp_ref, cu, ar

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._custom_client is not None:
                return self._run_on_persistent_loop(
                    self.aevaluate(example_input, output, reference, context, metadata)
                )
            return asyncio.run(self.aevaluate(example_input, output, reference, context, metadata))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run, self.aevaluate(example_input, output, reference, context, metadata)
            ).result()

    def _run_on_persistent_loop(self, coro: Any) -> dict[str, float]:
        """Keep loop-bound custom AsyncOpenAI clients alive across sequential sync evaluate() calls."""
        loop = getattr(self, "_persistent_loop", None)
        if loop is None or loop.is_closed():
            loop = asyncio.new_event_loop()
            self._persistent_loop = loop
        return loop.run_until_complete(coro)

    async def aevaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        return await self._ascore(example_input, output, reference, context or [])

    async def _ascore(
        self, example_input: str, output: str, reference: Optional[str], contexts: list[str]
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        empty_output = not output or not output.strip()
        non_empty_contexts = [c for c in contexts if str(c).strip()]
        empty_context = len(non_empty_contexts) == 0

        needs_faith = ("faithfulness" in self.metrics or "hallucination_rate" in self.metrics) and not empty_output
        needs_cp = "context_precision" in self.metrics and not empty_context
        needs_ar = "answer_relevancy" in self.metrics and not empty_output

        if empty_output:
            if "faithfulness" in self.metrics:
                scores["faithfulness"] = 0.0
            if "hallucination_rate" in self.metrics:
                scores["hallucination_rate"] = 1.0
            if "answer_relevancy" in self.metrics:
                scores["answer_relevancy"] = 0.0
        if empty_context and "context_precision" in self.metrics:
            scores["context_precision"] = 0.0

        if not (needs_faith or needs_cp or needs_ar):
            return scores

        ephemeral_client: Any = None
        if self._custom_client is not None:
            faith, cp_ref, cu, ar = (
                self._faithfulness,
                self._context_precision_ref,
                self._context_utilization,
                self._answer_relevancy,
            )
        else:
            from openai import AsyncOpenAI

            ephemeral_client = AsyncOpenAI()
            faith, cp_ref, cu, ar = self._build_metrics(ephemeral_client)

        try:
            if needs_faith and faith is not None:
                result = await faith.ascore(
                    user_input=example_input, response=output, retrieved_contexts=non_empty_contexts
                )
                faithfulness_score = _validate_ragas_score(result.value, "faithfulness")
                if "faithfulness" in self.metrics:
                    scores["faithfulness"] = faithfulness_score
                if "hallucination_rate" in self.metrics:
                    scores["hallucination_rate"] = 1.0 - faithfulness_score

            if needs_cp and cu is not None:
                if reference and cp_ref is not None:
                    result = await cp_ref.ascore(
                        user_input=example_input, reference=reference, retrieved_contexts=non_empty_contexts
                    )
                else:
                    result = await cu.ascore(
                        user_input=example_input, response=output, retrieved_contexts=non_empty_contexts
                    )
                scores["context_precision"] = _validate_ragas_score(result.value, "context_precision")

            if needs_ar and ar is not None:
                result = await ar.ascore(user_input=example_input, response=output)
                scores["answer_relevancy"] = _validate_ragas_score(result.value, "answer_relevancy")

            return scores
        finally:
            if ephemeral_client is not None and hasattr(ephemeral_client, "close"):
                await ephemeral_client.close()
