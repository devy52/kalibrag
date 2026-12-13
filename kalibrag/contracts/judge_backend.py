"""Abstract contract for LLM and custom judge scoring backends.

Purpose:
    Defines ``BaseJudgeBackend`` for synchronous and asynchronous scalar and claim-proof scoring.
Inputs / Outputs:
    Takes prompt strings; returns float scores or structured proof dicts.
Architecture Fit:
    Core contract implemented by ``LiteLLMJudge``, ``DummyJudge``, ``EnsembleJudge``, and ``FileCache``.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any


class BaseJudgeBackend(ABC):
    """Contract for LLM-judge scoring backends.

    The built-in ``LiteLLMJudge`` covers switching providers (OpenAI,
    Anthropic, OpenRouter, Fireworks, local vLLM, ...) via a plain model
    string. Implement this contract instead if you want to change the
    judging *logic* itself — e.g. a self-hosted classifier, an ensemble of
    judges, or a non-LLM heuristic.
    """

    @abstractmethod
    def score(self, prompt: str) -> float:
        """Send a judge prompt and return a numeric score.

        Implementations decide how to parse the response into a float
        (e.g. a 0-1 or 1-5 scale) — evaluators that use this backend write
        their prompts expecting whichever scale the backend documents.
        """
        raise NotImplementedError

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        """Send a judge prompt and return both a numeric score and a structured proof/evidence breakdown.

        Default implementation falls back to score() with an empty proof breakdown.
        """
        s = self.score(prompt)
        return s, {"score": s, "claims": [], "proof": None}

    async def ascore(self, prompt: str) -> float:
        """Asynchronously send a judge prompt and return a numeric score.

        Backends with native async clients (e.g., ``LiteLLMJudge`` via
        ``litellm.acompletion``) override this directly; custom sync backends
        automatically run in a worker thread via ``asyncio.to_thread``.
        """
        return await asyncio.to_thread(self.score, prompt)

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        """Asynchronously send a judge prompt and return score + proof breakdown."""
        return await asyncio.to_thread(self.score_with_proof, prompt)

