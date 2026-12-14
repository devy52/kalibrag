"""Unit tests for sync and async pytest CI assertion helpers."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from kalibrag import (
    aassert_faithful,
    aassert_graph_grounded,
    aassert_rag_quality,
    assert_faithful,
    assert_graph_grounded,
    assert_rag_quality,
)
from kalibrag.contracts.judge_backend import BaseJudgeBackend


class _DeterministicStubJudge(BaseJudgeBackend):
    def __init__(self, score_val: float = 1.0) -> None:
        self.score_val = score_val

    def score(self, prompt: str) -> float:
        return self.score_val

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        verdict = "SUPPORTED" if self.score_val >= 0.5 else "CONTRADICTED"
        return self.score_val, {
            "score": self.score_val,
            "claim_support_ratio": self.score_val,
            "supported_claims": 1 if self.score_val >= 0.5 else 0,
            "ungrounded_claims": 0,
            "contradicted_claims": 0 if self.score_val >= 0.5 else 1,
            "claims": [{"claim": "stub", "verdict": verdict}],
            "reasoning": "stub judge reasoning",
        }


def test_sync_and_async_assert_faithful() -> None:
    pass_judge = _DeterministicStubJudge(1.0)
    sync_scores = assert_faithful("Q?", "A.", ["A."], threshold=0.9, judge=pass_judge)
    async_scores = asyncio.run(
        aassert_faithful("Q?", "A.", ["A."], threshold=0.9, judge=pass_judge)
    )
    assert sync_scores["faithfulness"] == 1.0
    assert async_scores["faithfulness"] == 1.0

    fail_judge = _DeterministicStubJudge(0.2)
    with pytest.raises(AssertionError, match="Faithfulness 0.0000 < threshold 0.9000"):
        asyncio.run(aassert_faithful("Q?", "Bad.", ["Good."], threshold=0.9, judge=fail_judge))


def test_sync_and_async_assert_rag_quality() -> None:
    pass_judge = _DeterministicStubJudge(0.95)
    assert assert_rag_quality("Q?", "A.", ["A."], judge=pass_judge)["faithfulness"] == 1.0
    assert (
        asyncio.run(aassert_rag_quality("Q?", "A.", ["A."], judge=pass_judge))["answer_relevancy"]
        == 0.95
    )

    fail_judge = _DeterministicStubJudge(0.4)
    with pytest.raises(AssertionError, match="RAG quality assertion failed"):
        asyncio.run(
            aassert_rag_quality(
                "Q?", "A.", ["A."], min_faithfulness=0.9, min_relevancy=0.7, judge=fail_judge
            )
        )


def test_sync_and_async_assert_graph_grounded() -> None:
    ctx = ["[graph] (Alice)-[:WORKS_AT]->(Acme)"]
    meta = {"graph_facts_retrieved": ["(Alice)-[:WORKS_AT]->(Acme)"]}
    sync_scores = assert_graph_grounded(
        "Where does Alice work?", "Alice works at Acme.", context=ctx, metadata=meta
    )
    async_scores = asyncio.run(
        aassert_graph_grounded(
            "Where does Alice work?", "Alice works at Acme.", context=ctx, metadata=meta
        )
    )
    assert sync_scores["graph_utilization_rate"] >= 0.5
    assert async_scores["graph_utilization_rate"] >= 0.5

    with pytest.raises(AssertionError, match="Graph grounding assertion failed"):
        asyncio.run(
            aassert_graph_grounded(
                "Where does Alice work?",
                "I do not know.",
                context=ctx,
                metadata=meta,
                min_utilization=0.9,
            )
        )
